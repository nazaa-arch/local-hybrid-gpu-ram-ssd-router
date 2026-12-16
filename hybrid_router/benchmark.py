"""Lightweight benchmarking suite for hybrid GPU+RAM+SSD LLM execution."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hybrid_router.models import BenchmarkResult, HardwareProfile, InferenceRequest
from hybrid_router.planner import HybridPlanner, ModelRegistry
from hybrid_router.profiler import HardwareProfiler, IOProbeResult
from hybrid_router.router import HybridInferenceRouter, SimulatedHybridBackend


@dataclass
class BenchmarkReport:
    """Complete hardware, I/O, and model tier-routing benchmark report."""

    hardware: HardwareProfile
    io_probe: IOProbeResult | None
    results: list[BenchmarkResult]
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "io_probe": asdict(self.io_probe) if self.io_probe else None,
            "results": [r.to_dict() for r in self.results],
            "duration_ms": self.duration_ms,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_table(self) -> str:
        headers = [
            "Model",
            "Quant",
            "Strategy",
            "Layers (G/R/S)",
            "Mem (GB)",
            "Proj tok/s",
            "TTFT ms",
            "Bottleneck",
            "Feasible",
        ]
        rows: list[list[str]] = []
        for r in self.results:
            rows.append(
                [
                    r.model,
                    r.quantization,
                    r.strategy,
                    f"{r.gpu_layers}/{r.ram_layers}/{r.ssd_layers}",
                    f"{r.memory_footprint_gb:.1f}",
                    f"{r.projected_tok_per_sec:.2f}",
                    f"{r.ttft_ms:.1f}",
                    r.bottleneck_tier.upper(),
                    "YES" if r.feasible else "NO",
                ]
            )

        widths = [
            max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
            for i in range(len(headers))
        ]
        sep = " | "
        header_line = sep.join(headers[i].ljust(widths[i]) for i in range(len(headers)))
        divider = "-+-".join("-" * widths[i] for i in range(len(headers)))
        body = [
            sep.join(row[i].ljust(widths[i]) for i in range(len(headers)))
            for row in rows
        ]
        lines = [header_line, divider, *body]
        if self.io_probe:
            lines.append("")
            lines.append(
                f"I/O Probe ({self.io_probe.sample_mb:.0f} MB): "
                f"RAM copy={self.io_probe.ram_bandwidth_gbps:.2f} GB/s | "
                f"SSD read={self.io_probe.ssd_read_gbps:.2f} GB/s | "
                f"SSD write={self.io_probe.ssd_write_gbps:.2f} GB/s"
            )
        return "\n".join(lines)


class BenchmarkSuite:
    """Runs tier-placement and simulated inference throughput benchmarks."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        planner: HybridPlanner | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.planner = planner or HybridPlanner()

    def run(
        self,
        hardware: HardwareProfile,
        models: list[str] | None = None,
        quantization: str = "q4_k_m",
        context_length: int = 4096,
        max_tokens: int = 64,
        run_io_probe: bool = True,
        io_probe_mb: float = 8.0,
        io_probe_dir: str | Path | None = None,
        time_scale: float = 0.0,
    ) -> BenchmarkReport:
        t0 = time.perf_counter()
        target_models = models or ["llama-3.1-8b", "qwen2.5-14b", "qwen2.5-32b", "llama-3.3-70b"]

        io_probe: IOProbeResult | None = None
        effective_hw = hardware
        if run_io_probe:
            io_probe = HardwareProfiler.probe_io_bandwidth(
                sample_mb=io_probe_mb, target_dir=io_probe_dir
            )

        backend = SimulatedHybridBackend(time_scale=time_scale)
        router = HybridInferenceRouter(
            hardware=effective_hw,
            registry=self.registry,
            planner=self.planner,
            backend=backend,
        )

        results: list[BenchmarkResult] = []
        sample_prompt = (
            "Analyze the memory bandwidth bottlenecks when splitting transformer layers "
            "across GPU VRAM, DDR system RAM, and NVMe SSD memory-mapped storage."
        )

        for model_name in target_models:
            spec = self.registry.get(model_name, quantization=quantization)
            alloc = self.planner.plan(spec, effective_hw, context_length=context_length)
            if alloc.feasible:
                resp = router.route(
                    InferenceRequest(
                        prompt=sample_prompt,
                        model=model_name,
                        quantization=quantization,
                        context_length=context_length,
                        max_tokens=max_tokens,
                    )
                )
                measured_tok_s = resp.tok_per_sec
                ttft_ms = resp.ttft_ms
                total_ms = resp.total_latency_ms
            else:
                measured_tok_s = 0.0
                ttft_ms = alloc.estimated_ttft_ms
                total_ms = 0.0

            results.append(
                BenchmarkResult(
                    model=spec.name,
                    quantization=spec.quantization,
                    context_length=context_length,
                    strategy=alloc.strategy,
                    gpu_layers=alloc.gpu_layers,
                    ram_layers=alloc.ram_layers,
                    ssd_layers=alloc.ssd_layers,
                    projected_tok_per_sec=alloc.estimated_tok_per_sec,
                    measured_tok_per_sec=measured_tok_s,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_ms,
                    memory_footprint_gb=round(alloc.gpu_gb + alloc.ram_gb + alloc.ssd_gb, 2),
                    feasible=alloc.feasible,
                    bottleneck_tier=alloc.bottleneck_tier,
                )
            )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return BenchmarkReport(
            hardware=effective_hw,
            io_probe=io_probe,
            results=results,
            duration_ms=duration_ms,
        )
