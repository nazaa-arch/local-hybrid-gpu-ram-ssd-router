"""Command-line interface for hybrid GPU+RAM+SSD inference planning, routing, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from hybrid_router.benchmark import BenchmarkSuite
from hybrid_router.models import HardwareProfile, InferenceRequest
from hybrid_router.planner import HybridPlanner, ModelRegistry
from hybrid_router.profiler import HardwareProfiler
from hybrid_router.router import HybridInferenceRouter, LlamaCppCommandBuilder, SimulatedHybridBackend
from hybrid_router.server import serve


def _resolve_hardware(preset: str | None, probe_ssd: bool = False) -> HardwareProfile:
    if preset:
        return HardwareProfiler.get_preset(preset)
    return HardwareProfiler.detect_local(probe_ssd=probe_ssd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-router",
        description="Local Hybrid GPU+RAM+SSD LLM Inference Wrapper, Planner & Router",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # hardware
    hw_p = sub.add_parser("hardware", help="Inspect detected or preset hardware profile")
    hw_p.add_argument("--profile", help="Use a preset profile name", default=None)
    hw_p.add_argument("--probe-ssd", action="store_true", help="Run a quick local RAM+SSD I/O probe")
    hw_p.add_argument("--list-presets", action="store_true", help="List built-in hardware presets")
    hw_p.add_argument("--json", action="store_true", help="Output JSON")

    # plan
    plan_p = sub.add_parser("plan", help="Compute GPU+RAM+SSD layer placement for a model")
    plan_p.add_argument("model", help="Model name (e.g. llama-3.3-70b, qwen2.5-32b)")
    plan_p.add_argument("--quant", default="q4_k_m", help="Quantization (default: q4_k_m)")
    plan_p.add_argument("--ctx", type=int, default=8192, help="Context length (default: 8192)")
    plan_p.add_argument("--policy", default="balanced", choices=HybridPlanner.VALID_POLICIES)
    plan_p.add_argument("--profile", default=None, help="Preset hardware profile")
    plan_p.add_argument("--sweep", action="store_true", help="Compare all quantizations")
    plan_p.add_argument("--json", action="store_true", help="Output JSON")

    # route
    route_p = sub.add_parser("route", help="Route an inference prompt across models & tiers")
    route_p.add_argument("--prompt", required=True, help="Prompt text")
    route_p.add_argument("--model", default=None, help="Optional explicit model")
    route_p.add_argument("--quant", default=None, help="Optional quantization (or 'auto')")
    route_p.add_argument("--policy", default="auto", choices=HybridInferenceRouter.VALID_POLICIES)
    route_p.add_argument("--ctx", type=int, default=4096, help="Context window")
    route_p.add_argument("--max-tokens", type=int, default=128, help="Tokens to generate")
    route_p.add_argument("--profile", default=None, help="Preset hardware profile")
    route_p.add_argument("--json", action="store_true", help="Output JSON")

    # benchmark
    bench_p = sub.add_parser("benchmark", help="Benchmark hybrid tier placement and throughput")
    bench_p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to benchmark (default: 8b, 14b, 32b, 70b)",
    )
    bench_p.add_argument("--quant", default="q4_k_m", help="Quantization (default: q4_k_m)")
    bench_p.add_argument("--ctx", type=int, default=4096, help="Context length")
    bench_p.add_argument("--profile", default=None, help="Preset hardware profile")
    bench_p.add_argument("--no-io-probe", action="store_true", help="Skip live temp-file I/O probe")
    bench_p.add_argument("--io-mb", type=float, default=8.0, help="Temp-file I/O probe size in MB")
    bench_p.add_argument("--format", choices=("table", "json"), default="table")

    # serve
    serve_p = sub.add_parser("serve", help="Start FastAPI (or stdlib HTTP fallback) API server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--profile", default=None, help="Preset hardware profile")
    serve_p.add_argument("--upstream-url", default=None, help="Optional OpenAI-compatible server URL")
    serve_p.add_argument("--backend", choices=("auto", "fastapi", "stdlib"), default="auto")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    registry = ModelRegistry()
    planner = HybridPlanner()

    try:
        if args.command == "hardware":
            if args.list_presets:
                presets = HardwareProfiler.list_presets()
                if args.json:
                    print(json.dumps({"presets": presets}, indent=2))
                else:
                    for name in presets:
                        p = HardwareProfiler.get_preset(name)
                        print(
                            f"{name}: GPU={p.gpu_name} ({p.gpu_vram_gb} GB) | "
                            f"RAM={p.ram_gb} GB | SSD={p.ssd_free_gb} GB @ {p.ssd_read_gbps} GB/s"
                        )
                return 0

            hw = _resolve_hardware(args.profile, probe_ssd=args.probe_ssd)
            if args.json:
                print(json.dumps(hw.to_dict(), indent=2))
            else:
                print(f"Profile: {hw.name}")
                print(f"  GPU : {hw.gpu_name} | VRAM={hw.gpu_vram_gb:.1f} GB (usable {hw.usable_vram_gb:.1f} GB) @ {hw.gpu_bandwidth_gbps:.0f} GB/s")
                print(f"  RAM : {hw.ram_gb:.1f} GB (usable {hw.usable_ram_gb:.1f} GB) @ {hw.ram_bandwidth_gbps:.1f} GB/s")
                print(f"  SSD : {hw.ssd_free_gb:.1f} GB free @ {hw.ssd_read_gbps:.2f} GB/s | CPU cores={hw.cpu_cores}")
            return 0

        if args.command == "plan":
            hw = _resolve_hardware(args.profile)
            spec = registry.get(args.model, quantization=args.quant)
            if args.sweep:
                plans = planner.sweep_quantizations(spec, hw, context_length=args.ctx)
                if args.json:
                    print(json.dumps([p.to_dict() for p in plans], indent=2))
                else:
                    print(f"Quantization sweep for {spec.name} on {hw.name} (ctx={args.ctx}):")
                    for p in plans:
                        status = "OK" if p.feasible else "NO"
                        print(
                            f"  [{status}] {p.quantization:6s} | {p.strategy:16s} | "
                            f"G/R/S={p.gpu_layers}/{p.ram_layers}/{p.ssd_layers} | "
                            f"{p.estimated_tok_per_sec:6.2f} tok/s | TTFT={p.estimated_ttft_ms:.1f} ms"
                        )
                return 0

            alloc = planner.plan(spec, hw, context_length=args.ctx, policy=args.policy)
            cmd = LlamaCppCommandBuilder.build_command(spec, alloc, hw)
            if args.json:
                print(json.dumps({"allocation": alloc.to_dict(), "command": cmd}, indent=2))
            else:
                print(f"Plan: {alloc.model_name} ({alloc.quantization}) on {hw.name} [ctx={alloc.context_length}]")
                print(f"  Strategy : {alloc.strategy} (feasible={alloc.feasible}, bottleneck={alloc.bottleneck_tier.upper()})")
                print(f"  Layers   : GPU={alloc.gpu_layers} ({alloc.gpu_gb:.2f} GB) | RAM={alloc.ram_layers} ({alloc.ram_gb:.2f} GB) | SSD={alloc.ssd_layers} ({alloc.ssd_gb:.2f} GB)")
                print(f"  KV Cache : {alloc.kv_cache_gb:.2f} GB on {alloc.kv_tier.upper()}")
                print(f"  Perf Est : {alloc.estimated_tok_per_sec:.2f} tok/s | TTFT={alloc.estimated_ttft_ms:.1f} ms")
                print(f"  Command  : {' '.join(cmd)}")
                for w in alloc.warnings:
                    print(f"  WARNING  : {w}")
            return 0

        if args.command == "route":
            hw = _resolve_hardware(args.profile)
            router = HybridInferenceRouter(
                hardware=hw,
                registry=registry,
                planner=planner,
                backend=SimulatedHybridBackend(),
            )
            resp = router.route(
                InferenceRequest(
                    prompt=args.prompt,
                    model=args.model,
                    quantization=args.quant,
                    policy=args.policy,
                    context_length=args.ctx,
                    max_tokens=args.max_tokens,
                )
            )
            if args.json:
                print(json.dumps(resp.to_dict(), indent=2))
            else:
                a = resp.allocation
                print(f"Routed -> {resp.model} ({resp.quantization}) via policy={resp.policy_used}")
                print(f"  Strategy : {a.strategy} | Layers G/R/S={a.gpu_layers}/{a.ram_layers}/{a.ssd_layers}")
                print(f"  Metrics  : {resp.tok_per_sec:.2f} tok/s | TTFT={resp.ttft_ms:.1f} ms | total={resp.total_latency_ms:.1f} ms")
                print(f"  Output   : {resp.output_text}")
            return 0

        if args.command == "benchmark":
            hw = _resolve_hardware(args.profile)
            suite = BenchmarkSuite(registry=registry, planner=planner)
            report = suite.run(
                hardware=hw,
                models=args.models,
                quantization=args.quant,
                context_length=args.ctx,
                run_io_probe=not args.no_io_probe,
                io_probe_mb=args.io_mb,
            )
            if args.format == "json":
                print(report.to_json())
            else:
                print(report.to_table())
            return 0

        if args.command == "serve":
            hw = _resolve_hardware(args.profile)
            serve(
                host=args.host,
                port=args.port,
                backend=args.backend,
                hardware=hw,
                upstream_url=args.upstream_url,
            )
            return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
