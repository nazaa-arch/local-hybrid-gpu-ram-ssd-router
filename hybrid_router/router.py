"""Hybrid inference router, llama.cpp command builder, and execution backends."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from hybrid_router.models import (
    HardwareProfile,
    InferenceRequest,
    InferenceResponse,
    ModelSpec,
    TierAllocation,
)
from hybrid_router.planner import HybridPlanner, ModelRegistry


DEFAULT_CANDIDATE_LADDER: list[tuple[str, str]] = [
    ("llama-3.1-8b", "q4_k_m"),
    ("qwen2.5-14b", "q4_k_m"),
    ("qwen2.5-32b", "q4_k_m"),
    ("llama-3.3-70b", "q4_k_m"),
]

_REASONING_HINTS = (
    "analyze",
    "architecture",
    "benchmark",
    "compare",
    "debug",
    "design",
    "explain",
    "proof",
    "refactor",
    "step-by-step",
    "tradeoff",
)


class LlamaCppCommandBuilder:
    """Builds practical llama.cpp CLI arguments matching a GPU+RAM+SSD TierAllocation."""

    @staticmethod
    def build_command(
        model: ModelSpec,
        allocation: TierAllocation,
        hardware: HardwareProfile,
        model_path: str | None = None,
        prompt: str | None = None,
        max_tokens: int = 128,
        binary: str = "llama-cli",
    ) -> list[str]:
        resolved_path = model_path or f"./models/{model.name}-{model.quantization}.gguf"
        threads = max(1, hardware.cpu_cores // 2 if hardware.cpu_cores >= 4 else hardware.cpu_cores)
        cmd = [
            binary,
            "-m",
            resolved_path,
            "-ngl",
            str(allocation.gpu_layers),
            "-c",
            str(allocation.context_length),
            "-t",
            str(threads),
            "-n",
            str(max_tokens),
        ]
        # Use mmap when spilling layers to SSD; lock into RAM when GPU+RAM fits cleanly
        if allocation.ssd_layers > 0:
            cmd.append("--mmap")
        else:
            cmd.append("--no-mmap")
            if allocation.ram_layers > 0:
                cmd.append("--mlock")

        if allocation.kv_tier == "ram" and allocation.gpu_layers > 0:
            cmd.append("--no-kv-offload")

        if prompt is not None:
            cmd.extend(["-p", prompt])
        return cmd


class InferenceBackend(Protocol):
    """Backend interface for executing or simulating a routed inference request."""

    name: str

    def generate(
        self,
        request: InferenceRequest,
        model: ModelSpec,
        allocation: TierAllocation,
        hardware: HardwareProfile,
    ) -> tuple[str, float, float]:
        """Return (output_text, ttft_ms, decode_ms)."""


class SimulatedHybridBackend:
    """Deterministic tier-aware simulation backend for dry-runs, routing tests, and profiling."""

    name = "simulated-hybrid"

    def __init__(self, time_scale: float = 0.0) -> None:
        if time_scale < 0:
            raise ValueError("time_scale must be non-negative.")
        self.time_scale = time_scale

    def generate(
        self,
        request: InferenceRequest,
        model: ModelSpec,
        allocation: TierAllocation,
        hardware: HardwareProfile,
    ) -> tuple[str, float, float]:
        if not allocation.feasible:
            raise RuntimeError(
                f"Allocation for {model.name} ({model.quantization}) is infeasible: "
                + "; ".join(allocation.warnings)
            )

        ttft_ms = allocation.estimated_ttft_ms
        tokens = max(1, request.max_tokens)
        decode_ms = round((tokens / max(0.05, allocation.estimated_tok_per_sec)) * 1000.0, 2)

        if self.time_scale > 0.0:
            # Cap simulated sleep to keep interactive CLI/API snappy
            sleep_s = min(0.5, ((ttft_ms + decode_ms) / 1000.0) * self.time_scale)
            time.sleep(sleep_s)

        preview = request.prompt.strip().replace("\n", " ")[:72]
        output_text = (
            f"[{model.name}:{model.quantization} | {allocation.strategy} | "
            f"GPU={allocation.gpu_layers}L RAM={allocation.ram_layers}L SSD={allocation.ssd_layers}L] "
            f"Processed prompt: '{preview}'"
        )
        return output_text, ttft_ms, decode_ms


class HttpUpstreamBackend:
    """Proxies inference requests to a local OpenAI-compatible server (e.g. llama-server)."""

    name = "http-upstream"

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(
        self,
        request: InferenceRequest,
        model: ModelSpec,
        allocation: TierAllocation,
        hardware: HardwareProfile,
    ) -> tuple[str, float, float]:
        payload = json.dumps(
            {
                "model": f"{model.name}-{model.quantization}",
                "messages": [{"role": "user", "content": request.prompt}],
                "max_tokens": request.max_tokens,
                "temperature": 0.2,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Upstream inference server unreachable at {self.base_url}: {exc}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = raw.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content") or choices[0].get("text") or ""

        ttft_ms = round(min(elapsed_ms * 0.25, allocation.estimated_ttft_ms), 2)
        decode_ms = round(max(1.0, elapsed_ms - ttft_ms), 2)
        return content, ttft_ms, decode_ms


@dataclass
class RoutingMetrics:
    """Aggregated telemetry across routed requests."""

    total_requests: int = 0
    total_generated_tokens: int = 0
    strategy_counts: dict[str, int] = field(default_factory=dict)
    model_counts: dict[str, int] = field(default_factory=dict)
    avg_tok_per_sec: float = 0.0
    avg_ttft_ms: float = 0.0
    _tok_s_sum: float = 0.0
    _ttft_sum: float = 0.0

    def record(self, response: InferenceResponse) -> None:
        self.total_requests += 1
        self.total_generated_tokens += response.generated_tokens
        strat = response.allocation.strategy
        self.strategy_counts[strat] = self.strategy_counts.get(strat, 0) + 1
        mkey = f"{response.model}:{response.quantization}"
        self.model_counts[mkey] = self.model_counts.get(mkey, 0) + 1
        self._tok_s_sum += response.tok_per_sec
        self._ttft_sum += response.ttft_ms
        self.avg_tok_per_sec = round(self._tok_s_sum / self.total_requests, 2)
        self.avg_ttft_ms = round(self._ttft_sum / self.total_requests, 2)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("_tok_s_sum", None)
        data.pop("_ttft_sum", None)
        return data


class HybridInferenceRouter:
    """Selects optimal model + GPU/RAM/SSD tier split per request and executes inference."""

    VALID_POLICIES = ("auto", "low_latency", "high_quality", "memory_saver")

    def __init__(
        self,
        hardware: HardwareProfile,
        registry: ModelRegistry | None = None,
        planner: HybridPlanner | None = None,
        backend: InferenceBackend | None = None,
        candidates: list[tuple[str, str]] | None = None,
    ) -> None:
        self.hardware = hardware
        self.registry = registry or ModelRegistry()
        self.planner = planner or HybridPlanner()
        self.backend: InferenceBackend = backend or SimulatedHybridBackend()
        self.candidates = candidates or list(DEFAULT_CANDIDATE_LADDER)
        self.metrics = RoutingMetrics()

    def select_plan(self, request: InferenceRequest) -> tuple[ModelSpec, TierAllocation, str]:
        policy = request.policy
        if policy not in self.VALID_POLICIES:
            raise ValueError(f"Unsupported routing policy '{policy}'. Expected {self.VALID_POLICIES}.")

        prompt_tokens = max(1, len(request.prompt.split()) * 4 // 3)

        # Explicit model selection
        if request.model:
            if request.quantization == "auto":
                base_model = self.registry.get(request.model)
                plans = self.planner.sweep_quantizations(
                    base_model, self.hardware, context_length=request.context_length
                )
                feasible = [p for p in plans if p.feasible]
                chosen_alloc = feasible[0] if feasible else plans[0]
                chosen_model = base_model.with_quantization(chosen_alloc.quantization)
                return chosen_model, chosen_alloc, "explicit_auto_quant"

            model = self.registry.get(request.model, quantization=request.quantization)
            alloc = self.planner.plan(
                model,
                self.hardware,
                context_length=request.context_length,
                prompt_tokens_ref=prompt_tokens,
            )
            return model, alloc, "explicit"

        # Evaluate candidate ladder
        evaluated: list[tuple[ModelSpec, TierAllocation]] = []
        for model_name, quant in self.candidates:
            spec = self.registry.get(model_name, quantization=quant)
            if request.min_params_b is not None and spec.params_b < request.min_params_b:
                continue
            alloc = self.planner.plan(
                spec,
                self.hardware,
                context_length=request.context_length,
                prompt_tokens_ref=prompt_tokens,
            )
            if not alloc.feasible:
                continue
            if request.max_latency_ms is not None:
                projected_total = alloc.estimated_ttft_ms + (
                    request.max_tokens / max(0.05, alloc.estimated_tok_per_sec)
                ) * 1000.0
                if projected_total > request.max_latency_ms:
                    continue
            evaluated.append((spec, alloc))

        if not evaluated:
            raise RuntimeError(
                "No candidate model satisfies the hardware and latency/parameter constraints."
            )

        effective_policy = policy
        if policy == "auto":
            effective_policy = _infer_auto_policy(request.prompt, prompt_tokens)

        if effective_policy == "low_latency":
            chosen_model, chosen_alloc = max(
                evaluated,
                key=lambda item: (
                    item[1].ssd_layers == 0,
                    item[1].estimated_tok_per_sec,
                    -item[1].estimated_ttft_ms,
                ),
            )
        elif effective_policy == "high_quality":
            chosen_model, chosen_alloc = max(
                evaluated,
                key=lambda item: (
                    item[0].params_b * item[1].quality_score,
                    item[1].estimated_tok_per_sec,
                ),
            )
        elif effective_policy == "memory_saver":
            chosen_model, chosen_alloc = min(
                evaluated,
                key=lambda item: (item[1].gpu_gb + item[1].ram_gb, -item[1].estimated_tok_per_sec),
            )
        else:  # balanced fallback
            chosen_model, chosen_alloc = max(
                evaluated,
                key=lambda item: _balanced_score(item[0], item[1]),
            )

        return chosen_model, chosen_alloc, effective_policy

    def route(self, request: InferenceRequest) -> InferenceResponse:
        model, allocation, resolved_policy = self.select_plan(request)
        output_text, ttft_ms, decode_ms = self.backend.generate(
            request=request,
            model=model,
            allocation=allocation,
            hardware=self.hardware,
        )
        prompt_tokens = max(1, len(request.prompt.split()) * 4 // 3)
        generated_tokens = max(1, request.max_tokens)
        total_latency_ms = round(ttft_ms + decode_ms, 2)
        tok_per_sec = round(generated_tokens / max(0.001, decode_ms / 1000.0), 2)
        cmd_preview = LlamaCppCommandBuilder.build_command(
            model=model,
            allocation=allocation,
            hardware=self.hardware,
            max_tokens=request.max_tokens,
        )

        response = InferenceResponse(
            request_id=uuid.uuid4().hex[:12],
            model=model.name,
            quantization=model.quantization,
            policy_used=resolved_policy,
            backend=self.backend.name,
            output_text=output_text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            ttft_ms=round(ttft_ms, 2),
            total_latency_ms=total_latency_ms,
            tok_per_sec=tok_per_sec,
            allocation=allocation,
            command_preview=cmd_preview,
        )
        self.metrics.record(response)
        return response


def _infer_auto_policy(prompt: str, prompt_tokens: int) -> str:
    lower = prompt.lower()
    complex_hits = sum(1 for kw in _REASONING_HINTS if kw in lower)
    if prompt_tokens >= 120 or complex_hits >= 2:
        return "high_quality"
    if prompt_tokens <= 24 and complex_hits == 0:
        return "low_latency"
    return "balanced"


def _balanced_score(model: ModelSpec, alloc: TierAllocation) -> float:
    # Balance capability (log-like scaling via sqrt) against interactive decode speed
    speed_factor = min(45.0, alloc.estimated_tok_per_sec)
    ssd_penalty = 0.55 if alloc.ssd_layers > 0 else 1.0
    capability = (model.params_b ** 0.45) * alloc.quality_score
    return round(capability * (1.0 + speed_factor / 15.0) * ssd_penalty, 4)
