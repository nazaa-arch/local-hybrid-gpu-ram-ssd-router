"""Model catalog and GPU+RAM+SSD hybrid layer placement planner."""

from __future__ import annotations

import math

from hybrid_router.models import (
    QUANTIZATION_SPECS,
    HardwareProfile,
    ModelSpec,
    TierAllocation,
)


BUILTIN_MODELS: dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        name="llama-3.1-8b",
        params_b=8.03,
        num_layers=32,
        hidden_size=4096,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
    ),
    "qwen2.5-14b": ModelSpec(
        name="qwen2.5-14b",
        params_b=14.7,
        num_layers=48,
        hidden_size=5120,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
    ),
    "qwen2.5-32b": ModelSpec(
        name="qwen2.5-32b",
        params_b=32.5,
        num_layers=64,
        hidden_size=5120,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
    ),
    "mixtral-8x7b": ModelSpec(
        name="mixtral-8x7b",
        params_b=46.7,
        num_layers=32,
        hidden_size=4096,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
        is_moe=True,
        active_params_b=12.9,
    ),
    "llama-3.3-70b": ModelSpec(
        name="llama-3.3-70b",
        params_b=70.6,
        num_layers=80,
        hidden_size=8192,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
    ),
    "deepseek-r1-70b": ModelSpec(
        name="deepseek-r1-70b",
        params_b=70.6,
        num_layers=80,
        hidden_size=8192,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
    ),
    "qwen2.5-72b": ModelSpec(
        name="qwen2.5-72b",
        params_b=72.7,
        num_layers=80,
        hidden_size=8192,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
    ),
    "llama-3.1-405b": ModelSpec(
        name="llama-3.1-405b",
        params_b=405.0,
        num_layers=126,
        hidden_size=16384,
        num_kv_heads=8,
        head_dim=128,
        quantization="q4_k_m",
        embedding_overhead_gb=0.6,
    ),
}


class ModelRegistry:
    """Registry for looking up and customizing supported local LLM specifications."""

    def __init__(self, extra_models: dict[str, ModelSpec] | None = None) -> None:
        self._models: dict[str, ModelSpec] = dict(BUILTIN_MODELS)
        if extra_models:
            self._models.update(extra_models)

    def list_models(self) -> list[ModelSpec]:
        return [self._models[name] for name in sorted(self._models)]

    def get(self, name: str, quantization: str | None = None) -> ModelSpec:
        key = name.strip().lower()
        if key not in self._models:
            available = ", ".join(sorted(self._models))
            raise ValueError(f"Unknown model '{name}'. Available: {available}")
        spec = self._models[key]
        return spec.with_quantization(quantization) if quantization else spec

    def register(self, spec: ModelSpec) -> None:
        self._models[spec.name.lower()] = spec


class HybridPlanner:
    """Computes layer-level placement and analytical throughput across GPU, RAM, and SSD."""

    VALID_POLICIES = ("balanced", "max_speed", "min_vram", "max_context")

    def plan(
        self,
        model: ModelSpec,
        hardware: HardwareProfile,
        context_length: int = 8192,
        policy: str = "balanced",
        prompt_tokens_ref: int = 512,
    ) -> TierAllocation:
        if policy not in self.VALID_POLICIES:
            raise ValueError(f"Unknown policy '{policy}'. Expected one of {self.VALID_POLICIES}.")
        if context_length <= 0:
            raise ValueError("context_length must be positive.")

        layer_gb = model.layer_size_gb()
        kv_gb = model.kv_cache_gb(context_length=context_length)
        embed_gb = model.embedding_overhead_gb
        total_layers = model.num_layers

        usable_vram = hardware.usable_vram_gb
        usable_ram = hardware.usable_ram_gb

        warnings: list[str] = []
        notes: list[str] = []

        # Decide KV cache tier: keep KV on GPU when feasible and beneficial
        kv_tier = "gpu"
        vram_for_layers = usable_vram
        ram_for_layers = usable_ram

        if policy == "min_vram":
            vram_for_layers = min(usable_vram, max(0.0, usable_vram * 0.45))

        if usable_vram <= 0.0:
            kv_tier = "ram"
            ram_for_layers = max(0.0, usable_ram - kv_gb)
        elif kv_gb <= usable_vram * 0.55 and policy != "min_vram":
            kv_tier = "gpu"
            vram_for_layers = max(0.0, usable_vram - kv_gb)
        else:
            # Large context or small VRAM: offload KV cache to RAM
            kv_tier = "ram"
            ram_for_layers = max(0.0, usable_ram - kv_gb)
            notes.append(
                f"KV cache ({kv_gb:.2f} GB) placed in RAM to preserve VRAM for model layers."
            )

        # Allocate layers greedily: GPU -> RAM -> SSD (mmap)
        gpu_layers = min(total_layers, int(math.floor(vram_for_layers / layer_gb))) if layer_gb > 0 else 0
        remaining_after_gpu = total_layers - gpu_layers

        # Embedding/output head lives in RAM when not fully on GPU, else GPU
        ram_embed = embed_gb if gpu_layers < total_layers else 0.0
        gpu_embed = embed_gb if gpu_layers == total_layers else 0.0
        if gpu_layers == total_layers and (gpu_layers * layer_gb + gpu_embed) > vram_for_layers:
            # Spill 1 layer to RAM if embedding pushes GPU over budget
            gpu_layers = max(0, gpu_layers - 1)
            remaining_after_gpu = total_layers - gpu_layers
            gpu_embed = 0.0
            ram_embed = embed_gb

        effective_ram_for_layers = max(0.0, ram_for_layers - ram_embed)
        ram_layers = (
            min(remaining_after_gpu, int(math.floor(effective_ram_for_layers / layer_gb)))
            if layer_gb > 0
            else 0
        )
        ssd_layers = max(0, total_layers - gpu_layers - ram_layers)

        gpu_gb = round(gpu_layers * layer_gb + gpu_embed + (kv_gb if kv_tier == "gpu" else 0.0), 3)
        ram_gb = round(ram_layers * layer_gb + ram_embed + (kv_gb if kv_tier == "ram" else 0.0), 3)
        ssd_gb = round(ssd_layers * layer_gb, 3)

        # Feasibility check: SSD holds the full GGUF/mmap file or at least the spilled layers
        model_disk_gb = model.weights_size_gb()
        feasible = ssd_gb <= hardware.ssd_free_gb and model_disk_gb <= hardware.ssd_free_gb
        if kv_tier == "ram" and kv_gb + ram_embed > usable_ram:
            feasible = False
            warnings.append(
                f"KV cache ({kv_gb:.2f} GB) exceeds usable RAM ({usable_ram:.2f} GB)."
            )
        if not feasible and model_disk_gb > hardware.ssd_free_gb:
            warnings.append(
                f"Model weights ({model_disk_gb:.2f} GB) exceed free SSD space ({hardware.ssd_free_gb:.2f} GB)."
            )

        strategy = _classify_strategy(feasible, gpu_layers, ram_layers, ssd_layers, total_layers)
        tok_s, ttft_ms, bottleneck = _estimate_performance(
            model=model,
            hardware=hardware,
            gpu_layers=gpu_layers,
            ram_layers=ram_layers,
            ssd_layers=ssd_layers,
            kv_gb=kv_gb,
            kv_tier=kv_tier,
            prompt_tokens_ref=prompt_tokens_ref,
        )

        if ssd_layers > 0:
            warnings.append(
                f"{ssd_layers}/{total_layers} layers stream via SSD mmap ({ssd_gb:.2f} GB); "
                "expect I/O-bound decode latency."
            )
        if gpu_layers == 0 and hardware.gpu_vram_gb > 0:
            notes.append("VRAM reserve/KV budget left 0 layers on GPU; consider smaller quant or ctx.")
        if model.is_moe:
            notes.append(
                f"MoE architecture: {model.active_params_b:.1f}B/{model.params_b:.1f}B active params per token."
            )

        return TierAllocation(
            model_name=model.name,
            quantization=model.quantization,
            context_length=context_length,
            total_layers=total_layers,
            gpu_layers=gpu_layers,
            ram_layers=ram_layers,
            ssd_layers=ssd_layers,
            gpu_gb=gpu_gb,
            ram_gb=ram_gb,
            ssd_gb=ssd_gb,
            kv_cache_gb=round(kv_gb, 3),
            kv_tier=kv_tier,
            estimated_tok_per_sec=tok_s,
            estimated_ttft_ms=ttft_ms,
            bottleneck_tier=bottleneck,
            feasible=feasible,
            strategy=strategy,
            quality_score=model.quant_spec.quality_score,
            warnings=warnings,
            notes=notes,
        )

    def sweep_quantizations(
        self,
        model: ModelSpec,
        hardware: HardwareProfile,
        context_length: int = 8192,
        quantizations: list[str] | None = None,
    ) -> list[TierAllocation]:
        """Plan across candidate quantizations and sort feasible options by speed & quality."""
        candidates = quantizations or ["q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
        plans = [
            self.plan(
                model.with_quantization(q),
                hardware=hardware,
                context_length=context_length,
            )
            for q in candidates
            if q in QUANTIZATION_SPECS
        ]
        plans.sort(
            key=lambda p: (
                p.feasible,
                round(p.estimated_tok_per_sec, 2),
                p.quality_score,
            ),
            reverse=True,
        )
        return plans


def _classify_strategy(
    feasible: bool,
    gpu_layers: int,
    ram_layers: int,
    ssd_layers: int,
    total_layers: int,
) -> str:
    if not feasible:
        return "infeasible"
    if gpu_layers == total_layers:
        return "full_gpu"
    if gpu_layers > 0 and ram_layers > 0 and ssd_layers == 0:
        return "gpu_ram_hybrid"
    if gpu_layers > 0 and ssd_layers > 0:
        return "gpu_ram_ssd_mmap"
    if gpu_layers == 0 and ssd_layers == 0:
        return "ram_cpu"
    return "ram_ssd_mmap"


def _estimate_performance(
    model: ModelSpec,
    hardware: HardwareProfile,
    gpu_layers: int,
    ram_layers: int,
    ssd_layers: int,
    kv_gb: float,
    kv_tier: str,
    prompt_tokens_ref: int,
) -> tuple[float, float, str]:
    """Analytical bandwidth-bound roofline estimate for autoregressive decoding."""
    active_layer_gb = model.layer_size_gb() * model.active_fraction
    efficiency = 0.72  # Real-world memory controller & kernel utilization

    gpu_bytes_gb = gpu_layers * active_layer_gb + (kv_gb * 0.25 if kv_tier == "gpu" else 0.0)
    ram_bytes_gb = ram_layers * active_layer_gb + (kv_gb * 0.25 if kv_tier == "ram" else 0.0)
    ssd_bytes_gb = ssd_layers * active_layer_gb

    gpu_t = (
        gpu_bytes_gb / (hardware.gpu_bandwidth_gbps * efficiency)
        if gpu_bytes_gb > 0 and hardware.gpu_bandwidth_gbps > 0
        else 0.0
    )
    ram_t = (
        ram_bytes_gb / (hardware.ram_bandwidth_gbps * 0.65)
        if ram_bytes_gb > 0 and hardware.ram_bandwidth_gbps > 0
        else 0.0
    )
    # SSD mmap random-page penalty reduces effective sequential throughput during token decode
    ssd_eff_bw = max(0.15, hardware.ssd_read_gbps * 0.48)
    ssd_t = ssd_bytes_gb / ssd_eff_bw if ssd_bytes_gb > 0 else 0.0

    # PCIe activation / KV transfer overhead when splitting between GPU and host memory
    pcie_t = 0.0
    if gpu_layers > 0 and (ram_layers > 0 or ssd_layers > 0) and hardware.pcie_bandwidth_gbps > 0:
        activation_gb = (model.hidden_size * 2) / 1e9
        pcie_t = (activation_gb * 2.0) / hardware.pcie_bandwidth_gbps + 0.0012

    # Base per-token dispatch overhead (2ms)
    total_step_s = max(0.002, gpu_t + ram_t + ssd_t + pcie_t + 0.0015)
    tok_per_sec = round(1.0 / total_step_s, 2)

    # Identify bottleneck tier
    tier_times = {"gpu": gpu_t, "ram": ram_t, "ssd": ssd_t}
    bottleneck = max(tier_times, key=lambda k: tier_times[k])
    if tier_times[bottleneck] == 0.0:
        bottleneck = "gpu"

    # Prompt prefill TTFT scales better than decode because weights are amortized across batch
    prefill_amortization = max(8.0, min(64.0, prompt_tokens_ref / 12.0))
    prefill_weight_s = (
        gpu_t + ram_t * 0.65 + ssd_t * 1.15
    ) * max(1.0, prompt_tokens_ref / prefill_amortization)
    ttft_ms = round(max(12.0, prefill_weight_s * 1000.0 + 18.0), 1)

    return tok_per_sec, ttft_ms, bottleneck
