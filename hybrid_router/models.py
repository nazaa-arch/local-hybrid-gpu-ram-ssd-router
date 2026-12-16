"""Core data models for hybrid GPU+RAM+SSD LLM inference planning and routing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuantizationSpec:
    """Metadata describing a model quantization format."""

    name: str
    bits_per_weight: float
    overhead_factor: float = 1.06
    quality_score: float = 1.0

    @property
    def effective_bytes_per_param(self) -> float:
        return (self.bits_per_weight / 8.0) * self.overhead_factor


QUANTIZATION_SPECS: dict[str, QuantizationSpec] = {
    "fp16": QuantizationSpec("fp16", bits_per_weight=16.0, overhead_factor=1.02, quality_score=1.00),
    "q8_0": QuantizationSpec("q8_0", bits_per_weight=8.5, overhead_factor=1.03, quality_score=0.99),
    "q6_k": QuantizationSpec("q6_k", bits_per_weight=6.56, overhead_factor=1.04, quality_score=0.97),
    "q5_k_m": QuantizationSpec("q5_k_m", bits_per_weight=5.69, overhead_factor=1.05, quality_score=0.95),
    "q4_k_m": QuantizationSpec("q4_k_m", bits_per_weight=4.85, overhead_factor=1.06, quality_score=0.92),
    "q3_k_m": QuantizationSpec("q3_k_m", bits_per_weight=3.91, overhead_factor=1.07, quality_score=0.84),
    "q2_k": QuantizationSpec("q2_k", bits_per_weight=3.06, overhead_factor=1.08, quality_score=0.72),
}


@dataclass(frozen=True)
class HardwareProfile:
    """Consumer hardware capacity and memory/storage bandwidth profile."""

    name: str
    gpu_name: str
    gpu_vram_gb: float
    gpu_bandwidth_gbps: float
    ram_gb: float
    ram_bandwidth_gbps: float
    ssd_free_gb: float
    ssd_read_gbps: float
    cpu_cores: int = 8
    pcie_bandwidth_gbps: float = 16.0
    vram_reserve_gb: float = 0.75
    os_reserve_ram_gb: float = 4.0

    @property
    def usable_vram_gb(self) -> float:
        return max(0.0, self.gpu_vram_gb - self.vram_reserve_gb)

    @property
    def usable_ram_gb(self) -> float:
        return max(0.0, self.ram_gb - self.os_reserve_ram_gb)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["usable_vram_gb"] = round(self.usable_vram_gb, 3)
        data["usable_ram_gb"] = round(self.usable_ram_gb, 3)
        return data


@dataclass(frozen=True)
class ModelSpec:
    """Specification of a local LLM architecture and quantization."""

    name: str
    params_b: float
    num_layers: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    quantization: str = "q4_k_m"
    is_moe: bool = False
    active_params_b: float | None = None
    embedding_overhead_gb: float = 0.25

    def __post_init__(self) -> None:
        if self.quantization not in QUANTIZATION_SPECS:
            supported = ", ".join(sorted(QUANTIZATION_SPECS))
            raise ValueError(
                f"Unsupported quantization '{self.quantization}'. Supported: {supported}"
            )
        if self.params_b <= 0 or self.num_layers <= 0:
            raise ValueError("params_b and num_layers must be positive.")

    @property
    def quant_spec(self) -> QuantizationSpec:
        return QUANTIZATION_SPECS[self.quantization]

    @property
    def active_fraction(self) -> float:
        if self.is_moe and self.active_params_b is not None and self.active_params_b > 0:
            return min(1.0, self.active_params_b / self.params_b)
        return 1.0

    def weights_size_gb(self) -> float:
        """Total model weight footprint in decimal/binary-approximate GB (10^9 bytes)."""
        raw_gb = self.params_b * self.quant_spec.effective_bytes_per_param
        return raw_gb + self.embedding_overhead_gb

    def layer_size_gb(self) -> float:
        """Approximate memory footprint per transformer block."""
        transformer_weights = max(0.01, self.weights_size_gb() - self.embedding_overhead_gb)
        return transformer_weights / self.num_layers

    def kv_cache_gb(self, context_length: int, kv_bytes: int = 2) -> float:
        """Estimate KV cache footprint in GB for a given context window."""
        if context_length <= 0:
            return 0.0
        # 2 tensors (K and V) per layer * num_kv_heads * head_dim * bytes * tokens
        total_bytes = (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * kv_bytes
            * context_length
        )
        return total_bytes / 1e9

    def with_quantization(self, quantization: str) -> ModelSpec:
        return ModelSpec(
            name=self.name,
            params_b=self.params_b,
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            quantization=quantization,
            is_moe=self.is_moe,
            active_params_b=self.active_params_b,
            embedding_overhead_gb=self.embedding_overhead_gb,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights_size_gb"] = round(self.weights_size_gb(), 3)
        data["layer_size_gb"] = round(self.layer_size_gb(), 4)
        return data


@dataclass
class TierAllocation:
    """Layer placement and performance projection across GPU, RAM, and SSD tiers."""

    model_name: str
    quantization: str
    context_length: int
    total_layers: int
    gpu_layers: int
    ram_layers: int
    ssd_layers: int
    gpu_gb: float
    ram_gb: float
    ssd_gb: float
    kv_cache_gb: float
    kv_tier: str
    estimated_tok_per_sec: float
    estimated_ttft_ms: float
    bottleneck_tier: str
    feasible: bool
    strategy: str
    quality_score: float
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def gpu_ratio(self) -> float:
        return self.gpu_layers / self.total_layers if self.total_layers else 0.0

    @property
    def ram_ratio(self) -> float:
        return self.ram_layers / self.total_layers if self.total_layers else 0.0

    @property
    def ssd_ratio(self) -> float:
        return self.ssd_layers / self.total_layers if self.total_layers else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceRequest:
    """Incoming inference request to be routed across local models and memory tiers."""

    prompt: str
    model: str | None = None
    quantization: str | None = None
    policy: str = "auto"  # auto | low_latency | high_quality | memory_saver
    context_length: int = 4096
    max_tokens: int = 128
    max_latency_ms: float | None = None
    min_params_b: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceResponse:
    """Output from executing or simulating a routed inference request."""

    request_id: str
    model: str
    quantization: str
    policy_used: str
    backend: str
    output_text: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tok_per_sec: float
    allocation: TierAllocation
    command_preview: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class BenchmarkResult:
    """Single model/configuration benchmark result."""

    model: str
    quantization: str
    context_length: int
    strategy: str
    gpu_layers: int
    ram_layers: int
    ssd_layers: int
    projected_tok_per_sec: float
    measured_tok_per_sec: float
    ttft_ms: float
    total_latency_ms: float
    memory_footprint_gb: float
    feasible: bool
    bottleneck_tier: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
