"""Local Hybrid GPU+RAM+SSD Inference Wrapper & Router."""

from hybrid_router.benchmark import BenchmarkReport, BenchmarkSuite
from hybrid_router.models import (
    QUANTIZATION_SPECS,
    BenchmarkResult,
    HardwareProfile,
    InferenceRequest,
    InferenceResponse,
    ModelSpec,
    QuantizationSpec,
    TierAllocation,
)
from hybrid_router.planner import HybridPlanner, ModelRegistry
from hybrid_router.profiler import HardwareProfiler
from hybrid_router.router import (
    HybridInferenceRouter,
    LlamaCppCommandBuilder,
    SimulatedHybridBackend,
)

__all__ = [
    "QUANTIZATION_SPECS",
    "BenchmarkReport",
    "BenchmarkResult",
    "BenchmarkSuite",
    "HardwareProfile",
    "HardwareProfiler",
    "HybridInferenceRouter",
    "HybridPlanner",
    "InferenceRequest",
    "InferenceResponse",
    "LlamaCppCommandBuilder",
    "ModelRegistry",
    "ModelSpec",
    "QuantizationSpec",
    "SimulatedHybridBackend",
    "TierAllocation",
]

__version__ = "0.1.0"
