"""Unit tests for HybridInferenceRouter, LlamaCppCommandBuilder, and BenchmarkSuite."""

import unittest

from hybrid_router.benchmark import BenchmarkSuite
from hybrid_router.models import InferenceRequest
from hybrid_router.profiler import HardwareProfiler
from hybrid_router.router import (
    HybridInferenceRouter,
    LlamaCppCommandBuilder,
    SimulatedHybridBackend,
)


class TestRouterAndBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = HardwareProfiler.get_preset("rtx3060-12g-32g-nvme")
        self.router = HybridInferenceRouter(
            hardware=self.hw,
            backend=SimulatedHybridBackend(time_scale=0.0),
        )

    def test_low_latency_vs_high_quality_routing(self) -> None:
        fast_resp = self.router.route(
            InferenceRequest(prompt="Hi", policy="low_latency", max_tokens=32)
        )
        quality_resp = self.router.route(
            InferenceRequest(prompt="Analyze tradeoffs", policy="high_quality", max_tokens=32)
        )
        self.assertEqual(fast_resp.model, "llama-3.1-8b")
        self.assertEqual(quality_resp.model, "llama-3.3-70b")
        self.assertGreater(fast_resp.tok_per_sec, quality_resp.tok_per_sec)

    def test_auto_policy_adapts_to_prompt_complexity(self) -> None:
        short_resp = self.router.route(
            InferenceRequest(prompt="What is 2+2?", policy="auto", max_tokens=16)
        )
        complex_resp = self.router.route(
            InferenceRequest(
                prompt=(
                    "Analyze, compare, and design a step-by-step architecture to refactor "
                    "a distributed scheduler and explain every tradeoff in detail. "
                    + " ".join(["context"] * 120)
                ),
                policy="auto",
                max_tokens=32,
            )
        )
        self.assertEqual(short_resp.policy_used, "low_latency")
        self.assertEqual(complex_resp.policy_used, "high_quality")

    def test_explicit_model_with_auto_quant(self) -> None:
        resp = self.router.route(
            InferenceRequest(
                prompt="Test auto quantization",
                model="qwen2.5-14b",
                quantization="auto",
                max_tokens=16,
            )
        )
        self.assertEqual(resp.model, "qwen2.5-14b")
        self.assertEqual(resp.policy_used, "explicit_auto_quant")
        self.assertTrue(resp.allocation.feasible)

    def test_impossible_constraints_raise_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError):
            self.router.route(
                InferenceRequest(
                    prompt="Needs impossible SLA",
                    min_params_b=70.0,
                    max_latency_ms=5.0,
                )
            )

    def test_metrics_accumulate(self) -> None:
        self.router.route(InferenceRequest(prompt="One", policy="low_latency", max_tokens=20))
        self.router.route(InferenceRequest(prompt="Two", policy="memory_saver", max_tokens=30))
        metrics = self.router.metrics.to_dict()
        self.assertEqual(metrics["total_requests"], 2)
        self.assertEqual(metrics["total_generated_tokens"], 50)
        self.assertGreater(metrics["avg_tok_per_sec"], 0.0)

    def test_llama_cpp_command_builder_flags(self) -> None:
        # Hybrid GPU+RAM+SSD should include --mmap and --no-kv-offload when KV is in RAM
        resp_70b = self.router.route(
            InferenceRequest(prompt="test", model="llama-3.3-70b", quantization="q4_k_m", max_tokens=16)
        )
        cmd_70b = LlamaCppCommandBuilder.build_command(
            model=self.router.registry.get("llama-3.3-70b", "q4_k_m"),
            allocation=resp_70b.allocation,
            hardware=self.hw,
        )
        self.assertIn("--mmap", cmd_70b)
        self.assertIn("-ngl", cmd_70b)

        # Full GPU should include --no-mmap
        resp_8b = self.router.route(
            InferenceRequest(prompt="test", model="llama-3.1-8b", quantization="q4_k_m", max_tokens=16)
        )
        cmd_8b = LlamaCppCommandBuilder.build_command(
            model=self.router.registry.get("llama-3.1-8b", "q4_k_m"),
            allocation=resp_8b.allocation,
            hardware=self.hw,
        )
        self.assertIn("--no-mmap", cmd_8b)

    def test_benchmark_suite_runs_and_formats(self) -> None:
        suite = BenchmarkSuite()
        report = suite.run(
            hardware=self.hw,
            models=["llama-3.1-8b", "qwen2.5-32b", "llama-3.3-70b"],
            run_io_probe=True,
            io_probe_mb=1.0,
        )
        self.assertEqual(len(report.results), 3)
        self.assertIsNotNone(report.io_probe)
        table = report.to_table()
        self.assertIn("llama-3.1-8b", table)
        self.assertIn("I/O Probe", table)
        json_out = report.to_json()
        self.assertIn("rtx3060-12g-32g-nvme", json_out)


if __name__ == "__main__":
    unittest.main()
