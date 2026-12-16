"""Unit tests for HybridPlanner and ModelRegistry."""

import unittest

from hybrid_router.models import HardwareProfile, ModelSpec
from hybrid_router.planner import HybridPlanner, ModelRegistry
from hybrid_router.profiler import HardwareProfiler


class TestPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ModelRegistry()
        self.planner = HybridPlanner()

    def test_full_gpu_placement_8b_on_rtx4090(self) -> None:
        hw = HardwareProfiler.get_preset("rtx4090-24g-64g-nvme")
        model = self.registry.get("llama-3.1-8b", quantization="q4_k_m")
        alloc = self.planner.plan(model, hw, context_length=8192)
        self.assertTrue(alloc.feasible)
        self.assertEqual(alloc.strategy, "full_gpu")
        self.assertEqual(alloc.gpu_layers, model.num_layers)
        self.assertEqual(alloc.ram_layers, 0)
        self.assertEqual(alloc.ssd_layers, 0)
        self.assertEqual(alloc.kv_tier, "gpu")
        self.assertGreater(alloc.estimated_tok_per_sec, 40.0)

    def test_gpu_ram_hybrid_32b_on_rtx3060_32g(self) -> None:
        hw = HardwareProfiler.get_preset("rtx3060-12g-32g-nvme")
        model = self.registry.get("qwen2.5-32b", quantization="q4_k_m")
        alloc = self.planner.plan(model, hw, context_length=4096)
        self.assertTrue(alloc.feasible)
        self.assertEqual(alloc.strategy, "gpu_ram_hybrid")
        self.assertGreater(alloc.gpu_layers, 0)
        self.assertGreater(alloc.ram_layers, 0)
        self.assertEqual(alloc.ssd_layers, 0)

    def test_gpu_ram_ssd_mmap_70b_on_laptop_8g_16g(self) -> None:
        hw = HardwareProfiler.get_preset("laptop-8g-16g-nvme")
        model = self.registry.get("llama-3.3-70b", quantization="q4_k_m")
        alloc = self.planner.plan(model, hw, context_length=4096)
        self.assertTrue(alloc.feasible)
        self.assertEqual(alloc.strategy, "gpu_ram_ssd_mmap")
        self.assertGreater(alloc.ssd_layers, 0)
        self.assertEqual(alloc.bottleneck_tier, "ssd")
        self.assertLess(alloc.estimated_tok_per_sec, 5.0)
        self.assertTrue(any("SSD mmap" in w for w in alloc.warnings))

    def test_cpu_only_placement(self) -> None:
        hw = HardwareProfiler.get_preset("cpu-only-64g-nvme")
        model = self.registry.get("llama-3.1-8b", quantization="q4_k_m")
        alloc = self.planner.plan(model, hw, context_length=4096)
        self.assertTrue(alloc.feasible)
        self.assertEqual(alloc.strategy, "ram_cpu")
        self.assertEqual(alloc.gpu_layers, 0)
        self.assertEqual(alloc.ram_layers, model.num_layers)
        self.assertEqual(alloc.kv_tier, "ram")

    def test_infeasible_when_ssd_too_small(self) -> None:
        tiny_ssd_hw = HardwareProfile(
            name="tiny-ssd",
            gpu_name="None",
            gpu_vram_gb=8.0,
            gpu_bandwidth_gbps=256.0,
            ram_gb=16.0,
            ram_bandwidth_gbps=40.0,
            ssd_free_gb=10.0,
            ssd_read_gbps=3.0,
        )
        model = self.registry.get("llama-3.3-70b", quantization="q4_k_m")
        alloc = self.planner.plan(model, tiny_ssd_hw, context_length=4096)
        self.assertFalse(alloc.feasible)
        self.assertEqual(alloc.strategy, "infeasible")

    def test_min_vram_policy_caps_gpu_layers(self) -> None:
        hw = HardwareProfiler.get_preset("rtx4090-24g-64g-nvme")
        model = self.registry.get("qwen2.5-14b", quantization="q4_k_m")
        balanced = self.planner.plan(model, hw, context_length=4096, policy="balanced")
        min_vram = self.planner.plan(model, hw, context_length=4096, policy="min_vram")
        self.assertLessEqual(min_vram.gpu_layers, balanced.gpu_layers)

    def test_sweep_quantizations_ranks_feasible_first(self) -> None:
        hw = HardwareProfiler.get_preset("laptop-8g-16g-nvme")
        model = self.registry.get("qwen2.5-14b")
        plans = self.planner.sweep_quantizations(model, hw, context_length=4096)
        self.assertGreaterEqual(len(plans), 4)
        # First plan should be feasible and faster than or equal to the slowest feasible plan
        feasible = [p for p in plans if p.feasible]
        self.assertGreater(len(feasible), 0)
        self.assertTrue(plans[0].feasible)

    def test_custom_model_registration(self) -> None:
        custom = ModelSpec(
            name="phi-4-14b",
            params_b=14.0,
            num_layers=40,
            hidden_size=5120,
            num_kv_heads=10,
            head_dim=128,
        )
        self.registry.register(custom)
        fetched = self.registry.get("phi-4-14b", quantization="q8_0")
        self.assertEqual(fetched.quantization, "q8_0")
        with self.assertRaises(ValueError):
            self.registry.get("nonexistent-model")


if __name__ == "__main__":
    unittest.main()
