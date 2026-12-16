"""Unit tests for data models and hardware profiler."""

import tempfile
import unittest

from hybrid_router.models import HardwareProfile, ModelSpec
from hybrid_router.profiler import HardwareProfiler


class TestModels(unittest.TestCase):
    def test_model_spec_footprint_and_kv_cache(self) -> None:
        spec = ModelSpec(
            name="test-70b",
            params_b=70.0,
            num_layers=80,
            hidden_size=8192,
            num_kv_heads=8,
            head_dim=128,
            quantization="q4_k_m",
        )
        self.assertGreater(spec.weights_size_gb(), 40.0)
        self.assertLess(spec.weights_size_gb(), 50.0)
        self.assertAlmostEqual(
            spec.layer_size_gb() * spec.num_layers + spec.embedding_overhead_gb,
            spec.weights_size_gb(),
            places=3,
        )
        kv_8k = spec.kv_cache_gb(8192)
        self.assertGreater(kv_8k, 2.5)
        self.assertLess(kv_8k, 3.0)
        self.assertEqual(spec.kv_cache_gb(0), 0.0)

    def test_moe_active_fraction(self) -> None:
        moe = ModelSpec(
            name="mixtral",
            params_b=46.7,
            num_layers=32,
            hidden_size=4096,
            num_kv_heads=8,
            head_dim=128,
            quantization="q4_k_m",
            is_moe=True,
            active_params_b=12.9,
        )
        self.assertLess(moe.active_fraction, 0.3)

    def test_invalid_quantization_or_params_raise(self) -> None:
        with self.assertRaises(ValueError):
            ModelSpec(
                name="bad",
                params_b=7.0,
                num_layers=32,
                hidden_size=4096,
                num_kv_heads=8,
                head_dim=128,
                quantization="int1_invalid",
            )
        with self.assertRaises(ValueError):
            ModelSpec(
                name="bad",
                params_b=-1.0,
                num_layers=32,
                hidden_size=4096,
                num_kv_heads=8,
                head_dim=128,
            )

    def test_hardware_usable_budgets_clamp_at_zero(self) -> None:
        hw = HardwareProfile(
            name="tiny",
            gpu_name="None",
            gpu_vram_gb=0.2,
            gpu_bandwidth_gbps=0.0,
            ram_gb=2.0,
            ram_bandwidth_gbps=20.0,
            ssd_free_gb=10.0,
            ssd_read_gbps=1.0,
            vram_reserve_gb=0.75,
            os_reserve_ram_gb=4.0,
        )
        self.assertEqual(hw.usable_vram_gb, 0.0)
        self.assertEqual(hw.usable_ram_gb, 0.0)


class TestHardwareProfiler(unittest.TestCase):
    def test_presets(self) -> None:
        presets = HardwareProfiler.list_presets()
        self.assertIn("rtx3060-12g-32g-nvme", presets)
        hw = HardwareProfiler.get_preset("rtx3060-12g-32g-nvme")
        self.assertEqual(hw.gpu_vram_gb, 12.0)
        with self.assertRaises(ValueError):
            HardwareProfiler.get_preset("does-not-exist")

    def test_detect_ram_and_local(self) -> None:
        ram_gb = HardwareProfiler.detect_ram_gb()
        self.assertGreater(ram_gb, 0.0)
        local_hw = HardwareProfiler.detect_local(probe_ssd=False)
        self.assertEqual(local_hw.name, "local-detected")
        self.assertGreater(local_hw.ram_gb, 0.0)
        self.assertGreater(local_hw.cpu_cores, 0)

    def test_io_probe_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = HardwareProfiler.probe_io_bandwidth(sample_mb=2.0, target_dir=tmpdir)
            self.assertGreaterEqual(res.sample_mb, 2.0)
            self.assertGreater(res.ram_bandwidth_gbps, 0.0)
            self.assertGreater(res.ssd_read_gbps, 0.0)
            self.assertGreater(res.ssd_write_gbps, 0.0)

        with self.assertRaises(ValueError):
            HardwareProfiler.probe_io_bandwidth(sample_mb=0.0)


if __name__ == "__main__":
    unittest.main()
