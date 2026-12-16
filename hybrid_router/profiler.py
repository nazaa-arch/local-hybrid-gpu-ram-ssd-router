"""Hardware profiling and lightweight storage/RAM bandwidth probing."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from hybrid_router.models import HardwareProfile


PRESET_HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "rtx3060-12g-32g-nvme": HardwareProfile(
        name="rtx3060-12g-32g-nvme",
        gpu_name="NVIDIA RTX 3060 12GB",
        gpu_vram_gb=12.0,
        gpu_bandwidth_gbps=360.0,
        ram_gb=32.0,
        ram_bandwidth_gbps=44.0,
        ssd_free_gb=250.0,
        ssd_read_gbps=4.8,
        cpu_cores=8,
        pcie_bandwidth_gbps=15.8,
    ),
    "rtx4090-24g-64g-nvme": HardwareProfile(
        name="rtx4090-24g-64g-nvme",
        gpu_name="NVIDIA RTX 4090 24GB",
        gpu_vram_gb=24.0,
        gpu_bandwidth_gbps=1008.0,
        ram_gb=64.0,
        ram_bandwidth_gbps=76.0,
        ssd_free_gb=500.0,
        ssd_read_gbps=6.5,
        cpu_cores=16,
        pcie_bandwidth_gbps=25.0,
    ),
    "laptop-8g-16g-nvme": HardwareProfile(
        name="laptop-8g-16g-nvme",
        gpu_name="NVIDIA RTX 4060 Laptop 8GB",
        gpu_vram_gb=8.0,
        gpu_bandwidth_gbps=256.0,
        ram_gb=16.0,
        ram_bandwidth_gbps=52.0,
        ssd_free_gb=120.0,
        ssd_read_gbps=3.5,
        cpu_cores=8,
        pcie_bandwidth_gbps=14.0,
    ),
    "apple-m3-max-48g": HardwareProfile(
        name="apple-m3-max-48g",
        gpu_name="Apple M3 Max Unified",
        gpu_vram_gb=36.0,
        gpu_bandwidth_gbps=400.0,
        ram_gb=48.0,
        ram_bandwidth_gbps=400.0,
        ssd_free_gb=400.0,
        ssd_read_gbps=5.5,
        cpu_cores=14,
        pcie_bandwidth_gbps=200.0,
        vram_reserve_gb=1.5,
        os_reserve_ram_gb=6.0,
    ),
    "cpu-only-64g-nvme": HardwareProfile(
        name="cpu-only-64g-nvme",
        gpu_name="None (CPU+RAM+SSD)",
        gpu_vram_gb=0.0,
        gpu_bandwidth_gbps=0.0,
        ram_gb=64.0,
        ram_bandwidth_gbps=48.0,
        ssd_free_gb=500.0,
        ssd_read_gbps=4.0,
        cpu_cores=16,
        pcie_bandwidth_gbps=0.0,
        vram_reserve_gb=0.0,
    ),
}


@dataclass(frozen=True)
class IOProbeResult:
    """Measured RAM copy and SSD sequential read throughput."""

    sample_mb: float
    ram_bandwidth_gbps: float
    ssd_read_gbps: float
    ssd_write_gbps: float


class HardwareProfiler:
    """Detects local hardware capabilities and runs safe I/O micro-benchmarks."""

    @staticmethod
    def list_presets() -> list[str]:
        return sorted(PRESET_HARDWARE_PROFILES)

    @staticmethod
    def get_preset(name: str) -> HardwareProfile:
        if name not in PRESET_HARDWARE_PROFILES:
            available = ", ".join(sorted(PRESET_HARDWARE_PROFILES))
            raise ValueError(f"Unknown hardware preset '{name}'. Available: {available}")
        return PRESET_HARDWARE_PROFILES[name]

    @staticmethod
    def detect_ram_gb() -> float:
        """Detect total physical RAM in GB using stdlib-only OS probes."""
        system = platform.system()
        if system == "Windows":
            try:
                class _MemoryStatusEx(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = _MemoryStatusEx()
                stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                    return round(stat.ullTotalPhys / (1024**3), 2)
            except Exception:
                pass
        elif system == "Linux":
            try:
                with open("/proc/meminfo", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            kb = int(line.split()[1])
                            return round(kb / (1024**2), 2)
            except OSError:
                pass
        elif system == "Darwin":
            try:
                out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=1.5)
                return round(int(out.strip()) / (1024**3), 2)
            except Exception:
                pass
        return 16.0

    @staticmethod
    def detect_nvidia_gpu() -> tuple[str, float, float]:
        """Attempt to detect an NVIDIA GPU via nvidia-smi; returns (name, vram_gb, est_bw_gbps)."""
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0]
                    vram_mb = float(parts[1])
                    vram_gb = round(vram_mb / 1024.0, 2)
                    est_bw = _estimate_gpu_bandwidth(gpu_name, vram_gb)
                    return gpu_name, vram_gb, est_bw
        except Exception:
            pass
        return "None (CPU fallback)", 0.0, 0.0

    @staticmethod
    def probe_io_bandwidth(
        sample_mb: float = 16.0,
        target_dir: str | Path | None = None,
    ) -> IOProbeResult:
        """Measure RAM buffer copy and temp-file SSD read/write throughput."""
        if sample_mb <= 0:
            raise ValueError("sample_mb must be positive.")

        size_bytes = max(1024 * 1024, int(sample_mb * 1024 * 1024))
        chunk = b"\x5a" * (1024 * 1024)
        repeats = max(1, size_bytes // len(chunk))
        actual_bytes = repeats * len(chunk)

        # RAM copy bandwidth probe
        src = bytearray(actual_bytes)
        t0 = time.perf_counter()
        dst = bytes(src)
        t1 = time.perf_counter()
        del dst
        ram_elapsed = max(t1 - t0, 1e-6)
        ram_gbps = round(min(250.0, (actual_bytes / 1e9) / ram_elapsed), 2)

        # Disk sequential write + read probe in an isolated temporary directory
        base_dir = str(target_dir) if target_dir is not None else None
        with tempfile.TemporaryDirectory(dir=base_dir) as tmpdir:
            probe_file = Path(tmpdir) / "tier_probe.bin"
            w0 = time.perf_counter()
            with open(probe_file, "wb") as fh:
                for _ in range(repeats):
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            w1 = time.perf_counter()

            r0 = time.perf_counter()
            total_read = 0
            with open(probe_file, "rb") as fh:
                while buf := fh.read(1024 * 1024):
                    total_read += len(buf)
            r1 = time.perf_counter()

        write_elapsed = max(w1 - w0, 1e-6)
        read_elapsed = max(r1 - r0, 1e-6)
        write_gbps = round((actual_bytes / 1e9) / write_elapsed, 2)
        read_gbps = round((total_read / 1e9) / read_elapsed, 2)

        return IOProbeResult(
            sample_mb=round(actual_bytes / (1024 * 1024), 2),
            ram_bandwidth_gbps=ram_gbps,
            ssd_read_gbps=read_gbps,
            ssd_write_gbps=write_gbps,
        )

    @classmethod
    def detect_local(
        cls,
        probe_ssd: bool = False,
        probe_mb: float = 16.0,
        target_dir: str | Path | None = None,
    ) -> HardwareProfile:
        """Build a HardwareProfile from the live host machine."""
        ram_gb = cls.detect_ram_gb()
        cpu_cores = os.cpu_count() or 4
        disk_target = Path(target_dir) if target_dir is not None else Path.cwd()
        usage = shutil.disk_usage(disk_target)
        ssd_free_gb = round(usage.free / (1024**3), 2)

        gpu_name, gpu_vram_gb, gpu_bw = cls.detect_nvidia_gpu()

        ram_bw = 42.0
        ssd_read_gbps = 3.5
        if probe_ssd:
            io_res = cls.probe_io_bandwidth(sample_mb=probe_mb, target_dir=disk_target)
            # Cap single-threaded OS cache-inflated read speed to realistic NVMe range
            ssd_read_gbps = min(7.5, max(0.3, io_res.ssd_read_gbps))
            ram_bw = min(120.0, max(18.0, io_res.ram_bandwidth_gbps))

        return HardwareProfile(
            name="local-detected",
            gpu_name=gpu_name,
            gpu_vram_gb=gpu_vram_gb,
            gpu_bandwidth_gbps=gpu_bw,
            ram_gb=ram_gb,
            ram_bandwidth_gbps=ram_bw,
            ssd_free_gb=ssd_free_gb,
            ssd_read_gbps=ssd_read_gbps,
            cpu_cores=cpu_cores,
            pcie_bandwidth_gbps=15.8 if gpu_vram_gb > 0 else 0.0,
            vram_reserve_gb=0.75 if gpu_vram_gb > 0 else 0.0,
        )


def _estimate_gpu_bandwidth(gpu_name: str, vram_gb: float) -> float:
    lower = gpu_name.lower()
    if "4090" in lower:
        return 1008.0
    if "4080" in lower:
        return 717.0
    if "4070" in lower:
        return 504.0
    if "3090" in lower:
        return 936.0
    if "3080" in lower:
        return 760.0
    if "3060" in lower:
        return 360.0
    if vram_gb >= 20:
        return 750.0
    if vram_gb >= 10:
        return 360.0
    return 240.0
