# Local Hybrid GPU+RAM+SSD Inference Wrapper & Router

[![CI](https://github.com/nazaa-arch/local-hybrid-gpu-ram-ssd-router/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/local-hybrid-gpu-ram-ssd-router/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A lightweight, zero-dependency Python CLI, planning library, and FastAPI/HTTP wrapper for **benchmarking, placing, and routing large local LLM inference across hybrid GPU VRAM, system RAM, and NVMe SSD (`mmap`) tiers** on consumer hardware.

## Why This Exists

Running 32B, 70B, or MoE open-weights models on consumer desktops and laptops (e.g., an 8–12 GB GPU + 16–32 GB RAM + NVMe SSD) requires careful tier placement:

- **VRAM (`GPU`)** delivers 250–1,000+ GB/s for hot transformer blocks and KV cache.
- **System RAM (`RAM`)** acts as a 40–80 GB/s CPU-offload tier for overflow layers.
- **NVMe SSD (`SSD mmap`)** provides high-capacity spill storage (3–7 GB/s) when models exceed combined VRAM + RAM.

`local-hybrid-gpu-ram-ssd-router` models per-layer memory footprints, KV cache budgets, and bandwidth bottlenecks so you can plan optimal `llama.cpp` splits, benchmark local RAM/SSD throughput, and route incoming prompts across a model ladder via CLI or HTTP/FastAPI.

## Key Features

- **Zero-Dependency Core**: Pure Python 3.10+ standard library core (`hybrid_router`) — runs CLI, planner, benchmarks, unit tests, and a multi-threaded HTTP API server with **zero pip installs**.
- **Optional FastAPI Wrapper**: Plug-and-play `create_fastapi_app()` wrapper with OpenAPI docs when `fastapi` + `uvicorn` are installed.
- **Hardware Profiler & Safe I/O Micro-Benchmark**: Detects local RAM, CPU cores, free disk, and NVIDIA GPU (`nvidia-smi` when available), plus preset consumer profiles (`rtx3060-12g-32g-nvme`, `rtx4090-24g-64g-nvme`, `laptop-8g-16g-nvme`, `apple-m3-max-48g`, `cpu-only-64g-nvme`) and isolated temporary-file SSD/RAM read probes.
- **Analytical GPU+RAM+SSD Layer Planner**: Splits transformer blocks and KV cache across tiers, classifies strategy (`full_gpu`, `gpu_ram_hybrid`, `gpu_ram_ssd_mmap`, `ram_cpu`, `ram_ssd_mmap`), estimates `tok/s` and TTFT, and emits ready-to-run `llama-cli` arguments (`-ngl`, `--mmap`/`--no-mmap`, `--mlock`, `--no-kv-offload`).
- **Policy-Driven Inference Router**: Routes prompts across candidate models using `auto`, `low_latency`, `high_quality`, or `memory_saver` policies with latency/parameter constraints and live routing metrics.

## Architecture

```text
Incoming Prompt / API Request
        │
        ▼
┌─────────────────────────────────────────┐
│ HybridInferenceRouter                   │
│  - Policies: auto / low_latency /       │
│              high_quality / memory_saver│
└───────────────────┬─────────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
┌───────────────────┐   ┌──────────────────────────┐
│ HardwareProfiler  │   │ HybridPlanner            │
│ - OS RAM/CPU/Disk │   │ - Layer & KV cache sizing│
│ - nvidia-smi      │   │ - GPU -> RAM -> SSD split│
│ - RAM/SSD I/O test│   │ - Roofline tok/s & TTFT  │
└───────────────────┘   └───────────┬──────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────┐
        ▼                           ▼                       ▼
SimulatedHybridBackend    LlamaCppCommandBuilder    HttpUpstreamBackend
(dry-run & benchmark)     (-ngl, --mmap, --mlock)   (llama-server / Ollama)
```

## Installation

### Zero-Dependency Usage (Recommended Quickstart)

Clone the repository and run directly with Python 3.10+:

```bash
git clone <repo-url>
cd local-hybrid-gpu-ram-ssd-router
python -m hybrid_router --help
```

### Optional FastAPI + Uvicorn Extra

```bash
pip install -e ".[fastapi]"
```

## Usage Examples

### 1. Inspect Hardware & Run Safe SSD/RAM Bandwidth Probe

```bash
python -m hybrid_router hardware --probe-ssd
python -m hybrid_router hardware --list-presets
```

### 2. Plan GPU+RAM+SSD Layer Placement for a 70B Model

```bash
python -m hybrid_router plan llama-3.3-70b --quant q4_k_m --ctx 8192 --profile rtx3060-12g-32g-nvme
```

Sweep quantizations to compare speed vs. quality:

```bash
python -m hybrid_router plan llama-3.3-70b --sweep --profile rtx3060-12g-32g-nvme
```

### 3. Route Prompts Across a Model Ladder

```bash
# Short prompt -> automatically favors fast GPU-resident model
python -m hybrid_router route --prompt "Summarize HTTP status 429." --profile rtx3060-12g-32g-nvme

# Complex reasoning prompt -> routes to higher-capacity hybrid tier
python -m hybrid_router route \
  --prompt "Analyze tradeoffs and design a step-by-step architecture for hybrid KV cache offloading." \
  --policy auto \
  --profile rtx3060-12g-32g-nvme
```

### 4. Run Hybrid Tier Benchmark Suite

```bash
python -m hybrid_router benchmark --profile rtx3060-12g-32g-nvme --io-mb 8
```

### 5. Start the HTTP / FastAPI Wrapper Server

```bash
# Uses FastAPI+Uvicorn if installed, otherwise falls back cleanly to stdlib ThreadingHTTPServer
python -m hybrid_router serve --host 127.0.0.1 --port 8000 --profile rtx3060-12g-32g-nvme
```

Example API calls:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"model":"llama-3.3-70b","quantization":"q4_k_m","context_length":8192}'
curl -X POST http://127.0.0.1:8000/v1/route \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Compare DDR5 RAM vs NVMe SSD layer offloading","policy":"auto"}'
```

### 6. Python Package Usage

```python
from hybrid_router import (
    HardwareProfiler,
    HybridInferenceRouter,
    InferenceRequest,
)

hw = HardwareProfiler.get_preset("rtx3060-12g-32g-nvme")
router = HybridInferenceRouter(hardware=hw)

response = router.route(
    InferenceRequest(
        prompt="Explain why SSD mmap decode is bandwidth-bound.",
        policy="auto",
        max_tokens=128,
    )
)
print(response.model, response.allocation.strategy, response.tok_per_sec)
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
