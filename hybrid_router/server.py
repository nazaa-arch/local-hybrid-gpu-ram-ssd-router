"""HTTP API wrapper for the Hybrid GPU+RAM+SSD Router (FastAPI optional + stdlib server)."""

from __future__ import annotations

import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hybrid_router.benchmark import BenchmarkSuite
from hybrid_router.models import HardwareProfile, InferenceRequest
from hybrid_router.planner import HybridPlanner, ModelRegistry
from hybrid_router.profiler import HardwareProfiler
from hybrid_router.router import (
    HttpUpstreamBackend,
    HybridInferenceRouter,
    InferenceBackend,
    LlamaCppCommandBuilder,
    SimulatedHybridBackend,
)


class RouterService:
    """Framework-agnostic service layer backing both stdlib HTTP and FastAPI endpoints."""

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        upstream_url: str | None = None,
    ) -> None:
        self.hardware = hardware or HardwareProfiler.detect_local(probe_ssd=False)
        self.registry = ModelRegistry()
        self.planner = HybridPlanner()
        self.backend: InferenceBackend = (
            HttpUpstreamBackend(upstream_url) if upstream_url else SimulatedHybridBackend()
        )
        self.router = HybridInferenceRouter(
            hardware=self.hardware,
            registry=self.registry,
            planner=self.planner,
            backend=self.backend,
        )
        self.benchmarker = BenchmarkSuite(registry=self.registry, planner=self.planner)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.backend.name,
            "hardware_profile": self.hardware.name,
        }

    def get_hardware(self, preset: str | None = None) -> dict[str, Any]:
        hw = HardwareProfiler.get_preset(preset) if preset else self.hardware
        return {"hardware": hw.to_dict(), "presets": HardwareProfiler.list_presets()}

    def list_models(self) -> dict[str, Any]:
        return {"models": [m.to_dict() for m in self.registry.list_models()]}

    def get_metrics(self) -> dict[str, Any]:
        return {"metrics": self.router.metrics.to_dict()}

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_name = str(payload.get("model") or "llama-3.3-70b")
        quant = payload.get("quantization")
        ctx = int(payload.get("context_length") or 8192)
        policy = str(payload.get("policy") or "balanced")
        preset = payload.get("preset")
        sweep = bool(payload.get("sweep", False))

        hw = HardwareProfiler.get_preset(preset) if preset else self.hardware
        model = self.registry.get(model_name, quantization=quant)

        if sweep:
            plans = self.planner.sweep_quantizations(model, hw, context_length=ctx)
            return {"hardware": hw.to_dict(), "plans": [p.to_dict() for p in plans]}

        alloc = self.planner.plan(model, hw, context_length=ctx, policy=policy)
        cmd = LlamaCppCommandBuilder.build_command(model, alloc, hw)
        return {
            "hardware": hw.to_dict(),
            "model": model.to_dict(),
            "allocation": alloc.to_dict(),
            "llama_cpp_command": cmd,
        }

    def route(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("'prompt' must be a non-empty string.")
        req = InferenceRequest(
            prompt=prompt,
            model=payload.get("model"),
            quantization=payload.get("quantization"),
            policy=str(payload.get("policy") or "auto"),
            context_length=int(payload.get("context_length") or 4096),
            max_tokens=int(payload.get("max_tokens") or 128),
            max_latency_ms=(
                float(payload["max_latency_ms"])
                if payload.get("max_latency_ms") is not None
                else None
            ),
            min_params_b=(
                float(payload["min_params_b"])
                if payload.get("min_params_b") is not None
                else None
            ),
        )
        resp = self.router.route(req)
        return resp.to_dict()

    def benchmark(self, payload: dict[str, Any]) -> dict[str, Any]:
        preset = payload.get("preset")
        hw = HardwareProfiler.get_preset(preset) if preset else self.hardware
        models = payload.get("models")
        quant = str(payload.get("quantization") or "q4_k_m")
        ctx = int(payload.get("context_length") or 4096)
        max_tokens = int(payload.get("max_tokens") or 64)
        run_io_probe = bool(payload.get("run_io_probe", False))
        io_probe_mb = float(payload.get("io_probe_mb") or 4.0)

        report = self.benchmarker.run(
            hardware=hw,
            models=models,
            quantization=quant,
            context_length=ctx,
            max_tokens=max_tokens,
            run_io_probe=run_io_probe,
            io_probe_mb=io_probe_mb,
        )
        return report.to_dict()


def create_stdlib_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    service: RouterService | None = None,
) -> ThreadingHTTPServer:
    """Create a zero-dependency ThreadingHTTPServer exposing the router REST API."""
    svc = service or RouterService()

    class _Handler(BaseHTTPRequestHandler):
        server_version = "HybridRouterHTTP/0.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep server output clean; callers can inspect metrics/logs explicitly

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path == "/health":
                    self._send_json(HTTPStatus.OK, svc.health())
                elif path == "/v1/hardware":
                    self._send_json(HTTPStatus.OK, svc.get_hardware())
                elif path == "/v1/models":
                    self._send_json(HTTPStatus.OK, svc.list_models())
                elif path == "/v1/metrics":
                    self._send_json(HTTPStatus.OK, svc.get_metrics())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                payload = self._read_json_body()
                if path == "/v1/plan":
                    self._send_json(HTTPStatus.OK, svc.plan(payload))
                elif path == "/v1/route":
                    self._send_json(HTTPStatus.OK, svc.route(payload))
                elif path == "/v1/benchmark":
                    self._send_json(HTTPStatus.OK, svc.benchmark(payload))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def create_fastapi_app(
    hardware: HardwareProfile | None = None,
    upstream_url: str | None = None,
) -> Any:
    """Create a FastAPI application wrapping RouterService (requires optional `fastapi`)."""
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise ImportError(
            "FastAPI is not installed. Install optional dependencies (`pip install fastapi uvicorn`) "
            "or run the built-in stdlib HTTP server (`python -m hybrid_router serve --backend stdlib`)."
        ) from exc

    svc = RouterService(hardware=hardware, upstream_url=upstream_url)
    app = FastAPI(
        title="Local Hybrid GPU+RAM+SSD Inference Router",
        version="0.1.0",
        description="Benchmark and route large local LLM inference across GPU VRAM, system RAM, and NVMe SSD.",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return svc.health()

    @app.get("/v1/hardware")
    def hardware_info(preset: str | None = None) -> dict[str, Any]:
        try:
            return svc.get_hardware(preset=preset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return svc.list_models()

    @app.get("/v1/metrics")
    def metrics() -> dict[str, Any]:
        return svc.get_metrics()

    @app.post("/v1/plan")
    def plan(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return svc.plan(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/route")
    def route(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return svc.route(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/benchmark")
    def benchmark(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return svc.benchmark(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    backend: str = "auto",
    hardware: HardwareProfile | None = None,
    upstream_url: str | None = None,
) -> None:
    """Start the HTTP API server using FastAPI/uvicorn if available, or stdlib fallback."""
    if backend not in ("auto", "fastapi", "stdlib"):
        raise ValueError("backend must be one of: auto, fastapi, stdlib")

    if backend in ("auto", "fastapi"):
        try:
            import uvicorn  # type: ignore[import-not-found]

            app = create_fastapi_app(hardware=hardware, upstream_url=upstream_url)
            uvicorn.run(app, host=host, port=port)
            return
        except ImportError:
            if backend == "fastapi":
                raise

    svc = RouterService(hardware=hardware, upstream_url=upstream_url)
    httpd = create_stdlib_server(host=host, port=port, service=svc)
    actual_host, actual_port = httpd.server_address[:2]
    print(f"Hybrid Router stdlib HTTP server listening on http://{actual_host}:{actual_port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


__all__ = [
    "RouterService",
    "create_fastapi_app",
    "create_stdlib_server",
    "serve",
]
