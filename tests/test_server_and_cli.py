"""Unit tests for the HTTP API server wrapper and CLI entrypoint."""

import contextlib
import io
import json
import threading
import unittest
import urllib.error
import urllib.request

from hybrid_router.cli import main as cli_main
from hybrid_router.profiler import HardwareProfiler
from hybrid_router.server import RouterService, create_stdlib_server


class TestStdlibHTTPServer(unittest.TestCase):
    def setUp(self) -> None:
        hw = HardwareProfiler.get_preset("rtx3060-12g-32g-nvme")
        self.service = RouterService(hardware=hw)
        self.httpd = create_stdlib_server(host="127.0.0.1", port=0, service=self.service)
        port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)

    def _get(self, path: str) -> tuple[int, dict]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_health_hardware_models(self) -> None:
        status, health = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, hw = self._get("/v1/hardware")
        self.assertEqual(status, 200)
        self.assertEqual(hw["hardware"]["name"], "rtx3060-12g-32g-nvme")

        status, models = self._get("/v1/models")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(models["models"]), 5)

    def test_plan_route_benchmark_and_metrics(self) -> None:
        status, plan = self._post(
            "/v1/plan",
            {"model": "llama-3.3-70b", "quantization": "q4_k_m", "context_length": 4096},
        )
        self.assertEqual(status, 200)
        self.assertEqual(plan["allocation"]["strategy"], "gpu_ram_ssd_mmap")

        status, routed = self._post(
            "/v1/route",
            {"prompt": "Summarize hybrid inference.", "policy": "auto", "max_tokens": 24},
        )
        self.assertEqual(status, 200)
        self.assertIn("output_text", routed)

        status, bench = self._post(
            "/v1/benchmark",
            {"models": ["llama-3.1-8b", "qwen2.5-32b"], "run_io_probe": False},
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(bench["results"]), 2)

        status, metrics = self._get("/v1/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(metrics["metrics"]["total_requests"], 1)

    def test_bad_request_returns_400(self) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/v1/route",
            data=json.dumps({"prompt": ""}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5.0)
        self.assertEqual(ctx.exception.code, 400)


class TestCLI(unittest.TestCase):
    def test_cli_hardware_plan_route_benchmark(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["hardware", "--list-presets", "--json"])
        self.assertEqual(rc, 0)
        self.assertIn("rtx3060-12g-32g-nvme", buf.getvalue())

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                ["plan", "llama-3.3-70b", "--profile", "rtx3060-12g-32g-nvme", "--json"]
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["allocation"]["strategy"], "gpu_ram_ssd_mmap")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "route",
                    "--prompt",
                    "Hello world",
                    "--profile",
                    "rtx3060-12g-32g-nvme",
                    "--max-tokens",
                    "16",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        routed = json.loads(buf.getvalue())
        self.assertEqual(routed["generated_tokens"], 16)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "benchmark",
                    "--models",
                    "llama-3.1-8b",
                    "qwen2.5-32b",
                    "--no-io-probe",
                    "--profile",
                    "laptop-8g-16g-nvme",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(rc, 0)
        bench = json.loads(buf.getvalue())
        self.assertEqual(len(bench["results"]), 2)


if __name__ == "__main__":
    unittest.main()
