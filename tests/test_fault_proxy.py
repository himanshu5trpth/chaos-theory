"""Tests for the optional bounded local HTTP/TCP fault-proxy adapter."""

from __future__ import annotations

import socket
import sys
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chaos_theory.fault_proxy import (
    PROXY_BANDWIDTH,
    PROXY_LATENCY,
    PROXY_RESET,
    LocalFaultProxy,
)
from chaos_theory.models import ComponentSpec, FaultHypothesis
from chaos_theory.policy import (
    MAX_BANDWIDTH_KB_PER_SEC,
    MAX_DURATION_MS,
    MAX_LATENCY_MS,
    SafetyPolicyError,
    is_safe_local_target,
    validate_hypothesis_bounds,
)

RESPONSE_BODY = b"chaos-local-ok"


class _LocalHttpHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = getattr(self.server, "response_body", RESPONSE_BODY)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _start_http_server(body: bytes = RESPONSE_BODY) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalHttpHandler)
    server.response_body = body
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    return server, server_thread


def _stop_http_server(server: ThreadingHTTPServer, server_thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    server_thread.join(timeout=2.0)


def _hypothesis(
    *,
    fault_type: str = PROXY_LATENCY,
    intensity: float = 100.0,
    duration_ms: int = 1000,
) -> FaultHypothesis:
    return FaultHypothesis(
        id="hyp-proxy-test",
        target_id="local-http",
        fault_type=fault_type,
        intensity=intensity,
        duration_ms=duration_ms,
        risk_score=0.5,
        rationale="test",
        expected_guardrail="bounded local test",
    )


class TestFaultProxyValidation(unittest.TestCase):
    def test_localhost_only_target_validation_uses_is_safe_local_target(self) -> None:
        local_comp = ComponentSpec(
            id="local-http",
            name="Local HTTP",
            kind="http",
            endpoint="http://127.0.0.1:18080",
            environment="local",
            tags=("local",),
        )
        ok, _ = is_safe_local_target(local_comp)
        self.assertTrue(ok)

        prod_comp = ComponentSpec(
            id="prod-http",
            name="Production HTTP",
            kind="http",
            endpoint="http://127.0.0.1:18080",
            environment="production",
            tags=("prod",),
        )
        blocked, reason = is_safe_local_target(prod_comp)
        self.assertFalse(blocked)
        self.assertIn("Blocked", reason)

        with patch(
            "chaos_theory.fault_proxy.is_safe_local_target",
            wraps=is_safe_local_target,
        ) as check_target:
            LocalFaultProxy(
                "http://127.0.0.1:18080",
                fault_type=PROXY_LATENCY,
                intensity=10.0,
                duration_ms=100,
            )
        check_target.assert_called_once()
        checked_component = check_target.call_args.args[0]
        self.assertIsInstance(checked_component, ComponentSpec)
        self.assertEqual(checked_component.endpoint, "http://127.0.0.1:18080")

    def test_rejects_non_local_and_non_proxy_targets(self) -> None:
        bad_targets = [
            "http://example.com:8080",
            "http://api.example.com",
            "http://192.168.1.20:8080",
            "http://10.0.0.5:8080",
            "http://0.0.0.0:8080",
            "http://localhost.evil.example:8080",
            "https://example.com",
            "ftp://127.0.0.1:2121",
            "mem://fallback-queue",
            "local://task-router",
        ]
        for target in bad_targets:
            with self.subTest(target=target):
                with self.assertRaises(SafetyPolicyError):
                    LocalFaultProxy(
                        target,
                        fault_type=PROXY_LATENCY,
                        intensity=10.0,
                        duration_ms=100,
                    )

    def test_rejects_production_tagged_component_targets(self) -> None:
        comp = ComponentSpec(
            id="prod-local",
            name="Production-tagged local server",
            kind="http",
            endpoint="http://127.0.0.1:8080",
            environment="local",
            tags=("prod",),
        )
        with self.assertRaises(SafetyPolicyError):
            LocalFaultProxy(comp, fault_type=PROXY_RESET, intensity=1.0, duration_ms=100)

    def test_bounded_fault_parameters_validated_via_validate_hypothesis_bounds(self) -> None:
        with patch(
            "chaos_theory.fault_proxy.validate_hypothesis_bounds",
            wraps=validate_hypothesis_bounds,
        ) as check_bounds:
            LocalFaultProxy(
                "http://localhost:8080",
                fault_type=PROXY_BANDWIDTH,
                intensity=128.0,
                duration_ms=1000,
            )
        check_bounds.assert_called_once()
        checked = check_bounds.call_args.args[0]
        self.assertIsInstance(checked, FaultHypothesis)
        self.assertEqual(checked.fault_type, PROXY_BANDWIDTH)
        self.assertEqual(checked.intensity, 128.0)
        self.assertEqual(checked.duration_ms, 1000)

    def test_rejects_unbounded_or_unknown_fault_parameters(self) -> None:
        bad_cases = [
            {"fault_type": "proxy_latency", "intensity": 0, "duration_ms": 1000},
            {"fault_type": "proxy_latency", "intensity": -5, "duration_ms": 1000},
            {"fault_type": "proxy_latency", "intensity": MAX_LATENCY_MS + 1, "duration_ms": 1000},
            {"fault_type": "proxy_latency", "intensity": float("inf"), "duration_ms": 1000},
            {"fault_type": "proxy_latency", "intensity": float("nan"), "duration_ms": 1000},
            {"fault_type": "proxy_reset", "intensity": 0, "duration_ms": 1000},
            {"fault_type": "proxy_reset", "intensity": -1, "duration_ms": 1000},
            {"fault_type": "proxy_reset", "intensity": MAX_LATENCY_MS + 1, "duration_ms": 1000},
            {"fault_type": "proxy_reset", "intensity": float("nan"), "duration_ms": 1000},
            {"fault_type": "proxy_bandwidth", "intensity": 0, "duration_ms": 1000},
            {"fault_type": "proxy_bandwidth", "intensity": -1, "duration_ms": 1000},
            {"fault_type": "proxy_bandwidth", "intensity": float("inf"), "duration_ms": 1000},
            {"fault_type": "proxy_bandwidth", "intensity": MAX_BANDWIDTH_KB_PER_SEC + 1, "duration_ms": 1000},
            {"fault_type": "proxy_latency", "intensity": 10, "duration_ms": 0},
            {"fault_type": "proxy_latency", "intensity": 10, "duration_ms": -1},
            {"fault_type": "proxy_latency", "intensity": 10, "duration_ms": MAX_DURATION_MS + 1},
            {"fault_type": "proxy_shell", "intensity": 10, "duration_ms": 1000},
            {"fault_type": "rm_rf_shell", "intensity": 10, "duration_ms": 1000},
            {"fault_type": "", "intensity": 10, "duration_ms": 1000},
        ]
        for case in bad_cases:
            with self.subTest(case=case):
                fault_type = str(case["fault_type"])
                intensity = case["intensity"]
                duration_ms = case["duration_ms"]
                assert isinstance(intensity, (int, float))
                assert isinstance(duration_ms, int)
                with self.assertRaises(SafetyPolicyError):
                    validate_hypothesis_bounds(
                        _hypothesis(
                            fault_type=fault_type,
                            intensity=float(intensity),
                            duration_ms=duration_ms,
                        )
                    )
                with self.assertRaises(SafetyPolicyError):
                    LocalFaultProxy(
                        "http://127.0.0.1:8080",
                        fault_type=fault_type,
                        intensity=intensity,
                        duration_ms=duration_ms,
                    )

    def test_accepts_boundary_bounded_parameters(self) -> None:
        validate_hypothesis_bounds(
            _hypothesis(intensity=MAX_LATENCY_MS, duration_ms=MAX_DURATION_MS)
        )
        validate_hypothesis_bounds(
            _hypothesis(fault_type=PROXY_RESET, intensity=1.0, duration_ms=1)
        )
        validate_hypothesis_bounds(
            _hypothesis(
                fault_type=PROXY_BANDWIDTH,
                intensity=MAX_BANDWIDTH_KB_PER_SEC,
                duration_ms=MAX_DURATION_MS,
            )
        )


class TestFaultProxyInjection(unittest.TestCase):
    def test_latency_fault_proxy_clean_teardown_in_finally_with_http_server(self) -> None:
        server, server_thread = _start_http_server()
        proxy: LocalFaultProxy | None = None
        proxy_port = 0
        server_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            proxy = LocalFaultProxy(
                server_url,
                fault_type=PROXY_LATENCY,
                intensity=75.0,
                duration_ms=1000,
            )
            proxy.start()
            proxy_port = proxy.listen_port
            started = time.perf_counter()
            with urllib.request.urlopen(f"{proxy.local_url}/health", timeout=5.0) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), RESPONSE_BODY)
            elapsed = time.perf_counter() - started
            self.assertGreaterEqual(elapsed, 0.06)
        finally:
            if proxy is not None:
                proxy.stop()
            _stop_http_server(server, server_thread)

        assert proxy is not None
        self.assertFalse(proxy.is_running)
        self.assertEqual(proxy.active_connections, 0)
        if proxy_port:
            with self.assertRaises(OSError):
                socket.create_connection(("127.0.0.1", proxy_port), timeout=0.2).close()

    def test_reset_fault_proxy_clean_teardown_in_finally_with_http_server(self) -> None:
        server, server_thread = _start_http_server()
        proxy: LocalFaultProxy | None = None
        server_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            proxy = LocalFaultProxy(
                server_url,
                fault_type=PROXY_RESET,
                intensity=1.0,
                duration_ms=1000,
            )
            proxy.start()
            with self.assertRaises(OSError):
                with urllib.request.urlopen(f"{proxy.local_url}/reset", timeout=5.0) as response:
                    response.read()
        finally:
            if proxy is not None:
                proxy.stop()
            _stop_http_server(server, server_thread)

        assert proxy is not None
        self.assertFalse(proxy.is_running)
        self.assertEqual(proxy.active_connections, 0)

    def test_reset_fault_leaves_local_server_usable_after_proxy_teardown(self) -> None:
        server, server_thread = _start_http_server()
        proxy: LocalFaultProxy | None = None
        server_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            proxy = LocalFaultProxy(server_url, fault_type=PROXY_RESET, intensity=1.0, duration_ms=100)
            proxy.start()
            try:
                urllib.request.urlopen(f"{proxy.local_url}/reset", timeout=5.0).read()
            except OSError:
                pass
        finally:
            if proxy is not None:
                proxy.stop()

        try:
            with urllib.request.urlopen(f"{server_url}/direct", timeout=5.0) as response:
                self.assertEqual(response.read(), RESPONSE_BODY)
        finally:
            _stop_http_server(server, server_thread)

    def test_bandwidth_limit_fault_proxy_clean_teardown_in_finally_with_http_server(self) -> None:
        body = b"x" * 512
        server, server_thread = _start_http_server(body=body)
        proxy: LocalFaultProxy | None = None
        server_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            proxy = LocalFaultProxy(
                server_url,
                fault_type=PROXY_BANDWIDTH,
                intensity=1.0,
                duration_ms=1000,
            )
            proxy.start()
            started = time.perf_counter()
            with urllib.request.urlopen(f"{proxy.local_url}/slow", timeout=10.0) as response:
                received = response.read()
            elapsed = time.perf_counter() - started
            self.assertEqual(received, body)
            self.assertGreaterEqual(elapsed, 0.4)
        finally:
            if proxy is not None:
                proxy.stop()
            _stop_http_server(server, server_thread)

        assert proxy is not None
        self.assertFalse(proxy.is_running)
        self.assertEqual(proxy.active_connections, 0)

    def test_stop_is_idempotent_and_context_manager_cleans_up_in_finally(self) -> None:
        server, server_thread = _start_http_server()
        proxy: LocalFaultProxy | None = None
        try:
            proxy = LocalFaultProxy(
                f"http://127.0.0.1:{server.server_address[1]}",
                fault_type=PROXY_LATENCY,
                intensity=10.0,
                duration_ms=100,
            )
            proxy.stop()
            with proxy:
                self.assertTrue(proxy.is_running)
                self.assertTrue(proxy.listen_port)
            self.assertFalse(proxy.is_running)
            proxy.stop()
            self.assertEqual(proxy.active_connections, 0)
        finally:
            if proxy is not None:
                proxy.stop()
            _stop_http_server(server, server_thread)


if __name__ == "__main__":
    unittest.main()
