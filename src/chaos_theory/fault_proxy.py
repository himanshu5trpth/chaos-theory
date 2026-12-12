"""Optional pure-Python local HTTP/TCP fault proxy with bounded fault injection."""

from __future__ import annotations

import socket
import struct
import threading
import time
import uuid
from types import TracebackType
from urllib.parse import urlparse

from .models import ComponentSpec, FaultHypothesis
from .policy import SafetyPolicyError, is_safe_local_target, validate_hypothesis_bounds

PROXY_LATENCY = "proxy_latency"
PROXY_RESET = "proxy_reset"
PROXY_BANDWIDTH = "proxy_bandwidth"

_LOCAL_BIND_HOST = "127.0.0.1"
_LOCAL_TARGET_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PROXY_SCHEMES = frozenset({"http", "https", "tcp"})
_RECV_CHUNK = 65536


def _close_sock(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _reset_sock(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _normalized_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip()
    return endpoint if "://" in endpoint else f"http://{endpoint}"


def _parse_target(endpoint: str) -> tuple[str, int]:
    normalized = _normalized_endpoint(endpoint)
    try:
        parsed = urlparse(normalized)
    except ValueError as exc:
        raise SafetyPolicyError(f"Invalid local target endpoint '{endpoint}'.") from exc
    scheme = parsed.scheme.lower()
    if scheme not in _PROXY_SCHEMES:
        raise SafetyPolicyError(
            f"Blocked target scheme '{parsed.scheme}'; only local http/https/tcp proxy targets are allowed."
        )
    host = (parsed.hostname or "").strip().lower()
    if host not in _LOCAL_TARGET_HOSTS:
        raise SafetyPolicyError(f"Blocked non-local endpoint host '{host}'.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise SafetyPolicyError(f"Invalid local target port in '{endpoint}'.") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    if port <= 0 or port > 65535:
        raise SafetyPolicyError(f"Blocked invalid target port {port}; expected 1..65535.")
    return host, port


def _target_component(target: str | ComponentSpec) -> tuple[ComponentSpec, str]:
    if isinstance(target, ComponentSpec):
        component = target
        endpoint = component.endpoint.strip()
    else:
        endpoint = _normalized_endpoint(str(target))
        component = ComponentSpec(
            id="fault-proxy-target",
            name="Local Fault Proxy Target",
            kind="http",
            endpoint=endpoint,
            environment="local",
            tags=("local", "test"),
        )
    ok, reason = is_safe_local_target(component)
    if not ok:
        raise SafetyPolicyError(reason)
    return component, endpoint


class LocalFaultProxy:
    """Bounded localhost-only TCP fault proxy compatible with Toxiproxy-style local test injection.

    Fault types:
    - proxy_latency: intensity is added latency in milliseconds.
    - proxy_reset: intensity is reset timeout in milliseconds.
    - proxy_bandwidth: intensity is a bandwidth-limit rate in KB/s.

    intensity and duration_ms are checked with validate_hypothesis_bounds.
    """

    def __init__(
        self,
        target: str | ComponentSpec,
        *,
        fault_type: str,
        intensity: float,
        duration_ms: int,
    ) -> None:
        component, endpoint = _target_component(target)
        upstream_host, upstream_port = _parse_target(endpoint)

        if isinstance(intensity, bool):
            raise SafetyPolicyError(f"Fault intensity={intensity} out of bounds; numeric value required.")
        try:
            intensity_value = float(intensity)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SafetyPolicyError(f"Fault intensity={intensity} out of bounds; numeric value required.") from exc

        hypothesis = FaultHypothesis(
            id=f"hyp-proxy-{uuid.uuid4().hex[:12]}",
            target_id=component.id,
            fault_type=fault_type,
            intensity=intensity_value,
            duration_ms=duration_ms,
            risk_score=0.0,
            rationale="Optional bounded local fault-proxy adapter.",
            expected_guardrail="localhost-only target; bounded latency, reset, and bandwidth-limit faults",
        )
        validate_hypothesis_bounds(hypothesis)

        self._target_component = component
        self._upstream_host = upstream_host
        self._upstream_port = upstream_port
        self._fault_type = fault_type
        self._intensity = intensity_value

        self._listen_sock: socket.socket | None = None
        self._listen_port = 0
        self._accept_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._connections: set[socket.socket] = set()
        self._handlers: list[threading.Thread] = []
        self._started = False

    @property
    def local_url(self) -> str:
        return f"http://{_LOCAL_BIND_HOST}:{self._listen_port}"

    @property
    def local_endpoint(self) -> str:
        return f"{_LOCAL_BIND_HOST}:{self._listen_port}"

    @property
    def listen_port(self) -> int:
        return self._listen_port

    @property
    def is_running(self) -> bool:
        return self._started

    @property
    def active_connections(self) -> int:
        with self._lock:
            return len(self._connections)

    def start(self) -> str:
        if self._started:
            raise SafetyPolicyError("Fault proxy already started.")
        listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listen_sock.bind((_LOCAL_BIND_HOST, 0))
            listen_sock.listen(64)
            listen_sock.settimeout(0.1)
        except OSError:
            listen_sock.close()
            raise
        self._listen_sock = listen_sock
        self._listen_port = int(listen_sock.getsockname()[1])
        self._stop_event.clear()
        with self._lock:
            self._connections.clear()
            self._handlers.clear()
        self._started = True
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"chaos-fault-proxy-{self._listen_port}",
            daemon=True,
        )
        self._accept_thread.start()
        return self.local_url

    def stop(self) -> None:
        if not self._started and self._listen_sock is None:
            return
        self._stop_event.set()

        listen_sock = self._listen_sock
        self._listen_sock = None
        if listen_sock is not None:
            try:
                listen_sock.close()
            except OSError:
                pass

        with self._lock:
            socks = list(self._connections)
        for sock in socks:
            _close_sock(sock)

        current_thread = threading.current_thread()
        accept_thread = self._accept_thread
        if accept_thread is not None and accept_thread.is_alive() and accept_thread is not current_thread:
            accept_thread.join(timeout=1.0)

        with self._lock:
            handlers = list(self._handlers)
        for handler in handlers:
            if handler.is_alive() and handler is not current_thread:
                handler.join(timeout=1.0)

        with self._lock:
            self._connections.clear()
            self._handlers.clear()
        self._accept_thread = None
        self._started = False

    def __enter__(self) -> LocalFaultProxy:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def _accept_loop(self) -> None:
        listen_sock = self._listen_sock
        if listen_sock is None:
            return
        while not self._stop_event.is_set():
            try:
                client, _ = listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self._stop_event.is_set():
                _close_sock(client)
                break
            try:
                client.settimeout(None)
            except OSError:
                _close_sock(client)
                continue
            with self._lock:
                self._connections.add(client)
            handler = threading.Thread(target=self._handle_connection, args=(client,), daemon=True)
            with self._lock:
                self._handlers.append(handler)
            handler.start()

    def _handle_connection(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            if self._fault_type == PROXY_RESET:
                timeout_seconds = self._intensity / 1000.0
                self._stop_event.wait(timeout_seconds)
                _reset_sock(client)
                return
            try:
                upstream = socket.create_connection((self._upstream_host, self._upstream_port))
            except OSError:
                return
            with self._lock:
                self._connections.add(upstream)

            client_to_server = threading.Thread(
                target=self._pump,
                args=(client, upstream, False),
                daemon=True,
            )
            server_to_client = threading.Thread(
                target=self._pump,
                args=(upstream, client, True),
                daemon=True,
            )
            pumps = [client_to_server, server_to_client]
            for pump in pumps:
                pump.start()
            for pump in pumps:
                pump.join(timeout=5.0)
        finally:
            _close_sock(client)
            _close_sock(upstream)
            with self._lock:
                self._connections.discard(client)
                if upstream is not None:
                    self._connections.discard(upstream)

    def _pump(self, src: socket.socket, dst: socket.socket, inject_fault: bool) -> None:
        next_send_at = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                try:
                    data = src.recv(_RECV_CHUNK)
                except OSError:
                    break
                if not data:
                    break

                if inject_fault and self._fault_type == PROXY_LATENCY:
                    if self._stop_event.wait(self._intensity / 1000.0):
                        break

                if inject_fault and self._fault_type == PROXY_BANDWIDTH:
                    byte_rate = self._intensity * 1024.0
                    piece_size = max(1, min(_RECV_CHUNK, int(byte_rate * 0.01)))
                    offset = 0
                    while offset < len(data):
                        piece_len = min(piece_size, len(data) - offset)
                        now = time.perf_counter()
                        send_at = max(now, next_send_at)
                        if send_at > now and self._stop_event.wait(send_at - now):
                            return
                        try:
                            dst.sendall(data[offset : offset + piece_len])
                        except OSError:
                            return
                        next_send_at = send_at + piece_len / byte_rate
                        offset += piece_len
                    continue

                try:
                    dst.sendall(data)
                except OSError:
                    break
        finally:
            _close_sock(src)
            _close_sock(dst)
            with self._lock:
                self._connections.discard(src)
                self._connections.discard(dst)
