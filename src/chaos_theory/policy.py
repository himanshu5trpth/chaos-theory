"""Safety bubble policy: read-only defaults, local-only allowlist, digest-bound ActionIntent, and leases."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .models import ActionIntent, ComponentSpec, FaultHypothesis, LeaseToken

ALLOWED_ENVIRONMENTS = frozenset({"local", "test", "sandbox"})
BLOCKED_TAGS = frozenset({"prod", "production", "live", "customer-facing", "main-db"})
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "local", "mem"})
ALLOWED_FAULT_TYPES = frozenset(
    {
        "rpc_latency",
        "rpc_503",
        "worker_kill",
        "corrupt_payload",
        "quota_exhaustion",
    }
)
PROXY_FAULT_TYPES = frozenset(
    {
        "proxy_latency",
        "proxy_reset",
        "proxy_bandwidth",
    }
)

MAX_LATENCY_MS = 5000.0
MAX_DURATION_MS = 10000
MAX_INTENSITY = 100.0
MAX_BANDWIDTH_KB_PER_SEC = 1024.0


class SafetyPolicyError(ValueError):
    """Raised when an operation violates Chaos Theory's safety envelope."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_within_workspace(path: str | Path, workspace_root: str | Path) -> Path:
    """Enforce strict path containment inside the configured workspace root."""
    root = Path(workspace_root).resolve()
    target = Path(path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise SafetyPolicyError(
            f"Path containment violation: '{target}' escapes workspace '{root}'."
        ) from exc
    return target


def is_safe_local_target(component: ComponentSpec) -> tuple[bool, str]:
    """Verify component is strictly local/test and carries no production markers."""
    env = component.environment.strip().lower()
    if env not in ALLOWED_ENVIRONMENTS:
        return False, f"Blocked environment '{component.environment}'; only local/test/sandbox allowed."

    lowered_tags = {t.strip().lower() for t in component.tags}
    blocked_hit = lowered_tags & BLOCKED_TAGS
    if blocked_hit:
        return False, f"Blocked production-tagged component ({', '.join(sorted(blocked_hit))})."

    parsed = urlparse(component.endpoint)
    host = (parsed.hostname or component.endpoint.split("://")[0]).strip().lower()
    if parsed.scheme in {"local", "mem"}:
        return True, "Allowlisted in-memory/local scheme."
    if host not in LOCAL_HOSTS:
        return False, f"Blocked non-local endpoint host '{host}'."
    return True, "Allowlisted local endpoint."


def validate_hypothesis_bounds(hypothesis: FaultHypothesis) -> None:
    """Ensure fault hypothesis is typed and strictly bounded (never arbitrary shell)."""
    supported_fault_types = ALLOWED_FAULT_TYPES | PROXY_FAULT_TYPES
    if hypothesis.fault_type not in supported_fault_types:
        raise SafetyPolicyError(
            f"Unsupported fault_type '{hypothesis.fault_type}'. "
            f"Allowed: {', '.join(sorted(supported_fault_types))}."
        )
    if (
        isinstance(hypothesis.duration_ms, bool)
        or not isinstance(hypothesis.duration_ms, int)
        or hypothesis.duration_ms <= 0
        or hypothesis.duration_ms > MAX_DURATION_MS
    ):
        raise SafetyPolicyError(
            f"Fault duration_ms={hypothesis.duration_ms} out of bounds (1..{MAX_DURATION_MS})."
        )
    intensity = hypothesis.intensity
    if isinstance(intensity, bool):
        raise SafetyPolicyError(
            f"Fault intensity={intensity} out of bounds; numeric value required."
        )
    try:
        finite_intensity = math.isfinite(intensity)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SafetyPolicyError(
            f"Fault intensity={intensity} out of bounds; numeric value required."
        ) from exc
    if hypothesis.fault_type == "rpc_latency":
        if not finite_intensity or intensity <= 0 or intensity > MAX_LATENCY_MS:
            raise SafetyPolicyError(
                f"rpc_latency intensity={intensity}ms out of bounds (1..{MAX_LATENCY_MS}ms)."
            )
    elif hypothesis.fault_type == "proxy_latency":
        if not finite_intensity or intensity <= 0 or intensity > MAX_LATENCY_MS:
            raise SafetyPolicyError(
                f"proxy_latency intensity={intensity}ms out of bounds (1..{MAX_LATENCY_MS}ms)."
            )
    elif hypothesis.fault_type == "proxy_reset":
        if not finite_intensity or intensity <= 0 or intensity > MAX_LATENCY_MS:
            raise SafetyPolicyError(
                f"proxy_reset intensity={intensity}ms out of bounds (1..{MAX_LATENCY_MS}ms)."
            )
    elif hypothesis.fault_type == "proxy_bandwidth":
        if not finite_intensity or intensity <= 0 or intensity > MAX_BANDWIDTH_KB_PER_SEC:
            raise SafetyPolicyError(
                f"proxy_bandwidth intensity={intensity}KB/s out of bounds (1..{MAX_BANDWIDTH_KB_PER_SEC}KB/s)."
            )
    elif not finite_intensity or intensity <= 0 or intensity > MAX_INTENSITY:
        raise SafetyPolicyError(
            f"Fault intensity={intensity} out of bounds (1..{MAX_INTENSITY})."
        )


def compute_params_digest(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of action parameters."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_action_intent(
    *,
    action: str,
    target_id: str,
    fault_type: str,
    params: dict[str, Any],
    read_only: bool = True,
    approved: bool = False,
    lease_id: str = "",
) -> ActionIntent:
    """Create a digest-bound ActionIntent. Defaults to read_only=True."""
    digest = compute_params_digest(
        {"action": action, "target_id": target_id, "fault_type": fault_type, "params": params}
    )
    return ActionIntent(
        intent_id=f"intent-{uuid.uuid4().hex[:12]}",
        action=action,
        target_id=target_id,
        fault_type=fault_type,
        params_digest=digest,
        read_only=read_only,
        approved=approved,
        lease_id=lease_id,
        created_at=_iso_utc(),
    )


def verify_action_intent(
    intent: ActionIntent,
    *,
    params: dict[str, Any],
    require_write: bool = False,
) -> None:
    """Verify digest integrity and read-only/approval policy before execution."""
    expected = compute_params_digest(
        {
            "action": intent.action,
            "target_id": intent.target_id,
            "fault_type": intent.fault_type,
            "params": params,
        }
    )
    if intent.params_digest != expected:
        raise SafetyPolicyError(
            f"ActionIntent digest mismatch for {intent.intent_id}; parameters were altered."
        )
    if require_write and intent.read_only:
        raise SafetyPolicyError(
            f"ActionIntent {intent.intent_id} is read-only; fault injection requires explicit execution mode."
        )
    if require_write and not intent.approved:
        raise SafetyPolicyError(
            f"ActionIntent {intent.intent_id} is not approved for fault injection."
        )


class EnvironmentLeaseManager:
    """Exclusive environment lease backed by an atomic lockfile in the workspace."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_dir / "chaos_env.lease.json"

    def acquire(self, *, ttl_seconds: int = 30, watchdog_timeout_ms: int = 2500) -> LeaseToken:
        now = _utc_now()
        if self.lock_path.exists():
            active_lease_id: str | None = None
            try:
                existing = json.loads(self.lock_path.read_text(encoding="utf-8"))
                expires = datetime.strptime(existing["expires_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc
                )
                if existing.get("active") and expires > now:
                    active_lease_id = str(existing["lease_id"])
            except (json.JSONDecodeError, KeyError, ValueError):
                pass
            if active_lease_id is not None:
                raise SafetyPolicyError(
                    f"Exclusive environment lease already held ({active_lease_id}). "
                    "Run `chaos stop` or wait for expiry."
                )
            self.lock_path.unlink(missing_ok=True)

        lease = LeaseToken(
            lease_id=f"lease-{uuid.uuid4().hex[:10]}",
            workspace_root=str(self.state_dir),
            acquired_at=_iso_utc(now),
            expires_at=_iso_utc(now + timedelta(seconds=ttl_seconds)),
            watchdog_timeout_ms=watchdog_timeout_ms,
            active=True,
        )
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(lease.to_dict(), handle, indent=2)
        except Exception:
            self.lock_path.unlink(missing_ok=True)
            raise
        return lease

    def release(self, lease_id: str | None = None) -> bool:
        if not self.lock_path.exists():
            return False
        if lease_id is not None:
            try:
                existing = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if existing.get("lease_id") != lease_id:
                    return False
            except (json.JSONDecodeError, OSError):
                pass
        self.lock_path.unlink(missing_ok=True)
        return True

    def current(self) -> dict[str, Any] | None:
        if not self.lock_path.exists():
            return None
        try:
            return json.loads(self.lock_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
