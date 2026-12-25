"""Flatten ResourceAdvice items into long-format rows (one per vm_type).

Protobuf-to-JSON key casing from the CLI is not guaranteed, so every field is
read with both snake_case and camelCase variants.
"""
import logging
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

# (canonical vm_type name, [candidate JSON keys under status])
_VM_TYPES = [
    ("on_demand", ["on_demand", "onDemand"]),
    ("preemptible", ["preemptible"]),
    ("reserved", ["reserved"]),
]


def _get(d: Any, *keys: str, default: Any = None) -> Any:
    if not isinstance(d, dict):
        return default
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return default


def _as_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _norm_enum(v: Any, prefix: str) -> str | None:
    if v is None:
        return None
    return str(v).replace(prefix, "")


def _parse_ts(v: Any) -> datetime | None:
    if not v:
        return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v, tz=timezone.utc)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def flatten(items: list[dict], snapshot_ts: datetime) -> list[dict]:
    """Turn ResourceAdvice items into flat rows keyed by (config, vm_type)."""
    date_str = snapshot_ts.strftime("%Y-%m-%d")
    rows: list[dict] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        spec = _get(item, "spec", default={})
        status = _get(item, "status", default={})

        ci = _get(spec, "compute_instance", "computeInstance", default={})
        preset = _get(ci, "preset", default={})
        res = _get(preset, "resources", default={})

        base = {
            "snapshot_ts": snapshot_ts,
            "date": date_str,
            "region": _get(spec, "region"),
            "fabric": _get(spec, "fabric"),
            "platform": _get(ci, "platform"),
            "preset_name": _get(preset, "name"),
            "vcpu_count": _as_int(_get(res, "vcpu_count", "vcpuCount")),
            "memory_gib": _as_int(_get(res, "memory_gibibytes", "memoryGibibytes")),
            "gpu_count": _as_int(_get(res, "gpu_count", "gpuCount")),
            "gpu_memory_gb": _as_int(
                _get(ci, "gpu_memory_gigabytes", "gpuMemoryGigabytes")
            ),
        }

        for vm_type, keys in _VM_TYPES:
            avail = _get(status, *keys, default={})
            if not isinstance(avail, dict):
                avail = {}
            # protobuf-JSON omits zero-valued fields, so a *reported* vm_type
            # (non-empty block) with no `available`/`limit` means 0, not unknown.
            # A completely absent block stays null.
            zero_or_none = 0 if avail else None
            available = _as_int(_get(avail, "available"))
            limit = _as_int(_get(avail, "limit"))
            rows.append(
                {
                    **base,
                    "vm_type": vm_type,
                    "available": available if available is not None else zero_or_none,
                    "limit": limit if limit is not None else zero_or_none,
                    "availability_level": _norm_enum(
                        _get(avail, "availability_level", "availabilityLevel"),
                        "AVAILABILITY_LEVEL_",
                    ),
                    "data_state": _norm_enum(
                        _get(avail, "data_state", "dataState"), "DATA_STATE_"
                    ),
                    "effective_at": _parse_ts(
                        _get(avail, "effective_at", "effectiveAt")
                    ),
                }
            )

    return rows
