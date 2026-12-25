"""Fetch raw capacity data by shelling out to the nebius CLI.

Uses the official ResourceAdviceService (service `capacity-advisor.billing-cpl`)
exposed as:

    nebius capacity resource-advice list --parent-id <tenant> --format json

The CLI handles IAM token refresh from the configured profile / service-account
key, so this module contains no auth logic of its own.
"""
import json
import logging
import subprocess
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from . import config

log = logging.getLogger(__name__)


class NebiusCLIError(RuntimeError):
    """Raised when the nebius CLI call fails or returns unparseable output."""


def _build_cmd() -> list[str]:
    cmd = [
        config.NEBIUS_CLI,
        "capacity",
        "resource-advice",
        "list",
        "--parent-id",
        config.TENANT_ID,
        "--format",
        "json",
    ]
    if config.NEBIUS_PROFILE:
        cmd += ["--profile", config.NEBIUS_PROFILE]
    return cmd


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(NebiusCLIError),
)
def fetch_resource_advice() -> list[dict[str, Any]]:
    """Return the list of ResourceAdvice items (dicts) for the tenant.

    Retries transient CLI failures with exponential backoff.
    """
    cmd = _build_cmd()
    log.debug("running: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except FileNotFoundError as e:
        raise NebiusCLIError(
            f"nebius CLI not found ('{config.NEBIUS_CLI}'). "
            "Install it (https://docs.nebius.com/cli/install) and ensure it is on PATH."
        ) from e
    except subprocess.TimeoutExpired as e:
        raise NebiusCLIError("nebius CLI timed out after 120s") from e

    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip()
        raise NebiusCLIError(f"nebius CLI failed (exit {proc.returncode}): {msg}")

    out = proc.stdout.strip()
    if not out:
        log.warning("nebius CLI returned empty output")
        return []

    try:
        data = json.loads(out)
    except json.JSONDecodeError as e:
        raise NebiusCLIError(
            f"could not parse CLI JSON output: {e}; first 500 chars: {out[:500]!r}"
        ) from e

    # The list response may be a bare array or wrapped as {"items": [...]}.
    if isinstance(data, dict):
        items = data.get("items") or data.get("resourceAdvice") or []
    elif isinstance(data, list):
        items = data
    else:
        raise NebiusCLIError(f"unexpected CLI JSON shape: {type(data).__name__}")

    log.debug("fetched %d resource-advice items", len(items))
    return items
