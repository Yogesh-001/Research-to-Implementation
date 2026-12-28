"""Bounded, provider-neutral transport policy for chat completion requests.

One layer owns retries. A rate limit or timeout stops the request rather than
blindly spending another attempt; only a small set of transient errors retry.
"""
from dataclasses import dataclass
import math
import os
import sys
import time


@dataclass(frozen=True)
class APIPolicy:
    timeout_seconds: float
    retries: int
    retry_delay_seconds: float


def _number(name, default, low, high, convert=float):
    try:
        value = convert(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number between {low} and {high}") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def api_policy():
    return APIPolicy(
        _number("LLM_REQUEST_TIMEOUT_SECONDS", 180, 10, 600),
        _number("LLM_TRANSIENT_RETRIES", 1, 0, 2, int),
        _number("LLM_RETRY_DELAY_SECONDS", 5, 0, 30),
    )


def _name(exc):
    return type(exc).__name__


def _status(exc):
    value = getattr(exc, "status_code", None)
    return value if type(value) is int else None


def _is_timeout(exc):
    return isinstance(exc, TimeoutError) or any(
        cls.__name__ in ("APITimeoutError", "ReadTimeout", "ConnectTimeout", "TimeoutException")
        for cls in type(exc).__mro__
    )


def _transient(exc):
    if _is_timeout(exc):
        return False  # A timed-out provider may still have processed the request.
    status = _status(exc)
    if status is not None:
        return status in (500, 502, 503, 504)
    return isinstance(exc, ConnectionError) or any(
        cls.__name__ == "APIConnectionError" for cls in type(exc).__mro__
    )


def _retry_wait(exc, default):
    # Honor short numeric Retry-After values in seconds. If a provider requests
    # a longer or unparseable delay, stop instead of retrying prematurely.
    headers = getattr(getattr(exc, "response", None), "headers", None)
    raw = headers.get("Retry-After") if headers is not None else None
    if raw is None:
        return default
    try:
        requested = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(requested) or not 0 <= requested <= 30:
        return None
    return max(default, requested)


def _log(stage, message):
    # Never log request bodies, headers, keys or raw exception messages.
    print(f"[API] {stage}: {message}", file=sys.stderr, flush=True)


def request_chat_completion(client, stage, **kwargs):
    """Execute a logical request with bounded retry and visible elapsed time."""
    policy = api_policy()
    for attempt in range(1, policy.retries + 2):
        start = time.monotonic()
        _log(stage, f"request {attempt}/{policy.retries + 1}; I/O timeout {policy.timeout_seconds:g}s")
        try:
            response = client.chat.completions.create(timeout=policy.timeout_seconds, **kwargs)
        except Exception as exc:
            status = _status(exc)
            detail = f"HTTP {status}" if status is not None else _name(exc)
            elapsed = time.monotonic() - start
            wait = _retry_wait(exc, policy.retry_delay_seconds * 2 ** (attempt - 1)) if (
                attempt <= policy.retries and _transient(exc)
            ) else None
            if wait is not None and wait <= 30:
                _log(stage, f"{detail} after {elapsed:.1f}s; retrying in {wait:g}s")
                time.sleep(wait)
                continue
            _log(stage, f"{detail} after {elapsed:.1f}s; stopping this request")
            raise
        else:
            _log(stage, f"response received in {time.monotonic() - start:.1f}s")
            return response
