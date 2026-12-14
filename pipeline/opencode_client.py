"""Thread-safe OpenCode CLI client with automatic rate-limit failover.

Primary model:  opencode/muse-ember-1.1-free (Muse Ember 1.1 Free)
Fallback model: opencode-go/deepseek-v4.1-flash (Go-subscribed DeepSeek V4.1 Flash)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PRIMARY_MODEL = "opencode/muse-ember-1.1-free"
DEFAULT_FALLBACK_MODEL = "opencode-go/deepseek-v4.1-flash"

RATE_LIMIT_SIGNALS = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "429",
    "quota",
    "usage limit",
    "limit exceeded",
    "insufficient",
    "exhausted",
    "capacity",
    "throttl",
    "free tier",
    "daily limit",
    "credit",
    "billing",
    "payment required",
    "402",
    "overloaded",
)


class QuotaExhaustedError(RuntimeError):
    """Raised when both primary and fallback OpenCode models have exhausted their limits."""


def find_opencode_bin() -> str:
    candidates = [
        os.environ.get("OPENCODE_BIN", ""),
        os.path.expanduser("~/.opencode/bin/opencode"),
        shutil.which("opencode") or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "Could not locate `opencode` binary. Set OPENCODE_BIN or ensure ~/.opencode/bin/opencode exists."
    )


def extract_json_payload(text: str) -> Any:
    """Robustly extract a JSON object or array from model text output."""
    cleaned = text.strip()
    # Strip markdown fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Try direct parse first
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find outermost JSON array or object
    first_bracket = cleaned.find("[")
    first_brace = cleaned.find("{")
    starts = [i for i in (first_bracket, first_brace) if i != -1]
    if not starts:
        raise ValueError(f"No JSON object/array found in output: {cleaned[:240]!r}")

    start = min(starts)
    open_ch = cleaned[start]
    close_ch = "]" if open_ch == "[" else "}"
    end = cleaned.rfind(close_ch)
    if end == -1 or end <= start:
        raise ValueError(f"Unterminated JSON payload: {cleaned[:240]!r}")

    candidate = cleaned[start : end + 1]
    # Remove trailing commas before ] or }
    candidate = re.sub(r",\s*([\]}])", r"\1", candidate)
    return json.loads(candidate)


@dataclass
class OpenCodeStats:
    calls_by_model: dict[str, int] = field(default_factory=dict)
    failures_by_model: dict[str, int] = field(default_factory=dict)
    fallback_triggered: bool = False
    fallback_reason: str = ""


class OpenCodeClient:
    """Invokes local OpenCode CLI (`--archived --format json`) with automatic failover."""

    def __init__(
        self,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        timeout_seconds: int = 180,
        max_primary_consecutive_errors: int = 2,
    ) -> None:
        self.bin_path = find_opencode_bin()
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds
        self.max_primary_consecutive_errors = max_primary_consecutive_errors

        self._lock = threading.Lock()
        self._active_model = primary_model
        self._primary_consecutive_errors = 0
        self._fallback_consecutive_limit_errors = 0
        self._all_exhausted = False
        self.stats = OpenCodeStats()

    @property
    def all_exhausted(self) -> bool:
        with self._lock:
            return self._all_exhausted

    @property
    def active_model(self) -> str:
        with self._lock:
            return self._active_model

    def _switch_to_fallback(self, reason: str) -> None:
        with self._lock:
            if self._active_model != self.fallback_model:
                self._active_model = self.fallback_model
                self.stats.fallback_triggered = True
                self.stats.fallback_reason = reason[:200]
                print(
                    f"[OpenCode] Switching model {self.primary_model} -> {self.fallback_model} "
                    f"(reason: {self.stats.fallback_reason})",
                    flush=True,
                )

    def _invoke_once(self, model: str, prompt: str) -> tuple[str, str]:
        """Run one OpenCode CLI invocation. Returns (text_output, error_info)."""
        cmd = [
            self.bin_path,
            "run",
            "-m",
            model,
            "--archived",
            "--format",
            "json",
            prompt,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return "", f"timeout after {self.timeout_seconds}s"

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        text_parts: list[str] = []
        error_msgs: list[str] = []

        for line in stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            evt_type = evt.get("type", "")
            if evt_type == "text":
                part = evt.get("part", {})
                if isinstance(part, dict) and part.get("text"):
                    text_parts.append(str(part["text"]))
            elif evt_type in ("error", "step_error"):
                error_msgs.append(json.dumps(evt, ensure_ascii=False))

        combined_text = "".join(text_parts).strip()
        if proc.returncode != 0 or error_msgs or not combined_text:
            err_detail = " | ".join(
                p for p in ["; ".join(error_msgs), stderr.strip(), stdout.strip()[:300]] if p
            )
            return "", f"rc={proc.returncode} {err_detail}"

        return combined_text, ""

    @staticmethod
    def _is_rate_limit(err: str) -> bool:
        low = err.lower()
        return any(sig in low for sig in RATE_LIMIT_SIGNALS)

    def generate_json(self, prompt: str, retries: int = 2) -> tuple[Any, str]:
        """Call OpenCode expecting a JSON response. Returns (parsed_json, model_used)."""
        if self.all_exhausted:
            raise QuotaExhaustedError("Both primary and fallback OpenCode models are exhausted.")

        last_error = ""
        for attempt in range(retries + 1):
            if self.all_exhausted:
                raise QuotaExhaustedError("Both primary and fallback OpenCode models are exhausted.")

            model = self.active_model
            with self._lock:
                self.stats.calls_by_model[model] = self.stats.calls_by_model.get(model, 0) + 1

            text, err = self._invoke_once(model, prompt)
            if err:
                last_error = err
                with self._lock:
                    self.stats.failures_by_model[model] = (
                        self.stats.failures_by_model.get(model, 0) + 1
                    )
                if model == self.primary_model:
                    if self._is_rate_limit(err):
                        self._switch_to_fallback(err)
                        continue
                    with self._lock:
                        self._primary_consecutive_errors += 1
                        should_switch = (
                            self._primary_consecutive_errors >= self.max_primary_consecutive_errors
                        )
                    if should_switch:
                        self._switch_to_fallback(f"consecutive errors: {err}")
                        continue
                else:
                    # Currently on fallback model — detect when fallback quota is also exhausted
                    if self._is_rate_limit(err):
                        with self._lock:
                            self._fallback_consecutive_limit_errors += 1
                            exhausted = self._fallback_consecutive_limit_errors >= 3
                            if exhausted:
                                self._all_exhausted = True
                        if exhausted:
                            raise QuotaExhaustedError(
                                f"Fallback model {self.fallback_model} also hit usage limit: {err[:220]}"
                            )
                time.sleep(1.5 * (attempt + 1))
                continue

            if model == self.primary_model:
                with self._lock:
                    self._primary_consecutive_errors = 0
            else:
                with self._lock:
                    self._fallback_consecutive_limit_errors = 0

            try:
                parsed = extract_json_payload(text)
                return parsed, model
            except Exception as parse_exc:
                last_error = f"JSON parse error: {parse_exc} | snippet: {text[:220]!r}"
                # Ask again with stricter reminder on next retry
                prompt = (
                    prompt
                    + "\n\nCRITICAL: Output ONLY valid raw JSON with properly escaped quotes. "
                    "No markdown fences, no commentary."
                )
                time.sleep(0.5)

        raise RuntimeError(f"OpenCode generate_json failed after retries: {last_error}")
