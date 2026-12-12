"""Append-only JSONL traces of observable agent and tool actions."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

from .serialization import to_json_value


_SECRET_KEY = re.compile(
    r"(?:api[_-]?key|authorization|password|secret|credential|"
    r"access[_-]?token|refresh[_-]?token)",
    re.IGNORECASE,
)
_SECRET_TEXT = re.compile(
    r"(?i)\b(?:Bearer\s+[A-Za-z0-9._~+/-]+=*|sk-[A-Za-z0-9_-]{12,}|"
    r"(?:api[_-]?key|authorization|password|secret|access[_-]?token|token)"
    r"\s*[:=]\s*['\"]?[^\s,;'\"]+)"
)
_REDACTED = "[REDACTED]"


def redact_sensitive(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                _REDACTED
                if _SECRET_KEY.search(str(key)) or str(key).casefold() == "token"
                else redact_sensitive(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, str):
        return _SECRET_TEXT.sub(_REDACTED, value)
    return value


class TraceWriter:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = RLock()

    def write(
        self,
        *,
        case_id: str,
        model_identifier: str,
        event_type: str,
        tool_name: str | None = None,
        arguments: Any = None,
        result_summary: Any = None,
        source_ids: tuple[str, ...] = (),
        decision_summary: Any = None,
        validation: Any = None,
        error: Any = None,
        retries: int = 0,
        usage: Any = None,
        latency_ms: int | None = None,
        attempt: int | None = None,
    ) -> None:
        payload = {
            "case_id": case_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_identifier": model_identifier,
            "event_type": event_type,
            "tool_name": tool_name,
            "arguments": arguments,
            "result_summary": result_summary,
            "source_ids": source_ids,
            "decision_summary": decision_summary,
            "validation": validation,
            "error": error,
            "retries": retries,
            "usage": usage,
            "latency_ms": latency_ms,
            "attempt": attempt,
        }
        safe_payload = redact_sensitive(to_json_value(payload))
        line = json.dumps(safe_payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as trace:
                trace.write(line + "\n")
