from __future__ import annotations

import copy
import re
from typing import Any

_SECRET_KEY_PATTERN = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|authorization|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{16,}")

UNTRUSTED_OPEN = "<<<UNTRUSTED_EXTERNAL_CONTENT>>> "
UNTRUSTED_CLOSE = " <<<END_UNTRUSTED_EXTERNAL_CONTENT>>>"
MAX_EXTERNAL_CONTENT_CHARS = 12000


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_VALUE_PATTERN.sub("sk-***REDACTED***", value)
    return value


def redact_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    redacted: dict[str, Any] = {}

    def _walk(source: Any, target: Any) -> None:
        if isinstance(source, dict):
            for key, val in source.items():
                if isinstance(val, (dict, list)):
                    child: Any = {} if isinstance(val, dict) else []
                    target[key] = child
                    _walk(val, child)
                elif isinstance(key, str) and _SECRET_KEY_PATTERN.search(key):
                    target[key] = "***REDACTED***"
                else:
                    target[key] = redact_value(val)
        elif isinstance(source, list):
            for i, item in enumerate(source):
                if isinstance(item, (dict, list)):
                    child = {} if isinstance(item, dict) else []
                    target.append(child)
                    _walk(item, child)
                else:
                    target.append(redact_value(item))

    _walk(arguments, redacted)
    return redacted


def sanitize_external_content(content: str) -> str:
    truncated = content[:MAX_EXTERNAL_CONTENT_CHARS]
    if len(content) > MAX_EXTERNAL_CONTENT_CHARS:
        truncated += "\n[...TRUNCATED...]"
    return f"{UNTRUSTED_OPEN}{truncated}{UNTRUSTED_CLOSE}"


def contains_obvious_secret(text: str) -> bool:
    return bool(_SECRET_VALUE_PATTERN.search(text)) or bool(
        re.search(r"(?i)\b(api_key|password|secret)\s*[:=]\s*\S+", text)
    )


def deep_copy(value: Any) -> Any:
    return copy.deepcopy(value)
