"""Logging filter and helper to redact sensitive credentials and tokens."""

from __future__ import annotations

import logging
import re

_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"), "[REDACTED_JWT]"),
    (re.compile(r"sk-(?:or-)?[A-Za-z0-9_-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"sb_(?:publishable|secret)_[A-Za-z0-9_-]+"), "[REDACTED_KEY]"),
    (re.compile(r"(ai_chat_session|ai_chat_csrf)=[^;\s]+"), r"\1=[REDACTED]"),
    (re.compile(r'("password"\s*:\s*)"[^"]*"', re.IGNORECASE), r'\1"[REDACTED]"'),
]


def redact_sensitive_text(text: str) -> str:
    """Replace tokens, API keys, cookies, and passwords in text."""
    result = text
    for pattern, replacement in _PATTERNS:
        result = pattern.sub(replacement, result)
    return result


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts secrets from formatted log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(a) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def install_log_redaction(target_logger: logging.Logger) -> None:
    """Attach SensitiveDataFilter once to a logger."""
    if not any(isinstance(f, SensitiveDataFilter) for f in target_logger.filters):
        target_logger.addFilter(SensitiveDataFilter())

