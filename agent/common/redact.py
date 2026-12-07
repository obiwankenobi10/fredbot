"""Redaction of sensitive tokens before untrusted content is stored or shown.

Mail can carry OTP codes, password-reset links, and verification tokens. Those must
not land in the plaintext journal or the LLM context. This masks the common shapes;
it is a reducer of exposure, not a guarantee — mail content stays untrusted data.
"""
from __future__ import annotations

import re

# 4-8 digit codes near a code/OTP/verification word (either order).
_OTP_CTX = re.compile(
    r"(?i)\b(code|otp|password|passcode|pin|verification|verify|2fa|one[-\s]?time)\b[^\d]{0,20}\b(\d{4,8})\b")
_OTP_CTX2 = re.compile(r"(?i)\b(\d{4,8})\b[^\d]{0,20}\b(code|otp|passcode|verification)\b")
# URLs carrying a token/reset/confirm/auth query or path segment.
_LINK_TOKEN = re.compile(
    r"(?i)https?://\S*(?:token|reset|confirm|verify|auth|magic|sso|otp|activate)\S*")
# Bare long opaque tokens (JWT-ish / hex / base64url >= 24 chars).
_LONG_TOKEN = re.compile(r"\b[A-Za-z0-9_\-]{24,}\.[A-Za-z0-9_\-.]{10,}\b")


def redact_sensitive(text: str) -> str:
    """Mask OTP codes and credential-bearing links in a string."""
    if not text:
        return text
    text = _OTP_CTX.sub(lambda m: f"{m.group(1)} [CODE-REDACTED]", text)
    text = _OTP_CTX2.sub(lambda m: f"[CODE-REDACTED] {m.group(2)}", text)
    text = _LINK_TOKEN.sub("[LINK-REDACTED]", text)
    text = _LONG_TOKEN.sub("[TOKEN-REDACTED]", text)
    return text
