"""The two helpers of the laptop's src/web/backend.py that other modules import (the long-form
session: ``from src.web.backend import friendly_codes, outcome_kind``). The rest of that file
is the laptop's web back end around its desktop controller; on the tablet that role is played
by mv_bridge.AndroidBackend and the Kotlin engine. Keep these two in step with the laptop."""

from __future__ import annotations

from typing import Any

from src.desktop.state import FRIENDLY_SAFETY_MESSAGES


def friendly_codes(codes: Any) -> list[str]:
    return [FRIENDLY_SAFETY_MESSAGES.get(c, f"Quy tắc an toàn: {c}") for c in (codes or ())]


def outcome_kind(outcome: Any) -> str:
    if outcome.origin == "ERROR":
        return "error"
    if not outcome.safety_passed or outcome.origin == "BLOCKED":
        return "blocked"
    if outcome.safety_issue_codes:
        return "advisory"
    return "ok"
