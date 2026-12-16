"""Score-first default: the safety checks report issues but never hide a translation."""

from __future__ import annotations

from src.desktop.pipeline_client import evaluate_clinical_safety, safety_gate_blocks


def test_default_gate_is_advisory(monkeypatch):
    monkeypatch.delenv("MEDIVOICE_SAFETY_GATE", raising=False)
    assert safety_gate_blocks() is False


def test_advisory_gate_serves_but_reports_issues(monkeypatch):
    monkeypatch.delenv("MEDIVOICE_SAFETY_GATE", raising=False)
    ok, codes = evaluate_clinical_safety("Uống 500mg paracetamol", "Take 50mg paracetamol", "vi", "en")
    assert ok is True
    assert codes  # the number mismatch is still reported for the UI / log


def _identity_outcome():
    from src.desktop.state import DesktopTranslationOutcome

    return DesktopTranslationOutcome(
        request_id=1, origin="MODEL_RESULT", source_text="bentley chile.", source_lang="en",
        target_lang="vi", translated_text="Bentley Chile.", raw_model_text="Bentley Chile.",
        safety_passed=True, safety_issue_codes=("identity_fallback_blocked",),
        requires_confirmation=True, confirmed_by_user=False, from_cache=False,
        mt_ms=1.0, norm_ms=0.1, engine_label="VinAI",
    )


def test_advisory_mode_serves_identity_copy_of_a_name(monkeypatch):
    monkeypatch.delenv("MEDIVOICE_SAFETY_GATE", raising=False)
    assert _identity_outcome().translated_text == "Bentley Chile."


def test_block_mode_rejects_identity_copy(monkeypatch):
    import pytest

    monkeypatch.setenv("MEDIVOICE_SAFETY_GATE", "block")
    with pytest.raises(ValueError):
        _identity_outcome()


def test_block_mode_still_blocks(monkeypatch):
    monkeypatch.setenv("MEDIVOICE_SAFETY_GATE", "block")
    ok, codes = evaluate_clinical_safety("Uống 500mg paracetamol", "Take 50mg paracetamol", "vi", "en")
    assert ok is False and codes
