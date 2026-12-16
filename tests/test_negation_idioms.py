"""Reassurance idioms ("không sao", "no problem") are not negations; real negations still count."""

import pytest

from src.pipeline.safety_guard import negation_count


@pytest.mark.parametrize(
    "text,lang,expected",
    [
        ("Không sao đâu, anh cứ nghỉ ngơi.", "vi", 0),
        ("Tôi không sao.", "vi", 0),
        ("Chẳng sao cả.", "vi", 0),
        ("No problem.", "en", 0),
        ("No worries, take your time.", "en", 0),
        ("Anh không được uống rượu.", "vi", 1),
        ("Không sao chép đơn thuốc này.", "vi", 1),
        ("I have no problem breathing.", "en", 1),
        ("Do not drink alcohol.", "en", 1),
    ],
)
def test_negation_idioms(text, lang, expected):
    assert negation_count(text, lang) == expected
