"""Emergency-phrase matcher (src/clinical/emergency.py, configs/emergency_terms.json)."""

from __future__ import annotations

import json
import unicodedata

import pytest

from src.clinical.emergency import (
    DEFAULT_TERMS_PATH,
    find_mentions,
    load_terms,
    match_turn,
    parse_terms,
)


def _levels(text: str, lang: str) -> list[tuple[str, str, str]]:
    return [(m.concept.id, m.level, m.reason) for m in find_mentions(text, lang)]


def test_config_is_reviewable_and_covers_every_language() -> None:
    data = json.loads(DEFAULT_TERMS_PATH.read_text(encoding="utf-8"))
    assert data["rule"] and data["terms"]
    terms = load_terms()
    assert terms.size >= 200
    ids = {c.id for c in terms.concepts}
    assert {"emergency", "breathing", "chest_pain", "unconscious", "seizure", "heavy_bleeding",
            "stroke", "anaphylaxis", "call_doctor"} <= ids
    for concept in terms.concepts:
        assert concept.severity in ("critical", "high")
        for lang in ("vi", "en", "zh", "ko"):
            assert concept.forms.get(lang) or concept.standalone.get(lang), (concept.id, lang)


@pytest.mark.parametrize(
    "lang,text,concept",
    [
        ("vi", "Tôi bị khó thở quá.", "breathing"),
        ("vi", "Bác sĩ ơi, tôi không thở được!", "breathing"),
        ("vi", "Mẹ tôi bị đau ngực từ sáng.", "chest_pain"),
        ("vi", "Anh ấy bất tỉnh rồi.", "unconscious"),
        ("vi", "Cháu bé đang co giật.", "seizure"),
        ("vi", "Vết thương chảy máu nhiều lắm.", "heavy_bleeding"),
        ("vi", "Gọi bác sĩ giúp tôi với.", "call_doctor"),
        ("vi", "Ông tôi bị đột quỵ.", "stroke"),
        ("vi", "Có thể là sốc phản vệ.", "anaphylaxis"),
        ("vi", "Cấp cứu!", "emergency"),
        ("en", "Help!", "emergency"),
        ("en", "Please call a doctor.", "call_doctor"),
        ("en", "I can't breathe.", "breathing"),
        ("en", "I have chest pain.", "chest_pain"),
        ("en", "He is unconscious.", "unconscious"),
        ("en", "She is having a seizure.", "seizure"),
        ("en", "The cut is bleeding heavily.", "heavy_bleeding"),
        ("en", "I think he had a stroke.", "stroke"),
        ("en", "This looks like anaphylaxis.", "anaphylaxis"),
        ("zh", "我胸痛。", "chest_pain"),
        ("zh", "我呼吸困难。", "breathing"),
        ("zh", "救命！", "emergency"),
        ("zh", "快叫医生！", "call_doctor"),
        ("zh", "他昏迷了。", "unconscious"),
        ("ko", "가슴이 아파요.", "chest_pain"),
        ("ko", "숨을 못 쉬겠어요.", "breathing"),
        ("ko", "살려주세요!", "emergency"),
        ("ko", "의사를 불러 주세요.", "call_doctor"),
        ("ko", "아이가 경련을 해요.", "seizure"),
    ],
)
def test_affirmative_mentions_raise_the_alert(lang: str, text: str, concept: str) -> None:
    found = _levels(text, lang)
    assert (concept, "alert", "") in found, found


def test_vietnamese_diacritics_case_and_decomposed_input() -> None:
    assert _levels("TÔI KHÓ THỞ", "vi") == [("breathing", "alert", "")]
    nfd = unicodedata.normalize("NFD", "Tôi bị khó thở")
    assert _levels(nfd, "vi") == [("breathing", "alert", "")]
    # Typed without any diacritics: the stripped forms match ...
    assert _levels("toi bi kho tho", "vi") == [("breathing", "alert", "")]
    # ... but a sentence with diacritics does not match a look-alike without them.
    assert _levels("Tôi đang ở khó thơ", "vi") == []


@pytest.mark.parametrize(
    "lang,text,reason",
    [
        ("vi", "Không khó thở.", "negated"),
        ("vi", "Tôi không bị đau ngực.", "negated"),
        ("vi", "Hôm nay đã hết đau ngực.", "negated"),
        ("en", "No chest pain or shortness of breath.", "negated"),
        ("en", "He denies chest pain.", "negated"),
        ("en", "I don't have chest pain.", "negated"),
        ("zh", "没有胸痛。", "negated"),
        ("ko", "가슴 통증은 없어요.", "negated"),
        ("vi", "Chị có khó thở không?", "question"),
        ("vi", "Chị có bị đau ngực, khó thở không?", "question"),
        ("en", "Do you have chest pain?", "question"),
        ("zh", "你胸痛吗？", "question"),
        ("ko", "가슴 통증이 있나요?", "question"),
        ("vi", "Nếu đau ngực hoặc khó thở thì quay lại ngay.", "conditional"),
        ("en", "Come back immediately if you have chest pain.", "conditional"),
        ("zh", "如果呼吸困难，马上回来。", "conditional"),
        ("ko", "가슴이 아프면 바로 오세요.", "conditional"),
    ],
)
def test_negated_asked_or_conditional_mentions_are_only_notices(lang: str, text: str, reason: str) -> None:
    found = _levels(text, lang)
    assert found and all(level == "notice" for _, level, _ in found), found
    assert reason in {r for _, _, r in found}


def test_negation_that_belongs_to_the_phrase_still_alerts() -> None:
    assert _levels("Tôi không thở được", "vi") == [("breathing", "alert", "")]
    assert _levels("I cannot breathe", "en") == [("breathing", "alert", "")]
    assert _levels("我不能呼吸", "zh") == [("breathing", "alert", "")]


def test_statement_followed_by_a_question_still_alerts() -> None:
    assert _levels("Tôi khó thở, có sao không?", "vi") == [("breathing", "alert", "")]
    assert _levels("I have chest pain, is it serious?", "en") == [("chest_pain", "alert", "")]
    assert _levels("Không, tôi đau ngực lắm.", "vi") == [("chest_pain", "alert", "")]
    assert _levels("Uống thuốc rồi mà vẫn khó thở.", "vi") == [("breathing", "alert", "")]


def test_ordinary_sentences_do_not_alert() -> None:
    for lang, text in [
        ("en", "Can you help me find the pharmacy?"),
        ("en", "My emergency contact is my wife."),
        ("en", "Thank you for your help."),
        ("vi", "Chào chị, hôm nay chị thấy trong người thế nào?"),
        ("vi", "Uống một viên paracetamol sau khi ăn."),
        ("zh", "请问药房在哪里？"),
        ("ko", "약국이 어디예요?"),
    ]:
        assert [m for m in find_mentions(text, lang) if m.level == "alert"] == [], text


def test_match_turn_uses_both_languages_and_the_higher_level_wins() -> None:
    res = match_turn("Tôi bị đau ngực và khó thở.", "I have chest pain and shortness of breath.", "vi", "en")
    assert res["level"] == "alert" and res["severity"] == "critical"
    assert res["phrase_source"] == "đau ngực" and res["phrase_target"] == "chest pain"
    assert res["found_in"] == ["source", "translation"]
    # The translation dropped "không": the matcher alerts (a false alarm beats a missed one).
    res = match_turn("Không khó thở.", "Shortness of breath.", "vi", "en")
    assert res["level"] == "alert"
    # Blocked turn: only the spoken sentence is checked; the counterpart comes from the list.
    res = match_turn("Cứu với! Bố tôi ngất xỉu.", "", "vi", "en")
    assert res["level"] == "alert" and res["phrase_target_from_list"] is True
    assert res["phrase_target"]
    assert match_turn("Chị có khó thở không?", "Are you short of breath?", "vi", "en")["level"] == "notice"
    assert match_turn("Hello.", "Xin chào.", "en", "vi") is None


def test_parse_terms_rejects_bad_files() -> None:
    with pytest.raises(ValueError):
        parse_terms({"terms": [{"id": "x", "severity": "mild", "vi": ["a"]}]})
    with pytest.raises(ValueError):
        parse_terms({"terms": [{"id": "x", "vi": ["a"]}, {"id": "x", "vi": ["b"]}]})
    with pytest.raises(ValueError):
        parse_terms([])
