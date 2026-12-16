"""Transcript finalisation for the Vietnamese recogniser (no models): question-mark
restoration rules of 28/11/2026 (src/pipeline/asr_engine.py) and the clean-ups of
src/pipeline/asr/postprocess.py."""

from __future__ import annotations

import pytest

from src.pipeline.asr.postprocess import finalize_transcript
from src.pipeline.asr_engine import restore_vi_question_mark


def _final(text: str) -> str:
    return finalize_transcript(text, "vi", punctuated=False, apply_terms=False)[0]


@pytest.mark.parametrize(
    "spoken",
    [
        "bác có đau không",
        "đau không",
        "có không",
        "bác đã ăn sáng chưa",
        # softeners after the question word
        "tôi gọi điện thoại có được không ạ",
        "thuốc này uống thế nào ạ",
        "bác đau ở đâu ạ",
        "xem hỏi ai vậy",
        "cô ta ngủ bao lâu rồi",
        # quantity questions that are not sentence-final
        "hết bao nhiêu tiền",
        "đi vào trong thành phố hết bao nhiêu tiền",
        "đến hồ chí minh thì mất mấy tiếng",
        "bạn học tiếng trung mấy năm rồi",
        "bác sốt mấy ngày rồi",
        # alternatives with "hay là"
        "bác muốn nằm hay là ngồi",
        # negation does not cancel a "có ... không" question or a why-question
        "bác có đau không đau ở chỗ nào",
        "sao bác không nói gì",
    ],
)
def test_questions_get_a_question_mark(spoken: str) -> None:
    assert _final(spoken).endswith("?"), spoken


@pytest.mark.parametrize(
    "spoken",
    [
        # bare answers are not yes/no questions
        "không",
        "dạ không",
        "chưa ạ",
        "tôi thì chưa",
        "tôi nghĩ là không",
        # negative polarity: nothing / nobody / never / nowhere
        "tôi không ăn gì",
        "tôi không đi đâu",
        "tôi chưa bao giờ",
        "anh nhớ uống thuốc đều mỗi ngày không bỏ liều nào",
        "tôi không biết bao lâu nữa mới khỏi",
        # "mấy" = a few / these; first-person statements
        "tôi sốt mấy ngày rồi",
        "mấy hôm nay bác ngủ kém",
        "có mấy viên thôi",
        "uống trước hay là sau ăn đều được",
        # unchanged legacy statements
        "không sao đâu",
        "không có cách nào khác",
        "lúc nào tôi cũng bận",
        "cảm ơn bác sĩ ạ",
        "tôi sẽ quay lại sau mười lăm phút",
    ],
)
def test_statements_keep_a_full_stop(spoken: str) -> None:
    out = _final(spoken)
    assert out.endswith(".") and "?" not in out, spoken


def test_legacy_switch_restores_the_old_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    assert restore_vi_question_mark("hết bao nhiêu tiền.").endswith("?")
    assert restore_vi_question_mark("dạ không.") == "dạ không."
    monkeypatch.setenv("MEDIVOICE_VI_QUESTION_RULES", "legacy")
    assert restore_vi_question_mark("hết bao nhiêu tiền.") == "hết bao nhiêu tiền."
    assert restore_vi_question_mark("dạ không.") == "dạ không?"
    # cues both rule sets share
    assert restore_vi_question_mark("anh có mang theo hộ chiếu không.").endswith("?")


def test_final_question_particle_survives_the_filler_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    # "à" closing a question is a particle; elsewhere it is a hesitation and is dropped.
    assert _final("anh đến sự kiện này lần đầu à") == "Anh đến sự kiện này lần đầu à?"
    assert _final("à đến trễ bao nhiêu lâu") == "Đến trễ bao nhiêu lâu?"
    assert _final("ờ tôi hiểu rồi") == "Tôi hiểu rồi."
    # nothing but a hesitation is not a sentence
    assert _final("à") == "" and _final("ờ") == ""
    monkeypatch.setenv("MEDIVOICE_VI_QUESTION_RULES", "legacy")
    assert _final("anh đến sự kiện này lần đầu à") == "Anh đến sự kiện này lần đầu ?"


def test_eval_normaliser_can_write_out_english_contractions() -> None:
    """scripts/eval_asr.py: the organiser references say "i am", Parakeet writes "I'm". The
    default normaliser (every earlier number) counts that as two errors; expand=True does not."""
    from scripts.eval_asr import edit_distance, norm

    ref = "i am sorry i do not think we can make it at five o clock all right"
    hyp = "I'm sorry, I don't think we can make it at five o'clock. Alright."
    assert edit_distance(norm(ref, "en"), norm(hyp, "en")) > 0
    assert norm(ref, "en", expand=True) == norm(hyp, "en", expand=True)
    # real differences stay errors, and Vietnamese is untouched
    assert norm("i would like it", "en", expand=True) != norm("I'd like it", "en", expand=True)
    assert norm("Bác có đau không?", "vi", expand=True) == norm("bác có đau không", "vi")


def test_only_the_last_sentence_of_punctuated_text_decides() -> None:
    assert restore_vi_question_mark("Bác uống bao nhiêu viên rồi? Tôi sẽ ghi lại.") == \
        "Bác uống bao nhiêu viên rồi? Tôi sẽ ghi lại."
    assert restore_vi_question_mark("Chào bác. Bác có đau không.") == "Chào bác. Bác có đau không?"
