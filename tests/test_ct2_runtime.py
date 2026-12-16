"""CTranslate2 runtime: tier routing, translator hypothesis handling, engine validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.desktop.state import DEFAULT_MT_TIER, compute_source_revision, resolve_mt_tier
from src.pipeline.asr_engine import ASREngine
from src.pipeline.ct2_translator import CT2Translator
from src.pipeline.mt_engine import MTEngine


def test_resolve_mt_tier_routes_each_engine() -> None:
    assert DEFAULT_MT_TIER == "vinai_ct2"
    assert resolve_mt_tier("vi_to_en", "vinai_ct2") == "vinai_ct2"
    assert resolve_mt_tier("en_to_vi", "vinai_ct2") == "vinai_ct2"
    assert resolve_mt_tier("vi_to_en", "marian_fast") == "marian_fast"
    # Marian is VI->EN only.
    assert resolve_mt_tier("en_to_vi", "marian_fast") == "nllb_candidate"
    assert resolve_mt_tier("vi_to_en", "nllb_winner") == "nllb_candidate"
    assert compute_source_revision("xin chào", "vi_to_en", "vinai_ct2") != compute_source_revision(
        "xin chào", "vi_to_en", "marian_fast"
    )


class _FakeTokenizer:
    eos_token = "</s>"

    def __init__(self) -> None:
        self.src_lang = None

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split()) + 2))

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"t{i}" for i in ids]

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[str]:
        return tokens

    def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:
        return " ".join(ids)


class _FakeCT2:
    def __init__(self, hypotheses: list[list[str]]) -> None:
        self.hypotheses = hypotheses
        self.calls: list[dict] = []

    def translate_batch(self, batch, **kwargs):
        self.calls.append({"batch": batch, **kwargs})
        return [SimpleNamespace(hypotheses=self.hypotheses)]


def _translator(hypotheses: list[list[str]]) -> tuple[CT2Translator, _FakeCT2]:
    translator = CT2Translator("mbart_directional", {"vi_to_en": "unused"})
    fake = _FakeCT2(hypotheses)
    translator._translators = {"vi_to_en": fake}
    translator._tokenizers = {"vi_to_en": _FakeTokenizer()}
    return translator, fake


def test_ct2_translator_drops_language_code_and_truncated_hypotheses() -> None:
    translator, fake = _translator(
        [
            ["en_XX", "Hello", "doctor", "</s>"],
            ["en_XX", "cut", "mid", "sentence"],  # hit max length, no EOS
        ]
    )
    hyps = translator.translate("Chào bác sĩ", "vi_to_en", beam_size=2, num_hypotheses=2)
    assert [h.text for h in hyps] == ["Hello doctor"]
    assert fake.calls[0]["target_prefix"] == [["en_XX"]]
    assert fake.calls[0]["return_end_token"] is True
    assert fake.calls[0]["beam_size"] == 2


def test_ct2_translator_rejects_unknown_family_and_direction() -> None:
    with pytest.raises(ValueError):
        CT2Translator("marian", {"vi_to_en": "x"})
    with pytest.raises(ValueError):
        CT2Translator("nllb", {"vi_to_fr": "x"})
    translator, _ = _translator([["en_XX", "ok", "</s>"]])
    with pytest.raises(ValueError):
        translator.translate("ok", "en_to_vi")


def test_engines_validate_backend_arguments() -> None:
    with pytest.raises(ValueError):
        MTEngine(backend="onnx")
    with pytest.raises(ValueError):
        MTEngine(backend="ct2")  # needs ct2_models
    engine = MTEngine(
        backend="ct2",
        ct2_models={"vi_to_en": "models/mt/ct2/x"},
        apply_glossary_alignment=False,
    )
    assert engine.normalizer.config.apply_glossary_alignment is False
    with pytest.raises(ValueError):
        ASREngine(backend="onnx")


def test_turn_benchmark_log_writes_jsonl_and_redacts_text_by_default(tmp_path) -> None:
    import json

    from src.desktop.benchmark_log import TurnBenchmarkLog

    redacted = TurnBenchmarkLog(tmp_path, include_text=False)
    redacted.write("translate", request_id=1, mt_ms=120.0, texts={"source_text": "đau ngực"})
    verbose = TurnBenchmarkLog(tmp_path, include_text=True)
    verbose.write("tts", request_id=1, first_audio_ms=250.0, texts={"source_text": "đau ngực"})

    rows = [json.loads(line) for line in redacted.path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["translate", "tts"]
    assert "source_text" not in rows[0]
    assert rows[1]["source_text"] == "đau ngực"
    assert rows[1]["first_audio_ms"] == 250.0


def test_restore_vi_question_mark_uses_lexical_cues_only() -> None:
    from src.pipeline.asr_engine import post_process_asr_transcript, restore_vi_question_mark

    assert restore_vi_question_mark("anh có mang theo hộ chiếu không.") == "anh có mang theo hộ chiếu không?"
    assert restore_vi_question_mark("bao lâu thì có đồ uống.") == "bao lâu thì có đồ uống?"
    assert restore_vi_question_mark("anh đang ở phòng nào để tôi kiểm tra.").endswith("?")
    assert restore_vi_question_mark("buổi tối mở đến mấy giờ.").endswith("?")
    for statement in ("Không sao đâu.", "Không có cách nào khác.", "Lúc nào tôi cũng bận.",
                      "Tôi sẽ quay lại sau mười lăm phút.", "Cảm ơn bác sĩ ạ."):
        assert restore_vi_question_mark(statement) == statement
    # "à" is a question particle at the end; it survives filler removal as "?".
    assert post_process_asr_transcript("anh đến lần đầu à.", "vi").endswith("?")
    assert post_process_asr_transcript("Is it here.", "en") == "Is it here."
