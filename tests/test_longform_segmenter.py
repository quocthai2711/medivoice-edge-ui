"""Long-passage segmenter ("Đoạn dài"): boundary logic, overlap dedupe, tail carry-over,
provisional sentences revised once, long-sentence splits. Scripted recogniser + VAD, no
models."""

from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.longform.boundary import (
    BoundaryScorer,
    Combiner,
    TextBoundaryModel,
    clause_bonus,
    gap_features,
    load_text_model,
    norm_word,
)
from src.pipeline.longform.decoders import ScriptedDecoder, ScriptedVAD, join_units, split_units, tokens_to_words
from src.pipeline.longform.segmenter import LongFormSegmenter, SegmenterConfig, dedupe_overlap

SR = 16000
WORD_S = 0.3


def make_script(sentences: list[list[str]], *, gaps: list[float], pauses: dict[tuple[int, int], float] | None = None,
                lead: float = 0.6):
    """Word timeline: words WORD_S apart; ``gaps[i]`` after sentence i; ``pauses[(i, k)]``
    after word k of sentence i. Returns (words with times, speech intervals, total s,
    true boundary times)."""
    pauses = pauses or {}
    t = lead
    words, speech, bounds = [], [], []
    for i, sent in enumerate(sentences):
        start = t
        for k, w in enumerate(sent):
            words.append((w, t))
            t += WORD_S
            if (i, k) in pauses:
                speech.append((start, t))
                t += pauses[(i, k)]
                start = t
        speech.append((start, t))
        bounds.append(t)
        t += gaps[i] if i < len(gaps) else 0.5
    return words, speech, t + 2.0, bounds


class PunctScorer(BoundaryScorer):
    """Deterministic: a word ending in "." ends a sentence, nothing else does."""

    def __init__(self, lang: str = "vi") -> None:
        super().__init__(lang, punctuated=True, use_text_model=False,
                         combiner=Combiner(a=0.0, b=0.0, c=8.0, d=0.0, bias=-4.0))


def run(words, speech, total_s, *, timed=True, scorer=None, config=None, block_s=0.1, punctuated=True):
    dec = ScriptedDecoder(words, "vi", punctuated=punctuated, timed=timed)
    seg = LongFormSegmenter(dec, vad=ScriptedVAD(speech), config=config or SegmenterConfig(),
                            scorer=scorer or PunctScorer())
    events = []
    audio = np.zeros(int(total_s * SR), np.float32)
    block = int(block_s * SR)
    for off in range(0, audio.size, block):
        events += seg.feed(audio[off : off + block])
    events += seg.flush()
    return seg, events, dec


def finals(seg) -> list[str]:
    return [" ".join(s.words) for s in seg.sentences if s.status == "final"]


S1 = "bác uống thuốc huyết áp mỗi sáng .".split()
S2 = "nếu đau đầu thì gọi cho trạm y tế .".split()
S3 = "hai tuần nữa bác quay lại tái khám .".split()


def test_short_gaps_between_sentences_are_found_by_words_not_pause():
    words, speech, total, _b = make_script([S1, S2, S3], gaps=[0.12, 0.1, 0.8], pauses={(1, 3): 0.7})
    seg, _ev, _dec = run(words, speech, total)
    assert finals(seg) == [" ".join(S1), " ".join(S2), " ".join(S3)]


def test_every_word_exactly_once_and_in_order():
    sents = [S1, S2, S3, S1, S2]
    words, speech, total, _b = make_script(sents, gaps=[0.15, 0.3, 0.1, 0.6, 1.0])
    seg, _ev, _dec = run(words, speech, total)
    flat = [w for s in seg.sentences for w in s.words]
    assert flat == [w for s in sents for w in s]


def test_mid_sentence_pause_does_not_split_without_word_evidence():
    words, speech, total, _b = make_script([S2], gaps=[1.0], pauses={(0, 2): 0.8})
    seg, _ev, _dec = run(words, speech, total)
    assert finals(seg) == [" ".join(S2)]


def test_tail_is_carried_over_and_redecoded_with_the_next_audio():
    long = "sau khi về nhà bác nhớ đo huyết áp mỗi sáng và ghi lại vào sổ theo dõi nhé .".split()
    words, speech, total, bounds = make_script([S1, long], gaps=[0.2, 1.0])
    cfg = SegmenterConfig(decode_every_s=1.0)
    seg, _ev, dec = run(words, speech, total, config=cfg)
    assert finals(seg) == [" ".join(S1), " ".join(long)]
    # After S1 was final, decodes start at the cut (between S1 and the next sentence) and not
    # at 0: the tail is decoded again with the new audio, not glued from pieces.
    later = [a for a, _b in dec.calls if a > 0.5]
    assert later and min(later) >= bounds[0] - 0.05
    assert all(a < bounds[0] + 0.25 for a in later[:1])
    # The open tail was decoded more than once while it was being spoken.
    assert sum(1 for a, _b in dec.calls if abs(a - min(later)) < 1e-6) >= 2


def test_untimed_decoder_overlap_is_deduplicated():
    sents = [S1, S2, S3]
    words, speech, total, _b = make_script(sents, gaps=[0.4, 0.5, 1.0])
    seg, _ev, _dec = run(words, speech, total, timed=False)
    flat = [w for s in seg.sentences if s.status == "final" for w in s.words]
    assert flat == [w for s in sents for w in s]


def test_dedupe_overlap_alignment():
    assert dedupe_overlap("a b c d".split(), "c d e f".split()) == 2
    assert dedupe_overlap("uống thuốc mỗi sáng .".split(), "sáng nếu đau".split()) == 0
    assert dedupe_overlap(["sáng"], ["Sáng.", "nếu"]) == 1
    # one wrong word in a three-word overlap still aligns
    assert dedupe_overlap("x đo huyết áp".split(), "đo huyết ấp mỗi".split()) == 3
    assert dedupe_overlap([], ["a"]) == 0


class ProvScorer(BoundaryScorer):
    """'thuốc' looks like an end when nothing follows yet; with words after it, it is not."""

    def __init__(self) -> None:
        super().__init__("vi", punctuated=True, use_text_model=False, combiner=Combiner())

    def prob(self, raw_words, i, since, pause_s):
        w = str(raw_words[i])
        if w.endswith("."):
            return 0.95
        if w == "thuốc" and i == len(raw_words) - 1:
            return 0.8
        return 0.05


def test_provisional_sentence_is_revised_once_when_the_speaker_goes_on():
    sent = "bác uống thuốc sau bữa ăn sáng .".split()
    words, speech, total, _b = make_script([sent], gaps=[1.2], pauses={(0, 2): 0.45})
    seg, events, _dec = run(words, speech, total, scorer=ProvScorer())
    kinds = [k for k, _s in events]
    # translated at the pause as "bác uống thuốc", then revised (same id) once the rest came
    assert kinds[0] == "commit" and "revise" in kinds
    assert kinds.count("revise") == 1
    assert finals(seg) == [" ".join(sent)]
    assert len(seg.sentences) == 1 and seg.sentences[0].revision == 1
    assert {s.id for _k, s in events} == {seg.sentences[0].id}


def test_provisional_sentence_confirmed_unchanged_is_finalized_not_revised():
    a = "bác uống thuốc".split()
    b = "rồi đi ngủ .".split()

    class S(ProvScorer):
        def prob(self, raw_words, i, since, pause_s):
            if str(raw_words[i]) == "thuốc":
                return 0.9
            return super().prob(raw_words, i, since, pause_s)

    words, speech, total, _b = make_script([a, b], gaps=[0.5, 1.0])
    seg, events, _dec = run(words, speech, total, scorer=S())
    assert finals(seg) == ["bác uống thuốc", "rồi đi ngủ ."]
    assert seg.sentences[0].revision == 0


def test_overlong_sentence_is_split_at_a_clause_boundary():
    part = "bệnh nhân cần nghỉ ngơi uống nhiều nước ăn đồ mềm".split()
    sent = part + ["và"] + part + ["và"] + part + ["."]
    words, speech, total, _b = make_script([sent], gaps=[1.0])
    cfg = SegmenterConfig(max_words=14)
    seg, _ev, _dec = run(words, speech, total, config=cfg)
    out = finals(seg)
    assert len(out) >= 2
    assert " ".join(out).split() == sent
    assert all(len(s.split()) <= 18 for s in out[:-1])


def test_stream_end_closes_the_tail():
    words, speech, total, _b = make_script([["xin", "chào", "bác"]], gaps=[0.0])
    dec = ScriptedDecoder(words, "vi", punctuated=True)
    seg = LongFormSegmenter(dec, vad=ScriptedVAD(speech), scorer=PunctScorer())
    audio = np.zeros(int(1.7 * SR), np.float32)  # stops right after the last word
    for off in range(0, audio.size, 1600):
        seg.feed(audio[off : off + 1600])
    ev = seg.flush()
    assert finals(seg) == ["xin chào bác"]
    assert any(k == "commit" for k, _s in ev) or seg.sentences
    assert seg.flush() == []


def test_silence_only_keeps_no_audio_backlog():
    dec = ScriptedDecoder([], "vi")
    seg = LongFormSegmenter(dec, vad=ScriptedVAD([]), scorer=PunctScorer())
    for _ in range(300):
        seg.feed(np.zeros(1600, np.float32))
    assert dec.calls == []
    assert seg._audio.size <= 2 * SR  # noqa: SLF001


# ------------------------------------------------------------------ boundary model & helpers
def test_text_models_ship_and_score_sentence_ends():
    m = load_text_model("vi")
    assert m is not None, "src/pipeline/longform/data/boundary_vi.npz missing"
    end = m.logit("bác có câu hỏi gì không".split(), "tôi sẽ".split())
    mid = m.logit("bác có câu".split(), "hỏi gì".split())
    assert end > mid
    assert load_text_model("en") is not None


def test_model_roundtrip(tmp_path):
    from src.pipeline.longform.boundary import DIM, feature_indices

    full = np.zeros(DIM, np.float32)
    left = np.zeros(DIM, np.float32)
    for i in feature_indices(gap_features(["a"], ["b"])):
        full[i] = 0.5
    m = TextBoundaryModel(full, left, {"x": 1})
    m.save(tmp_path / "m.npz")
    m2 = TextBoundaryModel.load(tmp_path / "m.npz")
    assert m2.meta == {"x": 1}
    assert m2.logit(["a"], ["b"]) == pytest.approx(m.logit(["a"], ["b"]), abs=1e-2)


def test_word_helpers():
    assert norm_word("Không?") == "không"
    assert split_units("你好。我头疼，", "zh") == ["你", "好。", "我", "头", "疼，"]
    assert join_units(["你", "好。"], "zh") == "你好。"
    assert join_units(["xin", "chào"], "vi") == "xin chào"
    ws = tokens_to_words([" HE", "LLO", " WORLD", "."], [0.0, 0.1, 0.5, 0.8], 10.0, lower=True)
    assert [(w.text, round(w.start, 2)) for w in ws] == [("hello", 10.0), ("world.", 10.5)]
    assert clause_bonus(["ăn", "uống,", "và"], 1, "vi") == 1.0
    assert clause_bonus(["ăn", "uống", "nhưng", "không"], 1, "vi") > 0
