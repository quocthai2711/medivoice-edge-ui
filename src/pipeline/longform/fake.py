"""Simulated long passage for MEDIVOICE_WEB_FAKE=1 (UI work, screenshots). Everything here
is scripted and the UI labels it "GIẢ LẬP": the words arrive on a fixed timeline (a doctor's
discharge advice with pauses inside sentences and short gaps between them), the recogniser
is ``ScriptedDecoder`` and the translations are written here, not produced by a model. The
real boundary model and segmenter run on it, so provisional/revised sentences happen as they
would live.
"""

from __future__ import annotations

from src.pipeline.longform.boundary import norm_word

# (sentence as the recogniser would give it, translation, pause inside at word index or -1,
#  pause seconds, gap after seconds)
VI_PASSAGE: list[tuple[str, str, int, float, float]] = [
    ("Chào bác, hôm nay bác được xuất viện rồi.", "Hello, today you are being discharged.", 2, 0.35, 0.3),
    ("Kết quả xét nghiệm máu của bác đã ổn định.", "Your blood test results are now stable.", -1, 0.0, 0.4),
    ("Bác uống thuốc huyết áp amlodipin năm miligam mỗi ngày một viên vào buổi sáng.",
     "Take one amlodipine five milligram blood pressure tablet every morning.", 6, 0.45, 0.4),
    ("Thuốc tiểu đường metformin thì uống hai lần một ngày sau bữa ăn sáng và tối.",
     "Take the diabetes medicine metformin twice a day after breakfast and dinner.", 4, 0.5, 0.2),
    ("Bác nhớ đo huyết áp mỗi sáng và ghi vào sổ.", "Remember to check your blood pressure every morning and write it in the notebook.", -1, 0.0, 0.5),
    ("Nếu huyết áp trên một trăm sáu mươi thì bác gọi cho trạm y tế.", "If your blood pressure is above one hundred sixty, call the health station.", 5, 0.45, 0.35),
    ("Bác ăn nhạt, hạn chế đồ mặn và không uống rượu.", "Eat a low-salt diet, limit salty food and do not drink alcohol.", 2, 0.3, 0.6),
    ("Nếu bác thấy đau ngực hoặc khó thở thì phải đến bệnh viện ngay.", "If you have chest pain or trouble breathing, go to the hospital immediately.", 6, 0.4, 0.4),
    ("Hai tuần nữa bác quay lại tái khám nhé.", "Come back for a follow-up visit in two weeks.", -1, 0.0, 0.3),
    ("Bác có câu hỏi gì không?", "Do you have any questions?", -1, 0.0, 1.0),
]

EN_PASSAGE: list[tuple[str, str, int, float, float]] = [
    ("Your test results came back today.", "Kết quả xét nghiệm của anh đã có hôm nay.", -1, 0.0, 0.3),
    ("Your blood sugar is still a little high, so we will adjust the dose.", "Đường huyết của anh vẫn hơi cao, nên chúng tôi sẽ chỉnh liều.", 6, 0.5, 0.2),
    ("Take metformin five hundred milligrams twice a day with meals.", "Uống metformin năm trăm miligam hai lần một ngày trong bữa ăn.", 4, 0.4, 0.4),
    ("Please avoid sugary drinks and walk for thirty minutes every day.", "Vui lòng tránh đồ uống có đường và đi bộ ba mươi phút mỗi ngày.", -1, 0.0, 0.15),
    ("If you feel dizzy or very tired, call us right away.", "Nếu anh thấy chóng mặt hoặc rất mệt, hãy gọi cho chúng tôi ngay.", 5, 0.45, 0.3),
    ("We will see you again in one month.", "Chúng tôi sẽ gặp lại anh sau một tháng.", -1, 0.0, 1.0),
]

WORD_S = 0.27


def _passage(lang: str) -> list[tuple[str, str, int, float, float]]:
    return EN_PASSAGE if lang == "en" else VI_PASSAGE


def passage_script(lang: str) -> tuple[list[tuple[str, float]], list[tuple[float, float]], float]:
    """(words with start times, speech intervals, total seconds). Vietnamese words come
    lower-case without punctuation (like gipformer); English keeps punctuation (Parakeet)."""
    t = 0.8
    words: list[tuple[str, float]] = []
    speech: list[tuple[float, float]] = []
    for sent, _tr, pause_at, pause_s, gap in _passage(lang):
        toks = sent.split()
        if lang == "vi":
            toks = [norm_word(w) for w in toks]
        start = t
        for k, w in enumerate(toks):
            words.append((w, t))
            t += WORD_S
            if k == pause_at:
                speech.append((start, t))
                t += pause_s
                start = t
        speech.append((start, t))
        t += gap
    return words, speech, t + 1.5


def _key(text: str) -> str:
    return " ".join(w for w in (norm_word(x) for x in str(text).split()) if w)


def scripted_translation(text: str, src: str, tgt: str) -> str | None:
    """The written translation of a passage sentence (or of two joined ones)."""
    if (src, tgt) not in (("vi", "en"), ("en", "vi")):
        return None
    table = {_key(s): tr for s, tr, *_ in _passage(src)}
    key = _key(text)
    if key in table:
        return table[key]
    # A merged or split sentence: translate the known sentences it covers.
    out, rest = [], key
    for s, tr, *_ in _passage(src):
        k = _key(s)
        if rest.startswith(k):
            out.append(tr)
            rest = rest[len(k):].strip()
    if out and not rest:
        return " ".join(out)
    return None
