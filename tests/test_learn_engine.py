"""Learning engine, pure parts: Mandarin sound table, typed-answer grading, curriculum loading and
exercise generation / grading (deterministic with a seed, on a small fixture curriculum)."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import pytest

from src.web import learn_exercises as lx
from src.web.learn_content import CHECK_EVERY_S, Content, Item, meaning_lang_for
from src.web.learn_scoring import grade_typed, number_words, score_attempt, token_match
from src.web.learn_zh import ZhTable, align_pinyin, mark_syllable, syllables, zh_units
from test_learn_fixtures import PHRASES, WORDS, content, phrasebook, right_answer, vocab, write_content, wrong_answer  # noqa: F401

LANGS = ("en", "zh", "ko", "vi")


# ------------------------------------------------------------------ Mandarin sounds
def test_pinyin_aligns_with_characters_and_keeps_word_groups() -> None:
    a = align_pinyin("有什么可以帮您的吗？", "Yǒu shénme kěyǐ bāng nín de ma?")
    assert a is not None
    assert [(u["t"], u["r"]) for u in a["units"]][:3] == [("有", ("you", 3)), ("什", ("shen", 2)), ("么", ("me", 0))]
    assert [w["t"] for w in a["words"]] == ["有", "什么", "可以", "帮", "您", "的", "吗"]
    # xiān is one syllable: a syllable starting with a / o / e inside a word needs an apostrophe.
    assert [u["r"] for u in align_pinyin("先生", "xiānsheng")["units"]] == [("xian", 1), ("sheng", 0)]
    assert [u["r"] for u in align_pinyin("西安", "Xī'ān")["units"]] == [("xi", 1), ("an", 1)]
    # erhua, a Latin run inside the sentence, ü.
    assert align_pinyin("一点儿", "yīdiǎnr")["units"][-1] == {"t": "儿", "r": ("r", 0), "w": 0}
    assert [u["t"] for u in align_pinyin("做CT检查。", "Zuò CT jiǎnchá.")["units"]] == ["做", "CT", "检", "查"]
    assert align_pinyin("女儿", "nǚ'ér")["units"][0]["r"] == ("nü", 3)
    # Not alignable: fewer syllables than characters.
    assert align_pinyin("我是医生。", "Wǒ shì.") is None
    assert zh_units("做CT检查。") == ["做", "CT", "检", "查"]


def test_every_fixture_sentence_aligns() -> None:
    table = ZhTable.from_pairs([(p["zh"], p["zh_pinyin"]) for p in PHRASES] + [(w["zh"], w["zh_pinyin"]) for w in WORDS])
    assert table.failed == 0 and table.pairs == len(PHRASES) + len(WORDS)
    assert table.readings("疼")[0] == ("teng", 2) and table.roman("医") == "yī"


def test_typed_pinyin_with_marks_digits_or_no_tones() -> None:
    assert syllables("nǐ hǎo") == syllables("ni3 hao3") == syllables("ni3hao3") == [("ni", 3), ("hao", 3)]
    assert syllables("nihao") == [("ni", -1), ("hao", -1)]  # tone unknown
    assert syllables("nv3 xyz") == [("nü", 3), None]
    assert [mark_syllable(r) for r in (("hao", 3), ("liu", 2), ("gui", 4), ("nü", 3), ("de", 0))] == ["hǎo", "liú", "guì", "nǚ", "de"]


def test_table_tells_homophones_from_tone_slips() -> None:
    table = ZhTable.from_pairs([("我是医生。", "Wǒ shì yīshēng."), ("一天吃两次药。", "Yī tiān chī liǎng cì yào."), ("十", "shí")])
    assert table.compare("医", "一") == ("ok", None)  # yī / yī: the recogniser cannot tell
    status, note = table.compare("是", "十")
    assert status == "near" and note == {"syllable": "shi", "want": 4, "got": 2}
    assert table.compare("医", "药")[0] == "miss"
    assert table.compare("医", "鑫")[0] == "miss"  # a character the content never used
    # The seed list keeps the usual look-alikes known before any content is loaded.
    assert token_match("他", "她", "zh") == "ok" and token_match("哪", "那", "zh") == "near"


def test_spoken_chinese_homophone_is_ok_and_tone_slip_is_near_with_a_hint() -> None:
    table = ZhTable.from_pairs([(p["zh"], p["zh_pinyin"]) for p in PHRASES] + [("一十", "yī shí")])
    ok = score_attempt("我是医生。", "我是一生", "zh", zh=table, pinyin="Wǒ shì yīshēng.")
    assert ok["score"] == 100 and [t["r"] for t in ok["tokens"]] == ["wǒ", "shì", "yī", "shēng"]
    near = score_attempt("我是医生。", "我十医生", "zh", zh=table, pinyin="Wǒ shì yīshēng.")
    tok = near["tokens"][1]
    assert tok["s"] == "near" and tok["tone"] == {"syllable": "shi", "want": 4, "got": 2}
    assert near["score"] == 88 and "thanh" in near["hint"] and "«是»" in near["hint"]


# ------------------------------------------------------------------ numbers and spelling variants
def test_a_counting_line_heard_as_digits_is_not_another_language() -> None:
    for expected, heard, lang in [
        ("One, two, three, four, five.", "1, 2, 3, 4, 5", "en"),
        ("One, two, three, four, five.", "12345", "en"),  # no separators: read digit by digit
        ("Six, seven, eight, nine, ten.", "6, 7, 8, 9, 10", "en"),
        ("Một, hai, ba, bốn, năm.", "1, 2, 3, 4, 5", "vi"),
        ("Sáu, bảy, tám, chín, mười.", "6 7 8 9 10", "vi"),
        ("一、二、三、四、五。", "1、2、3、4、5", "zh"),
        ("一、二、三、四、五。", "12345", "zh"),
        ("일, 이, 삼, 사, 오.", "1, 2, 3, 4, 5", "ko"),
        ("육, 칠, 팔, 구, 십.", "6, 7, 8, 9, 10", "ko"),
    ]:
        res = score_attempt(expected, heard, lang)
        assert res["score"] == 100 and res["wrong_lang"] is False, (expected, heard, res["score"])
    # Still the wrong language when it is one; punctuation alone is not speech.
    assert score_attempt("One, two, three.", "một hai ba", "en")["wrong_lang"] is True
    assert score_attempt("Hello.", "...", "en")["wrong_lang"] is True
    # Digits that match nothing are counted as missed words, not as a foreign language.
    odd = score_attempt("Hello there.", "42", "en")
    assert odd["wrong_lang"] is False and odd["score"] == 0


def test_large_numbers_written_as_digits_become_the_words_the_phrase_uses() -> None:
    for expected, heard, lang in [
        ("The total is two hundred thousand dong.", "the total is 200,000 dong", "en"),
        ("The total is two hundred thousand dong.", "The total is 200000 dong.", "en"),
        ("Tổng cộng là hai trăm nghìn đồng.", "tổng cộng là 200.000 đồng", "vi"),
        ("Tổng cộng là hai trăm ngàn đồng.", "tổng cộng là 200,000 đồng", "vi"),  # the phrase's own word wins
        ("一共二十万越南盾。", "一共200000越南盾", "zh"),
        ("一共二十万越南盾。", "一共20万越南盾", "zh"),
        ("모두 이십만 동이에요.", "모두 200,000 동이에요", "ko"),
        ("모두 이십만 동이에요.", "모두 20만 동이에요", "ko"),
        ("That is one hundred and five thousand.", "that is 105,000", "en"),
        ("That is one hundred five thousand.", "that is 105,000", "en"),
        ("Tôi năm mươi lăm tuổi.", "tôi 55 tuổi", "vi"),
        ("Tôi hai mươi mốt tuổi.", "tôi 21 tuổi", "vi"),
        ("Một trăm lẻ năm nghìn đồng.", "105.000 đồng", "vi"),
        ("两千五百块。", "2500块", "zh"),
        ("一百零五块。", "105块", "zh"),
        ("스무 살이에요.", "20 살이에요", "ko"),
        ("열두 시예요.", "12시예요", "ko"),
        ("삼천오백 원이에요.", "3,500 원이에요", "ko"),
        ("It is nine o'clock.", "it is 9:00", "en"),
        ("Bây giờ là chín giờ.", "bây giờ là 9h", "vi"),
        ("It is on the third floor.", "it is on the 3rd floor", "en"),
        ("My temperature is thirty-eight point five.", "my temperature is 38.5", "en"),
        ("Tôi sốt ba mươi tám phẩy năm độ.", "tôi sốt 38,5 độ", "vi"),
    ]:
        res = score_attempt(expected, heard, lang)
        assert res["score"] == 100 and res["extra"] == 0, (expected, heard, res["score"], [t["heard"] for t in res["tokens"]])
    assert number_words(200000, "en") == ["two hundred thousand"] and number_words(200000, "zh") == ["二十万"]
    assert number_words(200000, "ko") == ["이십만"] and number_words(200000, "vi")[:2] == ["hai trăm nghìn", "hai trăm ngàn"]
    assert number_words(2000, "zh") == ["二千", "两千"] and number_words(110, "zh") == ["一百一十"] and number_words(11, "zh") == ["十一"]
    assert number_words(24, "vi") == ["hai mươi bốn", "hai mươi tư"] and number_words(15, "vi") == ["mười lăm"]
    assert number_words(21, "ko") == ["이십일", "스물한"] and number_words(10000, "ko") == ["만", "일만"]
    assert number_words(1250000, "en")[1] == "one million two hundred and fifty thousand" and number_words(-1, "en") == []
    # A wrong number is still wrong.
    wrong = score_attempt("The total is two hundred thousand dong.", "the total is 300,000 dong", "en")
    assert wrong["score"] < 100 and wrong["tokens"][3]["s"] == "miss"


def test_english_spelling_variants_are_the_same_word() -> None:
    assert score_attempt("Okay.", "OK", "en")["score"] == 100 and score_attempt("Okay.", "O.K.", "en")["score"] == 100
    assert score_attempt("OK, thank you.", "okay thank you", "en")["score"] == 100
    assert score_attempt("It is all right.", "it is alright", "en")["score"] == 100
    assert score_attempt("Alright.", "all right", "en")["score"] == 100
    assert score_attempt("Come back for a check-up.", "come back for a checkup", "en")["score"] == 100
    assert score_attempt("Go to the health center.", "go to the health centre", "en")["score"] == 100
    assert score_attempt("You need an X-ray.", "you need an xray", "en")["score"] == 100
    assert token_match("okay", "ok", "en") == "ok" and token_match("okay", "oak", "en") == "miss"
    assert grade_typed("Okay.", "ok", "en")["score"] == 100


# ------------------------------------------------------------------ typed answers
def test_typed_vietnamese_without_tone_marks_is_near_and_case_punctuation_do_not_count() -> None:
    plain = grade_typed("Tôi bị đau đầu.", "toi bi dau dau", "vi")
    assert [t["s"] for t in plain["tokens"]] == ["near"] * 4 and plain["score"] == 50 and plain["score_loose"] == 100
    assert "dấu" in plain["hint"]
    assert grade_typed("Tôi bị đau đầu.", "  TÔI BỊ ĐAU ĐẦU!! ", "vi")["score"] == 100
    one_slip = grade_typed("Tôi bị đau đầu.", "Tôi bị đau đâu", "vi")
    assert [t["s"] for t in one_slip["tokens"]] == ["ok", "ok", "ok", "near"] and one_slip["score"] == 88


def test_typed_english_spelling_slips_and_empty_answer() -> None:
    res = grade_typed("I am allergic to penicillin.", "i am alergic to penicilin", "en")
    assert [t["s"] for t in res["tokens"]] == ["ok", "ok", "near", "ok", "near"] and res["score"] == 80
    empty = grade_typed("Hello.", "   ", "en")
    assert empty["score"] == 0 and empty["hint"] == "Chưa gõ câu trả lời." and empty["wrong_lang"] is False


def test_chinese_and_korean_may_be_typed_in_romanisation() -> None:
    full = grade_typed("我是医生。", "wo3 shi4 yi1sheng1", "zh", roman="Wǒ shì yīshēng.")
    assert full["mode"] == "roman" and full["score"] == 100
    bare = grade_typed("我是医生。", "wo shi yisheng", "zh", roman="Wǒ shì yīshēng.")
    assert bare["score"] == 50 and all(t["s"] == "near" and t["tone"]["got"] == -1 for t in bare["tokens"])
    slip = grade_typed("我是医生。", "wǒ shí yīshēng", "zh", roman="Wǒ shì yīshēng.")
    assert [t["s"] for t in slip["tokens"]] == ["ok", "near", "ok", "ok"] and "thanh 4" in slip["hint"]
    assert grade_typed("我是医生。", "我是医生", "zh", roman="Wǒ shì yīshēng.")["mode"] == "script"
    ko = grade_typed("저는 의사입니다.", "Jeoneun uisaimnida", "ko", roman="Jeoneun uisaimnida.")
    assert ko["mode"] == "roman" and ko["score"] == 100 and [t["t"] for t in ko["tokens"]] == ["저는", "의사입니다"]
    assert grade_typed("저는 의사입니다.", "jeonun uisaimnida", "ko", roman="Jeoneun uisaimnida.")["tokens"][0]["s"] == "near"
    assert grade_typed("저는 의사입니다.", "jeoneunuisaimnida", "ko", roman="Jeoneun uisaimnida.")["score"] == 100
    # Without a romanisation to compare with, Latin letters are simply the wrong script.
    assert grade_typed("我是医生。", "wo shi yisheng", "zh")["score"] == 0


# ------------------------------------------------------------------ content
def test_content_loads_units_vocab_dialogues_sounds(content: Content) -> None:  # noqa: F811
    data = content.get()
    assert [u["id"] for u in data.units] == ["u1", "u2"] and data.units[0]["lessons"] == ["l-greet", "l-pain"]
    assert [x["id"] for x in data.path_lessons()] == ["l-greet", "l-pain", "l-med"] and data.lesson("l-med")["level"] == 2
    assert len(data.words) == 8 and data.topic_words("body") == ["w:head", "w:stomach", "w:fever", "w:doctor"]
    assert data.dialogues[0]["turns"][1] == {"speaker": "patient", "phrase_id": "p2"}
    assert set(data.sounds) == {"zh", "en"} and data.sounds["zh"]["groups"][0]["items"][0]["roman"] == "mā"
    assert data.warnings == [] and data.zh.failed == 0
    word = data.item("w:head")
    assert word.type == "word" and word.category == "body" and word.examples == ("p2",) and word.roman["zh"] == "tóuténg"
    assert data.item("p2").text("ko") == "머리가 아파요." and data.item("nope") is None and data.item("my:x") is None


def test_content_without_optional_files_and_with_v2_phrasebook(tmp_path: Path) -> None:
    book = phrasebook()
    del book["units"]
    for lesson in book["lessons"]:
        del lesson["unit"], lesson["level"]
    data = Content(write_content(tmp_path / "c", with_optional=False, book=book)).get()
    assert data.words == {} and data.dialogues == [] and data.sounds == {} and data.topics == []
    assert [u["id"] for u in data.units] == ["co-ban"] and data.units[0]["lessons"] == ["l-greet", "l-pain", "l-med"]
    assert all(x["level"] == 1 and x["unit"] == "co-ban" for x in data.lessons)


def test_content_tolerates_bad_entries(tmp_path: Path) -> None:
    book = phrasebook()
    book["phrases"].append({"category": "pain", "vi": "không có id"})
    book["phrases"].append({"id": "x1", "category": "pain", "vi": "Chỉ có tiếng Việt."})
    book["lessons"][0]["phrases"].append("ghost")
    book["lessons"].append({"id": "empty", "vi": "Rỗng", "phrases": ["ghost"]})
    book["lessons"].append({"id": "l-extra", "vi": "Thêm", "phrases": ["x1"]})  # in no unit
    path = write_content(tmp_path / "c", book=book)
    (path.parent / "dialogues.json").write_text(json.dumps({"dialogues": [
        {"id": "one-role", "vi": "x", "turns": [{"speaker": "staff", "phrase_id": "p1"}, {"speaker": "staff", "phrase_id": "m2"}]},
        {"id": "ok", "vi": "y", "turns": [{"speaker": "staff", "phrase_id": "p1"}, {"speaker": "patient", "phrase_id": "ghost"},
                                         {"speaker": "patient", "phrase_id": "p2"}]},
    ]}), encoding="utf-8")
    (path.parent / "sounds.json").write_text("[1, 2]", encoding="utf-8")
    data = Content(path).get()
    assert "ghost" not in data.lesson("l-greet")["phrases"] and data.lesson("empty") is None
    assert data.units[-1] == {"id": "bai-khac", "vi": "Bài khác", "en": "More lessons", "lessons": ["l-extra"]}
    assert [d["id"] for d in data.dialogues] == ["ok"] and len(data.dialogues[0]["turns"]) == 2
    assert data.sounds == {} and len(data.warnings) >= 4
    assert data.item("x1").has("vi") and not data.item("x1").has("en")


def test_content_reloads_changed_files_and_keeps_the_last_good_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_content(tmp_path / "c")
    content = Content(path)  # noqa: F811
    first = content.get()
    assert content.get() is first  # cached

    def touch(file: Path, text: str) -> None:
        file.write_text(text, encoding="utf-8")
        stamp = time.time() + 5 + touch.n
        touch.n += 5
        os.utime(file, (stamp, stamp))
        content._checked = -1e9  # skip the stat throttle  # noqa: SLF001

    touch.n = 0
    book = phrasebook()
    book["phrases"][0]["en"] = "Hello there."
    touch(path, json.dumps(book, ensure_ascii=False))
    second = content.get()
    assert second is not first and second.version != first.version and second.item("g1").text("en") == "Hello there."
    # A file that turns invalid while the app runs does not take the lessons down.
    touch(path, "{ not json")
    third = content.get()
    assert third.item("g1").text("en") == "Hello there." and any("phrasebook.json" in w for w in third.warnings)
    touch(path.parent / "vocab.json", "{ not json")
    assert len(content.get().words) == 8 and any("vocab.json" in w for w in content.get().warnings)
    (path.parent / "vocab.json").unlink()
    content._checked = -1e9  # noqa: SLF001
    assert content.get().words == {}
    assert CHECK_EVERY_S > 0
    with pytest.raises(FileNotFoundError):
        Content(tmp_path / "missing" / "phrasebook.json").get()
    (tmp_path / "bad.json").write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Không đọc được sổ tay"):
        Content(tmp_path / "bad.json").get()


def test_meaning_language_rules() -> None:
    all4 = {"vi": "a", "en": "b", "zh": "c", "ko": "d"}
    assert meaning_lang_for(all4, "en") == "vi" and meaning_lang_for(all4, "vi", "ko") == "ko"
    assert meaning_lang_for({"vi": "a", "ko": "d"}, "vi", "en") == "ko"  # an own phrase with two languages
    assert meaning_lang_for({"en": "b", "ko": "d"}, "ko") == "en"


# ------------------------------------------------------------------ exercises
def _env(content: Content, lang: str, **kw) -> lx.Env:  # noqa: F811
    return lx.Env(data=content.get(), lang=lang, **kw)


def _public(exercises: list[dict]) -> list[dict]:
    return [ex["public"] for ex in exercises]


@pytest.mark.parametrize("lang", LANGS)
def test_generation_is_deterministic_for_a_seed(content: Content, lang: str) -> None:  # noqa: F811
    refs = content.get().lesson("l-greet")["phrases"]
    a = lx.number(lx.build_lesson(_env(content, lang), refs, random.Random("7|lesson")))
    b = lx.number(lx.build_lesson(_env(content, lang), refs, random.Random("7|lesson")))
    c = lx.number(lx.build_lesson(_env(content, lang), refs, random.Random("8|lesson")))
    assert _public(a) == _public(b) and [ex["key"] for ex in a] == [ex["key"] for ex in b]
    assert _public(a) != _public(c)
    assert json.dumps(_public(a), ensure_ascii=False)  # JSON-serialisable


@pytest.mark.parametrize("lang", LANGS)
def test_lesson_starts_new_items_with_recognition_then_production(content: Content, lang: str) -> None:  # noqa: F811
    refs = content.get().lesson("l-greet")["phrases"]
    exercises = lx.number(lx.build_lesson(_env(content, lang), refs, random.Random(3)))
    first: dict[str, list[str]] = {}
    for ex in exercises:
        if ex["kind"] != "match":
            first.setdefault(ex["refs"][0], []).append(ex["kind"] + (":" + ex["mode"] if ex["mode"] else ""))
    recognition = {"listen_meaning", "text_meaning", "meaning_pick", "listen_text", "fill:choose"}
    for ref in refs:
        kinds = first[ref]
        assert kinds[0] == "card" and kinds[1] in recognition, (ref, kinds)
        produced = [i for i, k in enumerate(kinds) if lx.is_production(*(k.split(":") + [""])[:2])]
        assert produced and min(produced) >= 2, (ref, kinds)
    assert sum(ex["kind"] == "match" for ex in exercises) == 1
    assert any(ex["kind"] == "speak" for ex in exercises)
    # A learner who knows the items (box >= 2) gets no cards and no recognition step.
    known = {ref: {"box": 2} for ref in refs}
    again = lx.build_lesson(_env(content, lang, state=known), refs, random.Random(3))
    assert not any(ex["kind"] == "card" for ex in again) and len(again) < len(exercises)
    short = lx.build_lesson(_env(content, lang), refs, random.Random(3), size="short")
    assert len(short) < len(exercises)


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("kind", lx.CHOICE_KINDS)
def test_distractors_are_plausible_and_never_duplicate_the_answer(content: Content, lang: str, kind: str) -> None:  # noqa: F811
    env = _env(content, lang)
    for seed in range(4):
        for ref in content.get().phrases:
            item = env.item(ref)
            ex = lx.make_choice(kind, env, item, random.Random(seed))
            assert ex is not None
            texts = [c["text"] for c in ex["public"]["choices"]]
            assert len(texts) == 4 and len({lx.norm(t) for t in texts}) == 4
            answer = next(c for c in ex["public"]["choices"] if c["id"] == ex["key"]["choice"])
            by_meaning = kind in ("listen_meaning", "text_meaning")
            assert answer["text"] == (env.meaning(item) if by_meaning else item.text(lang))
            # Same category first: with 4-6 phrases per category every distractor comes from it.
            shown = {(p["vi"] if (by_meaning and lang != "vi") else p["en" if by_meaning else lang]): p["category"] for p in PHRASES}
            assert {shown[t] for t in texts} == {item.category}
            # The target text is hidden where it is the thing to recognise.
            assert (ex["public"]["prompt"] is None) == kind.startswith("listen")
            assert "ref" not in ex["public"] and ex["public"]["audio"] == (kind != "meaning_pick")


def test_distractors_skip_items_with_the_same_text_or_meaning(tmp_path: Path) -> None:
    book = phrasebook()
    book["phrases"] += [
        {"id": "dup-text", "category": "greetings", "speaker": "both", "vi": "Chào bạn.", "en": "Hello.", "zh": "你好。", "zh_pinyin": "Nǐ hǎo.", "ko": "안녕.", "ko_rr": "Annyeong."},
        {"id": "dup-meaning", "category": "greetings", "speaker": "both", "vi": "Xin chào.", "en": "Hi.", "zh": "嗨。", "zh_pinyin": "Hāi.", "ko": "안녕.", "ko_rr": "Annyeong."},
    ]
    env = lx.Env(data=Content(write_content(tmp_path / "c", book=book)).get(), lang="en")
    item = env.item("g1")
    for seed in range(20):
        for kind in lx.CHOICE_KINDS:
            ex = lx.make_choice(kind, env, item, random.Random(seed))
            texts = [c["text"] for c in ex["public"]["choices"]]
            assert texts.count("Hello.") + texts.count("Xin chào.") == 1 and "Hi." not in texts and "Chào bạn." not in texts


def test_similar_length_is_preferred(content: Content) -> None:  # noqa: F811
    env = _env(content, "en")
    item = env.item("p4")  # the longest "pain" sentence; two other categories are much larger pools
    picked = lx.distractors(env, item, random.Random(1), lambda c: c.text("en"))
    assert {p.category for p in picked} == {"pain"} and len(picked) == 3
    # Too few in the category: topped up from the others, nearest in length first.
    lonely = Item(ref="solo", type="phrase", texts={"en": "Take it twice.", "vi": "Uống hai lần."}, category="solo")
    others = lx.distractors(env, lonely, random.Random(1), lambda c: c.text("en"))
    lengths = sorted(abs(len(p.text("en")) - len("Take it twice.")) for p in others)
    assert len(others) == 3 and lengths[-1] <= 6


def test_order_units_per_language(content: Content) -> None:  # noqa: F811
    data = content.get()
    en = lx.sentence_units(data.item("g5"), "en", data)
    assert [u["t"] for u in en] == ["I", "don't", "understand"]
    vi = lx.sentence_units(data.item("p4"), "vi", data)
    assert [u["t"] for u in vi] == ["Tôi", "bị", "sốt", "từ", "hôm", "qua"]
    zh = lx.sentence_units(data.item("p4"), "zh", data)
    assert [(u["t"], u["roman"]) for u in zh] == [("我", "wǒ"), ("从", "cóng"), ("昨天", "zuótiān"), ("开始", "kāishǐ"), ("发烧", "fāshāo")]
    ko = lx.sentence_units(data.item("m4"), "ko", data)
    assert [(u["t"], u["roman"]) for u in ko] == [("하루에", "harue"), ("두", "du"), ("번", "beon"), ("약을", "yageul"), ("드세요", "deuseyo")]
    # A Chinese sentence without pinyin (an own phrase) falls back to single characters.
    own = Item(ref="my:1", type="my", texts={"zh": "我头疼。", "vi": "Tôi đau đầu."})
    assert [u["t"] for u in lx.sentence_units(own, "zh", data)] == ["我", "头", "疼"]


@pytest.mark.parametrize("lang", LANGS)
def test_order_exercise_tiles_and_grading(content: Content, lang: str) -> None:  # noqa: F811
    env = _env(content, lang)
    made = 0
    for ref in content.get().phrases:
        ex = lx.make_order(env, env.item(ref), random.Random(5))
        units = env.units(env.item(ref))
        if len(units) < 3:
            assert ex is None  # nothing to arrange
            continue
        made += 1
        tiles = ex["public"]["tiles"]
        assert sorted(ex["key"]["order"]) == sorted(t["id"] for t in tiles)
        assert [t["id"] for t in tiles] != ex["key"]["order"]  # really shuffled
        assert ex["public"]["joiner"] == ("" if lang == "zh" else " ")
        if lang in ("vi", "en"):
            assert not any(t["text"][:1].isupper() and t["text"] != "I" for t in tiles if t["text"].lower() != "penicillin"), tiles
        if lang == "zh":
            assert all(t.get("roman") for t in tiles)
        good = lx.grade(ex, right_answer(ex))
        assert good["verdict"] == "correct" and good["score"] == 100
        bad = lx.grade(ex, wrong_answer(ex))
        assert bad["verdict"] == "wrong" and bad["score"] <= 50 and bad["detail"]["order"] == ex["key"]["order"]
        for broken in ({"order": ex["key"]["order"][:-1]}, {"order": ex["key"]["order"] + ["t0"]}, {"order": "t0"}, {}):
            with pytest.raises(ValueError, match="Thứ tự"):
                lx.grade(ex, broken)
    assert made >= 6


def test_order_accepts_any_tile_with_the_same_text(content: Content) -> None:  # noqa: F811
    env = _env(content, "en")
    item = Item(ref="x", type="phrase", texts={"en": "No no I am fine", "vi": "Không, tôi ổn."}, category="pain")
    ex = lx.make_order(env, item, random.Random(2))
    by_text: dict[str, list[str]] = {}
    for t in ex["public"]["tiles"]:
        by_text.setdefault(t["text"], []).append(t["id"])
    swapped = [by_text[w].pop() for w in ("no", "no", "I", "am", "fine")]
    assert lx.grade(ex, {"order": swapped})["correct"] is True


@pytest.mark.parametrize("lang", LANGS)
def test_fill_choose_and_type(content: Content, lang: str) -> None:  # noqa: F811
    env = _env(content, lang)
    item = env.item("p4")
    text = item.text(lang)
    for seed in range(6):
        choose = lx.make_fill(env, item, random.Random(seed), "choose")
        pub = choose["public"]
        answer = choose["key"]["answer"]
        assert pub["before"] + answer + pub["after"] == text and pub["mode"] == "choose" and pub["blank"]["chars"] == len(answer)
        options = [c["text"] for c in pub["choices"]]
        assert len(options) == len({lx.norm(o) for o in options}) >= 2
        sentence = {u["n"] for u in env.units(item)}
        right = next(c for c in pub["choices"] if c["id"] == choose["key"]["choice"])
        assert lx.norm(right["text"]) == lx.norm(answer)
        assert not any(lx.norm(o) in sentence for o in options if lx.norm(o) != lx.norm(answer))
        assert lx.grade(choose, right_answer(choose))["correct"] and not lx.grade(choose, wrong_answer(choose))["correct"]
        typed = lx.make_fill(env, item, random.Random(seed), "type")
        assert "choices" not in typed["public"] and typed["public"]["accepts"] == (["script", "roman"] if lang in ("zh", "ko") else ["script"])
        assert lx.grade(typed, {"text": typed["key"]["answer"].upper()}, zh=env.data.zh)["verdict"] == "correct"
        assert lx.grade(typed, {"text": ""})["verdict"] == "wrong"
    # "Hello." / "안녕하세요." are one unit: nothing to blank (vi "Xin chào.", zh 你 / 好 have two).
    assert (lx.make_fill(env, env.item("g1"), random.Random(1), "choose") is None) == (lang in ("en", "ko"))


def test_fill_type_near_and_romanised(content: Content) -> None:  # noqa: F811
    vi = lx.make_fill(_env(content, "vi"), content.get().item("p2"), random.Random(1), "type")
    assert vi["key"]["answer"] in ("đau", "đầu")
    near = lx.grade(vi, {"text": "dau"})
    # The tone mark is missing: "near" (half credit), and the item keeps its box (recorded as 65).
    assert near["verdict"] == "near" and near["score"] == 50 and near["detail"]["tokens"][0]["s"] == "near"
    assert near["outcomes"][0]["score"] == 65 and near["correct"] is False and lx.xp_for(vi, near) == 1
    plain = lx.make_dictation(_env(content, "vi"), content.get().item("p2"))
    all_near = lx.grade(plain, {"text": "toi bi dau dau"})
    assert all_near["verdict"] == "near" and all_near["score"] == 50 and all_near["outcomes"][0]["missed"] == ["Tôi", "bị", "đau", "đầu"]
    assert lx.grade(plain, {"text": "toi bi dau"})["verdict"] == "wrong"  # a word is missing
    zh_env = _env(content, "zh")
    zh = lx.make_fill(zh_env, zh_env.item("p4"), random.Random(1), "type")
    roman = zh["key"]["roman"]
    assert roman and lx.grade(zh, {"text": roman}, zh=zh_env.data.zh)["verdict"] == "correct"
    with pytest.raises(ValueError, match="quá dài"):
        lx.grade(zh, {"text": "x" * 500})
    with pytest.raises(ValueError, match="chữ"):
        lx.grade(zh, {"text": 5})


def test_word_fill_uses_a_phrase_the_word_occurs_in(content: Content) -> None:  # noqa: F811
    env = _env(content, "en")
    ex = lx.make_word_fill(env, env.item("w:fever"), random.Random(1), "choose")
    pub = ex["public"]
    assert pub["before"] == "I have had a " and pub["after"] == " since yesterday." and ex["refs"] == ["w:fever"]
    assert pub["context"] == {"type": "phrase", "ref": "p4"} and pub["hint"] == {"text": "sốt", "lang": "vi"}
    assert {c["text"] for c in pub["choices"]} <= {w["en"] for w in WORDS}
    assert lx.grade(ex, right_answer(ex))["correct"]
    # Korean 두통 is not in the example phrase: no fill for that word, another kind is used instead.
    ko = _env(content, "ko")
    assert lx.make_word_fill(ko, ko.item("w:head"), random.Random(1), "choose") is None
    assert lx.first_possible(ko, ko.item("w:head"), random.Random(1), ("fill_choose",)) is not None


@pytest.mark.parametrize("lang", LANGS)
def test_dictation_and_match_grading(content: Content, lang: str) -> None:  # noqa: F811
    env = _env(content, lang)
    item = env.item("p3")
    dictation = lx.make_dictation(env, item)
    assert dictation["public"]["audio"] is True and "text" not in dictation["public"] and "prompt" not in dictation["public"]
    assert lx.grade(dictation, {"text": item.text(lang)}, zh=env.data.zh)["verdict"] == "correct"
    half = lx.grade(dictation, {"text": ""})
    assert half["verdict"] == "wrong" and half["outcomes"] == [{"ref": "p3", "score": 0, "missed": []}]
    match = lx.make_match(env, [env.item(r) for r in ("p1", "p2", "p3", "p4", "m1", "m2")], random.Random(4))
    assert len(match["public"]["left"]) == len(match["public"]["right"]) == 5 and len(match["refs"]) == 5
    assert [x["id"] for x in match["public"]["left"]] == ["l0", "l1", "l2", "l3", "l4"]
    full = lx.grade(match, right_answer(match))
    assert full["correct"] and [o["score"] for o in full["outcomes"]] == [100] * 5 and lx.xp_for(match, full) == 6
    part = lx.grade(match, wrong_answer(match))
    assert part["score"] == 0 and not part["correct"]
    pairs = right_answer(match)["pairs"]
    some = lx.grade(match, {"pairs": pairs[:3]})
    assert some["score"] == 60 and some["detail"]["right"] == 3 and lx.xp_for(match, some) == 3
    for broken in ({"pairs": [pairs[0], pairs[0]]}, {"pairs": [["l0", "zz"]]}, {"pairs": [["l0"]]}, {"pairs": "x"}):
        with pytest.raises(ValueError):
            lx.grade(match, broken)
    assert lx.make_match(env, [env.item("p1"), env.item("p2")], random.Random(1)) is None  # fewer than three


def test_capabilities_and_skips_change_the_kinds(content: Content) -> None:  # noqa: F811
    refs = content.get().lesson("l-pain")["phrases"]
    silent = lx.build_lesson(_env(content, "en", tts=False, asr=False), refs, random.Random(1))
    assert not any(ex["kind"] in ("listen_meaning", "listen_text", "dictation", "speak") for ex in silent)
    assert all(ex["public"]["audio"] is False for ex in silent) and any(ex["kind"] == "order" for ex in silent)
    no_typing = lx.build_lesson(_env(content, "en", skip=frozenset({"type", "speak"})), refs, random.Random(1))
    assert not any(ex["kind"] in ("dictation", "speak") or ex["mode"] == "type" for ex in no_typing)
    assert lx.make_speak(_env(content, "en", asr=False), content.get().item("p1")) is None


def test_choice_grading_and_credit_rules(content: Content) -> None:  # noqa: F811
    env = _env(content, "en")
    ex = lx.number([lx.make_choice("meaning_pick", env, env.item("p1"), random.Random(1))])[0]
    with pytest.raises(ValueError, match="Lựa chọn"):
        lx.grade(ex, {"choice": "c9"})
    with pytest.raises(ValueError, match="JSON"):
        lx.grade(ex, "c1")
    wrong = lx.grade(ex, wrong_answer(ex))
    assert lx.note_answer(ex, wrong) == {"first_try": True, "counted": True}
    right = lx.grade(ex, right_answer(ex))
    assert lx.note_answer(ex, right) == {"first_try": False, "counted": False}  # a retry does not count
    assert ex["state"]["credit"] == 0.0 and ex["state"]["verdict"] == "wrong" and ex["state"]["tries"] == 2
    assert [lx.credit_for("speak", s, "") for s in (90, 70, 45, 10)] == [1.0, 0.8, 0.5, 0.0]
    assert lx.credit_for("dictation", 70, "near") == 0.5 and lx.credit_for("match", 60, "wrong") == 0.6
    assert [lx.lesson_stars(p) for p in (100, 95, 94, 80, 79, 60, 59)] == [3, 3, 2, 2, 1, 1, 0]
    assert lx.skills_of("dictation") == ("listen", "write") and lx.skills_of("fill", "type") == ("write",)
    assert lx.is_production("fill", "type") and not lx.is_production("fill", "choose") and not lx.is_production("match")
    spoken = lx.number([lx.make_speak(env, env.item("p1"))])[0]
    for score in (50, 90, 70):
        lx.note_answer(spoken, lx.grade_spoken(spoken, {"score": score, "tokens": []}))
    assert spoken["state"]["best"] == 90 and spoken["state"]["credit"] == 1.0  # the best attempt counts


def test_review_gets_harder_with_the_box_and_mixed_limits_speaking(content: Content) -> None:  # noqa: F811
    refs = list(content.get().phrases)
    weak = lx.build_review(_env(content, "en", state={r: {"box": 0} for r in refs}), refs, random.Random(1))
    strong = lx.build_review(_env(content, "en", state={r: {"box": 4} for r in refs}), refs, random.Random(1))
    assert len(weak) == len(strong) == len(refs)
    assert all(not lx.is_production(ex["kind"], ex["mode"]) for ex in weak)
    assert sum(lx.is_production(ex["kind"], ex["mode"]) for ex in strong) >= len(refs) - 2
    mixed = lx.build_mixed(_env(content, "en"), refs, random.Random(1))
    assert sum(ex["kind"] == "speak" for ex in mixed) <= 2 and sum(ex["kind"] == "match" for ex in mixed) == 1
    assert not any(ex["kind"] == "card" for ex in mixed) and len({ex["kind"] for ex in mixed}) >= 5


def test_vocab_session_and_roleplay(content: Content) -> None:  # noqa: F811
    env = _env(content, "en")
    exercises = lx.build_vocab(env, content.get().topic_words("body"), random.Random(2))
    kinds = [ex["kind"] for ex in exercises]
    assert kinds.count("card") == 4 and "match" in kinds and all(ex["refs"][0].startswith("w:") for ex in exercises)
    assert any(ex["kind"] == "fill" and ex["public"].get("context") for ex in exercises)
    turns = content.get().dialogues[0]["turns"]
    staff = lx.build_roleplay(env, turns, "staff", random.Random(1))
    assert [ex["kind"] for ex in staff] == ["speak", "line", "speak", "line", "speak"]
    assert staff[1]["public"]["speaker"] == "patient" and staff[1]["public"]["autoplay"] is True and staff[1]["record"] is False
    assert staff[0]["public"]["text"] == "Where does it hurt?" and [ex["public"]["turn"] for ex in staff] == [0, 1, 2, 3, 4]
    hidden = lx.build_roleplay(env, turns, "patient", random.Random(1), reveal="meaning")
    mine = [ex for ex in hidden if ex["kind"] == "speak"]
    assert len(mine) == 2 and all(ex["public"]["text"] is None and ex["public"]["prompt"]["text"] for ex in mine)
    # No recogniser: an own turn becomes "pick what to say".
    quiet = lx.build_roleplay(_env(content, "en", asr=False), turns, "patient", random.Random(1))
    assert [ex["kind"] for ex in quiet] == ["line", "meaning_pick", "line", "meaning_pick", "line"]


def test_placement_proposes_where_to_start(content: Content) -> None:  # noqa: F811
    lessons = content.get().path_lessons()
    assert lx.placement_checkpoints(list(range(12))) == [0, 3, 6, 8, 11] and lx.placement_checkpoints([1, 2]) == [0, 1]

    def run(correct: set[int]) -> dict:
        exercises = lx.number(lx.build_placement(_env(content, "en"), lessons, random.Random(1)))
        assert len(exercises) == 6 and all(ex["record"] is False for ex in exercises)
        for ex in exercises:
            body = right_answer(ex) if ex["checkpoint"] in correct else wrong_answer(ex)
            lx.note_answer(ex, lx.grade(ex, body))
        return lx.placement_result(exercises, lessons)

    assert run(set())["lesson_id"] == "l-greet" and run(set())["skipped"] == 0
    assert run({0})["lesson_id"] == "l-pain" and run({0})["known_lessons"] == ["l-greet"]
    assert run({0, 2})["lesson_id"] == "l-pain"  # a mistake stops the walk even if a later one is right
    top = run({0, 1, 2})
    assert top["lesson_id"] == "l-med" and top["all_known"] is True and top["skipped"] == 2 and "«Thuốc»" in top["message_vi"]


def test_placement_on_a_long_path_goes_unit_by_unit(tmp_path: Path) -> None:
    book = phrasebook()
    split = {"a": ["g1", "g2", "g3"], "b": ["g4", "g5", "g6"], "c": ["p1", "p2"], "d": ["p3", "p4"], "e": ["m1", "m2"], "f": ["m3", "m4"]}
    book["lessons"] = [{"id": k, "vi": f"Bài {k}", "en": k, "phrases": v} for k, v in split.items()]
    book["units"] = [{"id": "U1", "vi": "Một", "lessons": ["a", "b"]}, {"id": "U2", "vi": "Hai", "lessons": ["c", "d"]},
                     {"id": "U3", "vi": "Ba", "lessons": ["e"]}, {"id": "U4", "vi": "Bốn", "lessons": ["f"]}]
    content = Content(write_content(tmp_path / "p", book=book))  # noqa: F811
    data = content.get()
    lessons = data.path_lessons()
    blocks = lx.placement_blocks(data.units, lessons)
    assert blocks == [[0, 1], [2, 3], [4], [5]]
    assert lx.placement_blocks(data.units[:2], lessons) == [[i] for i in range(6)]  # too few units: lesson by lesson

    def run(correct: set[int]) -> dict:
        exercises = lx.number(lx.build_placement(_env(content, "en"), lessons, random.Random(2), blocks))
        assert [ex["checkpoint"] for ex in exercises] == [0, 0, 1, 1, 2, 2, 3, 3]
        # A unit is sampled from its first and its last lesson.
        assert exercises[0]["refs"][0] in split["a"] and exercises[1]["refs"][0] in split["b"]
        for ex in exercises:
            lx.note_answer(ex, lx.grade(ex, right_answer(ex) if ex["checkpoint"] in correct else wrong_answer(ex)))
        return lx.placement_result(exercises, lessons, blocks)

    assert run(set())["lesson_id"] == "a"
    one = run({0})
    assert (one["lesson_id"], one["unit_id"], one["skipped"], one["known_lessons"], one["checked_lessons"]) == ("c", "U2", 2, ["a", "b"], ["a", "c", "e", "f"])
    assert run({0, 2, 3})["lesson_id"] == "c"  # the mistake in unit 2 stops the walk
    assert run({0, 1})["lesson_id"] == "e"
    top = run({0, 1, 2, 3})
    assert top["lesson_id"] == "f" and top["all_known"] is True and top["known_lessons"] == list(split)


def test_tally_counts_skips_and_ungraded_cards(content: Content) -> None:  # noqa: F811
    env = _env(content, "en")
    exercises = lx.number([lx.make_card(env, env.item("p1")), *(lx.make_choice("meaning_pick", env, env.item(r), random.Random(1)) for r in ("p1", "p2", "p3", "p4"))])
    assert lx.tally(exercises)["remaining"] == ["e1", "e2", "e3", "e4", "e5"]
    lx.note_answer(exercises[0], lx.grade(exercises[0], {}))
    lx.note_answer(exercises[1], lx.grade(exercises[1], right_answer(exercises[1])))
    lx.note_answer(exercises[2], lx.grade(exercises[2], wrong_answer(exercises[2])))
    exercises[3]["state"]["skipped"] = True
    t = lx.tally(exercises)
    assert (t["graded"], t["answered"], t["skipped"], t["seen"], t["correct"], t["pct"]) == (4, 2, 1, 1, 1, 25)
    assert t["completed"] is False and t["remaining"] == ["e5"] and t["stars"] == 0
    lx.note_answer(exercises[4], lx.grade(exercises[4], right_answer(exercises[4])))
    done = lx.tally(exercises)
    assert done["completed"] is True and done["perfect"] is False and done["pct"] == 50


# ------------------------------------------------------------------ homonyms, linked phrases, shared phrases
def _homonym_content(tmp_path: Path) -> Content:
    book = phrasebook()
    book["phrases"].append({
        "id": "n1", "category": "medicine", "speaker": "staff", "vi": "Uống trong năm ngày.", "en": "Take it for five days.",
        "zh": "吃五天。", "zh_pinyin": "Chī wǔ tiān.", "ko": "오 일 동안 드세요.", "ko_rr": "O il dongan deuseyo.",
    })
    path = write_content(tmp_path / "h", book=book)
    extra = vocab()
    extra["topics"].append({"id": "numbers", "vi": "Số và thời gian", "en": "Numbers and time"})
    extra["words"] += [
        {"id": "five", "topic": "numbers", "vi": "năm", "en": "five", "zh": "五", "zh_pinyin": "wǔ", "ko": "오", "ko_rr": "o", "phrases": ["n1"]},
        {"id": "year", "topic": "numbers", "vi": "năm", "en": "year", "zh": "年", "zh_pinyin": "nián", "ko": "년", "ko_rr": "nyeon", "phrases": ["n1"]},
        {"id": "age", "topic": "numbers", "vi": "tuổi (năm)", "en": "age", "zh": "岁", "zh_pinyin": "suì", "ko": "살", "ko_rr": "sal", "phrases": []},
        {"id": "two", "topic": "numbers", "vi": "hai", "en": "two", "zh": "二", "zh_pinyin": "èr", "ko": "이", "ko_rr": "i", "phrases": []},
        {"id": "tooth", "topic": "numbers", "vi": "răng", "en": "tooth", "zh": "牙", "zh_pinyin": "yá", "ko": "이", "ko_rr": "i", "phrases": []},
    ]
    extra["homonyms"] = [
        {"lang": "vi", "text": "năm", "ids": ["five", "year", "age"]},  # "age" is declared although its text differs
        {"lang": "ko", "text": "이", "ids": ["two", "tooth"]},
        {"lang": "xx", "text": "?", "ids": ["five", "two"]}, {"lang": "vi", "text": "?", "ids": ["five", "ghost"]}, "junk",
    ]
    (path.parent / "vocab.json").write_text(json.dumps(extra, ensure_ascii=False), encoding="utf-8")
    return Content(path)


def test_homonyms_are_never_offered_as_different_answers(tmp_path: Path) -> None:
    content = _homonym_content(tmp_path)  # noqa: F811
    data = content.get()
    assert data.homonym_partners("w:five") == {"w:year", "w:age"} and data.homonym_partners("w:five", ("ko",)) == set()
    assert data.homonym_partners("w:two") == {"w:tooth"} and data.homonym_partners("w:head") == set() and data.warnings == []
    sets = [{"w:five", "w:year", "w:age"}, {"w:two", "w:tooth"}]
    for lang in LANGS:
        env = _env(content, lang)
        for ref in ("w:five", "w:year", "w:age", "w:two", "w:tooth"):
            item = env.item(ref)
            twins = [env.item(t) for t in data.homonym_partners(ref)]
            for seed in range(12):
                for kind in lx.CHOICE_KINDS:
                    ex = lx.make_choice(kind, env, item, random.Random(seed))
                    shown = {c["text"] for c in ex["public"]["choices"]}
                    assert len(shown) == 4
                    assert not ({t.text(lang) for t in twins} & shown) - {item.text(lang)}, (lang, ref, kind, shown)
                    assert not ({env.meaning(t) for t in twins} & shown) - {env.meaning(item)}, (lang, ref, kind, shown)
                order = random.Random(seed).sample(data.word_refs(), k=len(data.word_refs()))
                match = lx.make_match(env, [env.item(r) for r in order], random.Random(seed), n=9)
                assert all(len(group & set(match["refs"])) <= 1 for group in sets), (lang, match["refs"])


def test_either_homonym_is_accepted_when_typed_or_said(tmp_path: Path) -> None:
    content = _homonym_content(tmp_path)  # noqa: F811
    env = _env(content, "en")
    five = env.item("w:five")
    assert env.alternatives(five) == [{"ref": "w:age", "text": "age", "roman": ""}, {"ref": "w:year", "text": "year", "roman": ""}]
    assert env.alternatives(env.item("w:two")) == []  # 이 is a Korean homonym: no ambiguity for a learner of English
    speak = lx.make_speak(env, five)
    assert [a["text"] for a in speak["key"]["alt"]] == ["age", "year"] and [a["text"] for a in speak["solution"]["also"]] == ["age", "year"]
    fill = lx.make_word_fill(env, five, random.Random(1), "type")
    assert (fill["public"]["before"], fill["public"]["after"], fill["public"]["hint"]) == ("Take it for ", " days.", {"text": "năm", "lang": "vi"})
    right = lx.grade(fill, {"text": "Five"})
    assert right["verdict"] == "correct" and "accepted_as" not in right["detail"]
    other = lx.grade(fill, {"text": "year"})
    assert other["verdict"] == "correct" and other["detail"]["accepted_as"] == "year" and other["detail"]["answer"] == "year"
    assert lx.grade(fill, {"text": "month"})["verdict"] == "wrong"
    # What is heard is one word: dictation does not take the other homonym.
    dictation = lx.make_dictation(env, five)
    assert "alt" not in dictation["key"] and lx.grade(dictation, {"text": "year"})["verdict"] == "wrong"
    # Korean 이: the same text either way, so the spoken or typed answer already matches both.
    ko = _env(content, "ko")
    assert lx.grade(lx.make_dictation(ko, ko.item("w:two")), {"text": ko.item("w:tooth").text("ko")})["verdict"] == "correct"


def test_a_linked_phrase_is_used_only_if_it_contains_the_word_in_the_target_language(tmp_path: Path) -> None:
    content = _homonym_content(tmp_path)  # noqa: F811
    en, vi = _env(content, "en"), _env(content, "vi")
    year = en.item("w:year")
    assert year.examples == ("n1",) and lx.make_word_fill(en, year, random.Random(1), "choose") is None  # "year" is not in the English line
    made = lx.make_word_fill(vi, vi.item("w:year"), random.Random(1), "choose")
    assert (made["public"]["before"], made["public"]["after"]) == ("Uống trong ", " ngày.")
    assert lx.find_word("I hear you.", "ear", "en") == -1 and lx.find_word("My ear hurts.", "Ear", "en") == 3
    assert lx.find_word("I am fine.", "i", "en") == 0 and lx.find_word("Tôi bị đau đầu.", "đau đầu", "vi") == 7
    assert lx.find_word("Tôi năm mươi tuổi.", "nă", "vi") == -1 and lx.find_word("머리가 아파요.", "머리", "ko") == 0
    assert lx.find_word("我头疼。", "头疼", "zh") == 1 and lx.find_word("anything", "", "en") == -1


def test_a_phrase_may_belong_to_two_lessons(tmp_path: Path) -> None:
    book = phrasebook()
    book["lessons"][1]["phrases"] += ["g6", "g6"]  # also taught in the first lesson (and listed twice by mistake)
    content = Content(write_content(tmp_path / "s", book=book))  # noqa: F811
    data = content.get()
    assert data.lesson("l-pain")["phrases"] == ["p1", "p2", "p3", "p4", "g6", "g6"]
    fresh = lx.build_lesson(_env(content, "en"), data.lesson("l-pain")["phrases"], random.Random(1))
    assert sum(ex["kind"] == "card" for ex in fresh) == 5  # once per phrase
    # After the first lesson the shared phrase is known: no card, no recognition step for it.
    known = {"g6": {"box": 2}}
    later = lx.build_lesson(_env(content, "en", state=known), data.lesson("l-pain")["phrases"], random.Random(1))
    by_ref: dict[str, list[str]] = {}
    for ex in later:
        if ex["kind"] != "match":
            by_ref.setdefault(ex["refs"][0], []).append(ex["kind"])
    assert "card" not in by_ref["g6"] and len(by_ref["g6"]) == len(by_ref["p1"]) - 2 and by_ref["p1"][0] == "card"
    mixed = lx.build_mixed(_env(content, "en"), ["g6", "p1", "g6", "p2"], random.Random(1))
    assert sorted(ex["refs"][0] for ex in mixed) == ["g6", "p1", "p2"]


def test_role_play_when_the_patient_speaks_first(content: Content) -> None:  # noqa: F811
    turns = [{"speaker": "patient", "phrase_id": "p2"}, {"speaker": "staff", "phrase_id": "p1"}, {"speaker": "patient", "phrase_id": "p3"}]
    env = _env(content, "en")
    as_patient = lx.build_roleplay(env, turns, "patient", random.Random(1))
    assert [(ex["kind"], ex["public"]["speaker"], ex["public"]["turn"]) for ex in as_patient] == [("speak", "patient", 0), ("line", "staff", 1), ("speak", "patient", 2)]
    as_staff = lx.build_roleplay(env, turns, "staff", random.Random(1))
    assert [(ex["kind"], ex["public"]["speaker"]) for ex in as_staff] == [("line", "patient"), ("speak", "staff"), ("line", "patient")]
    assert as_staff[0]["public"]["autoplay"] is True and as_staff[0]["public"]["text"] == "I have a headache."


def test_pace_numbers_always_agree() -> None:
    from src.web.learn_adapter import PACE_BAND, pace_feedback

    for attempt, reference in [(1.125, 1.2), (2.004, 1.996), (0.8, 2.5), (3.333, 1.111), (1.0, 3.0), (2.675, 2.665)]:
        pace = pace_feedback(attempt, reference)
        assert pace["attempt_s"] == round(attempt, 2) and pace["reference_s"] == round(reference, 2)
        assert pace["ratio"] == round(pace["attempt_s"] / pace["reference_s"], 2)
        want = "slower" if pace["ratio"] > PACE_BAND[1] else "faster" if pace["ratio"] < PACE_BAND[0] else "similar"
        assert pace["label"] == want and "giây" in pace["hint"]
    assert pace_feedback(1.125, 1.2)["ratio"] == 0.93 and pace_feedback(1.125, 1.2) == pace_feedback(1.125, 1.2)
    none = pace_feedback(2.0, None, simulated=True)
    assert none == {"attempt_s": 2.0, "reference_s": None, "ratio": None, "label": None, "hint": "", "simulated": True}
    assert pace_feedback(None, 2.0)["label"] is None
