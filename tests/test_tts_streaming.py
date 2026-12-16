"""Clause splitting for earlier first audio (English Piper on the board)."""

from __future__ import annotations

from src.pipeline.tts_engine import split_for_streaming


def test_long_sentence_splits_at_clauses():
    text = "You go straight down the hall, turn left, and the ultrasound room is on the first floor."
    pieces = split_for_streaming(text)
    assert len(pieces) >= 2
    assert " ".join(pieces) == text


def test_short_fragments_are_merged():
    assert split_for_streaming("Okay, thank you.") == ["Okay, thank you."]
    pieces = split_for_streaming("Yes, I'm allergic to penicillin. I get a rash.")
    assert all(len(p.split()) >= 4 for p in pieces[:-1])
    assert " ".join(pieces) == "Yes, I'm allergic to penicillin. I get a rash."


def test_no_punctuation_keeps_one_piece():
    assert split_for_streaming("Where do I go for the ultrasound") == ["Where do I go for the ultrasound"]


def test_app_pieces_start_small_then_grow():
    """What the app's Piper voices get: a short first piece, later pieces up to 1.5x what is queued."""
    from src.pipeline.tts_engine import streaming_pieces

    text = "You go straight down the hall, turn left, and the ultrasound room is on the first floor."
    pieces = streaming_pieces(text)
    assert pieces == ["You go straight down the hall,", "turn left, and the ultrasound room is on the first floor."]
    assert " ".join(pieces) == text
    many = "One two three four, five six, seven eight nine ten, eleven twelve, thirteen fourteen fifteen sixteen."
    pieces = streaming_pieces(many)
    assert pieces[0] == "One two three four," and " ".join(pieces) == many
    sizes = [len(p.split()) for p in pieces]
    assert all(size <= max(4, 1.5 * sum(sizes[:i])) + 4 for i, size in enumerate(sizes) if i)  # growth is bounded
    assert streaming_pieces("Yes. No.") == ["Yes. No."]  # too short to split
    assert streaming_pieces("Uống hai viên sau ăn, ngày ba lần, trong năm ngày.", first_words=4)[0] == "Uống hai viên sau ăn,"
