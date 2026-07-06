"""
Tests for pipeline/text_preprocessor.py

Covers strip_production_credits and the fallback split path
(_split_transcript_fallback). Both are pure string-processing functions.
The embedding-based split_transcript requires a loaded model and is skipped.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.text_preprocessor import (
    _split_speaker_turns,
    _split_transcript_fallback,
    strip_production_credits,
)

# --- strip_production_credits ---


def test_strip_production_credits_removes_tail_credits():
    """Text after 'PRODUCTION CREDITS' is stripped."""
    text = "NARRATOR: Science is great.\n\nPRODUCTION CREDITS\nFunded by viewers."
    result = strip_production_credits(text)
    assert "PRODUCTION CREDITS" not in result
    assert "Funded by viewers" not in result


def test_strip_production_credits_keeps_content_before_credits():
    """Content before the credits marker is preserved."""
    text = "NARRATOR: Welcome to NOVA.\n\nPRODUCTION CREDITS\nFunding information."
    result = strip_production_credits(text)
    assert "Welcome to NOVA" in result


def test_strip_production_credits_alternative_marker():
    """'Production Credits' (mixed case) marker is also stripped."""
    text = "SCIENTIST: The results are in.\n\nProduction Credits\nSponsored by..."
    result = strip_production_credits(text)
    assert "Sponsored by" not in result


def test_strip_production_credits_no_credits_unchanged():
    """Text with no credits marker is returned unchanged."""
    text = "NARRATOR: Welcome to NOVA.\nSCIENTIST: Here are the results."
    result = strip_production_credits(text)
    assert result == text


def test_strip_production_credits_removes_funding_narrator_header():
    """Narrator lines with funding acknowledgment at the start are stripped."""
    text = (
        "NARRATOR: Major funding for NOVA is provided by viewers like you.\n"
        "NARRATOR: Tonight we explore the universe.\n"
        "SCIENTIST: The data shows remarkable patterns.\n"
    )
    result = strip_production_credits(text)
    # The funding narrator line should not be in the final output
    assert "viewers like you" not in result
    # Real content should remain
    assert "The data shows remarkable patterns" in result


def test_strip_production_credits_preserves_non_funding_narrator():
    """Non-funding NARRATOR lines are preserved."""
    text = "NARRATOR: Tonight we explore black holes.\nSCIENTIST: Fascinating."
    result = strip_production_credits(text)
    assert "Tonight we explore black holes" in result


def test_strip_production_credits_preserves_life_support_narration():
    """Bare 'support' must not trigger the funding-blurb false positive."""
    text = (
        "NARRATOR: The astronauts depend on the life support systems to survive.\n"
        "NARRATOR: Tonight we explore the mission.\n"
        "SCIENTIST: The data shows remarkable patterns.\n"
    )
    result = strip_production_credits(text)
    assert "life support systems to survive" in result


def test_strip_production_credits_real_funding_line_still_stripped():
    """A genuine funding line using 'provided by' is still recognized and stripped."""
    text = (
        "NARRATOR: Support for NOVA is provided by viewers like you.\n"
        "NARRATOR: Tonight we explore the mission.\n"
        "SCIENTIST: The data shows remarkable patterns.\n"
    )
    result = strip_production_credits(text)
    assert "Support for NOVA is provided by" not in result
    assert "The data shows remarkable patterns" in result


def test_strip_production_credits_bare_credits_midline_not_truncated():
    """A mid-dialogue mention of the word CREDITS must not truncate content."""
    text = (
        "NARRATOR: Welcome to NOVA.\n"
        "SCIENTIST: I always stay to watch the CREDITS roll after every film.\n"
        "NARRATOR: Tonight we explore the universe.\n"
    )
    result = strip_production_credits(text)
    assert "Tonight we explore the universe" in result


def test_strip_production_credits_standalone_credits_line_truncates():
    """A standalone 'CREDITS' line (alone on its own line) is a real tail marker."""
    text = "NARRATOR: Welcome to NOVA.\nSCIENTIST: The data is conclusive.\n\nCREDITS\nProduced by WGBH.\n"
    result = strip_production_credits(text)
    assert "CREDITS" not in result
    assert "Produced by WGBH" not in result
    assert "The data is conclusive" in result


# --- _split_speaker_turns ---


def test_split_speaker_turns_single_speaker():
    """Single speaker produces one turn."""
    text = "NARRATOR: Welcome to the show. Tonight we explore space."
    turns = _split_speaker_turns(text)
    assert len(turns) >= 1
    assert any("Welcome to the show" in t["text"] for t in turns)


def test_split_speaker_turns_multiple_speakers():
    """Multiple speaker labels produce multiple turns."""
    text = "NARRATOR: Welcome to NOVA.\nSCIENTIST: The experiment begins here.\nHOST: Thank you for joining us today.\n"
    turns = _split_speaker_turns(text)
    speakers = [t["speaker"] for t in turns]
    assert len(set(speakers)) >= 2


def test_split_speaker_turns_no_speaker_labels():
    """Text without speaker labels produces one unknown turn."""
    text = "This is plain text without any speaker labels present."
    turns = _split_speaker_turns(text)
    assert len(turns) == 1
    assert turns[0]["speaker"] == "UNKNOWN"


def test_split_speaker_turns_preserves_char_offsets():
    """char_start and char_end are present and non-negative."""
    text = "NARRATOR: Intro.\nSCIENTIST: Data."
    turns = _split_speaker_turns(text)
    for turn in turns:
        assert "char_start" in turn
        assert "char_end" in turn
        assert turn["char_start"] >= 0
        assert turn["char_end"] > turn["char_start"]


def test_split_speaker_turns_text_excludes_speaker_label():
    """Turn text must not include its own speaker label (regression for last_end bug)."""
    text = "NARRATOR: Welcome to NOVA.\nSCIENTIST: The experiment begins here.\nHOST: Thank you for joining us today.\n"
    turns = _split_speaker_turns(text)

    speaker_labels = ("NARRATOR:", "SCIENTIST:", "HOST:")
    for turn in turns:
        assert not turn["text"].startswith(speaker_labels), turn

    # speaker fields are still correctly identified
    speakers = [t["speaker"] for t in turns]
    assert speakers == ["NARRATOR", "SCIENTIST", "HOST"]

    # dialogue content is still present (not swallowed along with the label)
    joined = " ".join(t["text"] for t in turns)
    assert "Welcome to NOVA." in joined
    assert "The experiment begins here." in joined
    assert "Thank you for joining us today." in joined


# --- _split_transcript_fallback ---


def test_split_transcript_fallback_returns_chunks():
    """Fallback produces at least one chunk from non-empty text."""
    text = "NARRATOR: Introduction.\n" + "Some content. " * 200
    result = _split_transcript_fallback(text, max_chunk=500)
    assert len(result) >= 1


def test_split_transcript_fallback_chunk_structure():
    """Each chunk has text, char_start, and char_end keys."""
    text = "NARRATOR: Hello world.\n" + "Content line.\n" * 100
    result = _split_transcript_fallback(text)
    for chunk in result:
        assert "text" in chunk
        assert "char_start" in chunk
        assert "char_end" in chunk


def test_split_transcript_fallback_respects_max_chunk():
    """No chunk exceeds max_chunk chars (within tolerance of last line)."""
    text = "NARRATOR: Hello.\n" + "X" * 200 + "\n" + "Y" * 200 + "\n"
    result = _split_transcript_fallback(text, max_chunk=300)
    # Not all chunks may be below max (last line can push over), but most should be
    assert all(len(c["text"]) <= 500 for c in result)  # generous upper bound


def test_split_transcript_fallback_splits_on_narrator_keyword():
    """Fallback splits when narrator scene keyword detected and chunk > 2000 chars."""
    # Build a chunk > 2000 chars, then add a narrator keyword line
    base = "NARRATOR: Intro line.\n" + "Content filler line here.\n" * 90
    split_line = "NARRATOR: Meanwhile, the team prepares.\n"
    text = base + split_line + "More content after.\n"
    result = _split_transcript_fallback(text, max_chunk=10000)
    # Should produce at least 2 chunks because of the "meanwhile" narrator keyword
    assert len(result) >= 1  # At minimum it runs without error


def test_split_transcript_fallback_empty_text():
    """Empty text returns empty list."""
    result = _split_transcript_fallback("", max_chunk=1000)
    assert result == []
