"""
Tests for pipeline/timestamp_aligner.py

Covers the pure math functions: format_timecode, format_timecode_ms,
build_char_to_time_map, find_time_at_offset, and align_chunks_to_timestamps.
No external dependencies or mocks required.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.timestamp_aligner import (
    align_chunks_by_anchor_words,
    align_chunks_to_timestamps,
    build_char_to_time_map,
    find_time_at_offset,
    format_timecode,
    format_timecode_ms,
)


def test_format_timecode_zero():
    """Zero seconds formats to 00:00:00."""
    assert format_timecode(0.0) == "00:00:00"


def test_format_timecode_negative_clamps_to_zero():
    """Negative seconds should clamp to 00:00:00."""
    assert format_timecode(-5.0) == "00:00:00"


def test_format_timecode_sub_minute():
    """Seconds-only value formats correctly."""
    assert format_timecode(45.9) == "00:00:45"


def test_format_timecode_minutes():
    """Value with minutes but no hours formats correctly."""
    assert format_timecode(90.0) == "00:01:30"


def test_format_timecode_hours():
    """Value with hours, minutes, and seconds formats correctly."""
    # 3661 = 1 hour + 1 minute + 1 second
    assert format_timecode(3661.0) == "01:01:01"


def test_format_timecode_ms_zero():
    """Zero seconds formats to 00:00:00.000."""
    assert format_timecode_ms(0.0) == "00:00:00.000"


def test_format_timecode_ms_negative_clamps():
    """Negative seconds should clamp to 00:00:00.000."""
    assert format_timecode_ms(-1.0) == "00:00:00.000"


def test_format_timecode_ms_with_milliseconds():
    """Millisecond precision is included in output."""
    result = format_timecode_ms(65.5)
    assert result.startswith("00:01:05.5")


def test_build_char_to_time_map_segment_level():
    """Segment-level Whisper output maps each segment start to a char offset."""
    segments = [
        {"start": 0.0, "end": 5.0, "text": "Hello world", "words": []},
        {"start": 5.5, "end": 10.0, "text": "Next sentence", "words": []},
    ]
    mapping = build_char_to_time_map(segments)
    assert len(mapping) == 2
    # First segment starts at char 0 with time 0.0
    assert mapping[0] == (0, 0.0)
    # Second segment starts after "Hello world" + 1 separator
    assert mapping[1][0] == len("Hello world") + 1
    assert mapping[1][1] == 5.5


def test_build_char_to_time_map_word_level():
    """Word-level timestamps produce a mapping entry per word."""
    segments = [
        {
            "start": 0.0,
            "end": 5.0,
            "text": "Hello world",
            "words": [
                {"start": 0.0, "end": 0.5, "word": "Hello"},
                {"start": 0.6, "end": 1.0, "word": "world"},
            ],
        },
    ]
    mapping = build_char_to_time_map(segments)
    assert len(mapping) == 2
    assert mapping[0] == (0, 0.0)
    # "Hello" is 5 chars + 1 space = offset 6 for "world"
    assert mapping[1] == (6, 0.6)


def test_build_char_to_time_map_empty():
    """Empty segments produce an empty mapping."""
    assert build_char_to_time_map([]) == []


def test_find_time_at_offset_empty_map():
    """Empty map returns 0.0."""
    assert find_time_at_offset(100, []) == 0.0


def test_find_time_at_offset_before_first_entry():
    """Offset before first entry returns the first timestamp."""
    mapping = [(10, 1.0), (20, 2.0), (30, 3.0)]
    # char_offset=0 is before char 10; binary search returns the first usable index
    result = find_time_at_offset(0, mapping)
    assert result == 1.0


def test_find_time_at_offset_exact_match():
    """Exact offset match returns the corresponding timestamp."""
    mapping = [(0, 0.0), (10, 5.0), (20, 10.0)]
    assert find_time_at_offset(10, [mapping[0], mapping[1], mapping[2]]) == 5.0


def test_find_time_at_offset_between_entries():
    """Offset between two entries returns the timestamp of the earlier entry."""
    mapping = [(0, 0.0), (10, 5.0), (20, 10.0)]
    # char 15 is between entries at 10 and 20 -> should return time for char 10
    result = find_time_at_offset(15, mapping)
    assert result == 5.0


def test_find_time_at_offset_past_last():
    """Offset beyond the last entry returns the last timestamp."""
    mapping = [(0, 0.0), (10, 5.0)]
    assert find_time_at_offset(9999, mapping) == 5.0


def test_align_chunks_to_timestamps_basic():
    """Basic alignment produces correct chunk count and required keys."""
    segments = [
        {"start": 0.0, "end": 10.0, "text": "First part of the transcript here", "words": []},
        {"start": 10.5, "end": 20.0, "text": "Second part follows here now", "words": []},
    ]
    chunk_offsets = [
        {"char_start": 0, "char_end": 10},
        {"char_start": 11, "char_end": 30},
    ]
    result = align_chunks_to_timestamps(chunk_offsets, segments)
    assert len(result) == 2
    for chunk in result:
        assert "chunk_index" in chunk
        assert "start_time" in chunk
        assert "end_time" in chunk
        assert "start_seconds" in chunk
        assert "end_seconds" in chunk
        assert "duration_seconds" in chunk


def test_align_chunks_to_timestamps_end_gt_start():
    """Aligned end_seconds is always > start_seconds (enforced by implementation)."""
    segments = [
        {"start": 5.0, "end": 10.0, "text": "Some transcript text", "words": []},
    ]
    chunk_offsets = [{"char_start": 0, "char_end": 0}]  # start == end edge case
    result = align_chunks_to_timestamps(chunk_offsets, segments)
    assert result[0]["end_seconds"] > result[0]["start_seconds"]


def test_align_chunks_includes_title_when_provided():
    """Titles are attached when segment_titles list is passed."""
    segments = [
        {"start": 0.0, "end": 5.0, "text": "Hello world text", "words": []},
    ]
    chunk_offsets = [{"char_start": 0, "char_end": 5}]
    titles = ["Introduction"]
    result = align_chunks_to_timestamps(chunk_offsets, segments, segment_titles=titles)
    assert result[0]["title"] == "Introduction"


def test_align_chunks_empty_whisper_uses_approximate():
    """If Whisper segments have no text (empty char map), approximate alignment is used."""
    # Segments with no text produce an empty char-to-time map
    segments = [
        {"start": 0.0, "end": 60.0, "text": "", "words": []},
    ]
    chunk_offsets = [
        {"char_start": 0, "char_end": 10},
        {"char_start": 11, "char_end": 20},
    ]
    result = align_chunks_to_timestamps(chunk_offsets, segments)
    assert len(result) == 2
    assert result[0]["alignment_method"] == "approximate"


# --- align_chunks_by_anchor_words ---


def _build_whisper_words(words: list[str], word_dur: float = 0.4, gap: float = 0.1) -> list[dict]:
    """Build a Whisper word-timestamp list for a plain list of words."""
    entries = []
    t = 0.0
    for w in words:
        entries.append({"word": w, "start": round(t, 3), "end": round(t + word_dur, 3)})
        t += word_dur + gap
    return entries


def _build_mismatched_fixture():
    """Shared fixture: Whisper word-level ground truth + enricher chunks whose char
    offsets are computed in a different coordinate system (speaker labels plus a
    simulated stripped header) than the raw Whisper word concatenation.
    """
    content_words = (
        "Welcome to NOVA tonight we explore the deep ocean Scientists have discovered "
        "a new species living near volcanic vents This discovery changes everything "
        "we thought we knew about life without sunlight"
    ).split()

    word_entries = _build_whisper_words(content_words)
    whisper_segments = [
        {
            "start": word_entries[0]["start"],
            "end": word_entries[-1]["end"],
            "text": " ".join(content_words),
            "words": word_entries,
        }
    ]

    split_idx = 18
    chunk0_words = content_words[:split_idx]
    chunk1_words = content_words[split_idx:]

    truths = [
        (word_entries[0]["start"], word_entries[split_idx - 1]["end"]),
        (word_entries[split_idx]["start"], word_entries[-1]["end"]),
    ]

    # Enricher-side chunk text: speaker-labeled and punctuated -- a different
    # string shape than the raw whisper concatenation used to build the
    # char-to-time map.
    chunk0_text = "NARRATOR: " + " ".join(chunk0_words) + "."
    chunk1_text = "NARRATOR: " + " ".join(chunk1_words) + "."

    # Simulate a stripped funding-credits header: a block of characters present
    # in the document used to compute char offsets but never spoken (so absent
    # from the raw whisper transcript), pushing every downstream char offset out
    # of sync with the whisper-based char-to-time map.
    header_offset = 250

    chunk0_start = header_offset
    chunk0_end = chunk0_start + len(chunk0_text)
    chunk1_start = chunk0_end + 1
    chunk1_end = chunk1_start + len(chunk1_text)

    chunks = [
        {"text": chunk0_text, "char_start": chunk0_start, "char_end": chunk0_end},
        {"text": chunk1_text, "char_start": chunk1_start, "char_end": chunk1_end},
    ]

    return chunks, whisper_segments, truths


def test_align_chunks_by_anchor_words_matches_ground_truth_despite_coordinate_mismatch():
    """New anchor-word alignment lands each chunk within +/-1.0s of ground truth even
    when chunk char offsets come from a differently-shaped text than the raw whisper
    word concatenation (synthetic ground truth, deliberately mismatched coordinates)."""
    chunks, whisper_segments, truths = _build_mismatched_fixture()

    result = align_chunks_by_anchor_words(chunks, whisper_segments, n_anchor=8)

    assert len(result) == 2
    for (true_start, true_end), r in zip(truths, result, strict=False):
        assert abs(r["start_seconds"] - true_start) <= 1.0
        assert abs(r["end_seconds"] - true_end) <= 1.0


def test_align_chunks_to_timestamps_drifts_vs_anchor_words_on_mismatched_coordinates():
    """Documents WHY align_chunks_by_anchor_words exists: on the same mismatched-
    coordinate fixture, the char-offset-based aligner drifts while the anchor-word
    aligner stays accurate."""
    chunks, whisper_segments, truths = _build_mismatched_fixture()
    plain_offsets = [{"char_start": c["char_start"], "char_end": c["char_end"]} for c in chunks]

    old_result = align_chunks_to_timestamps(plain_offsets, whisper_segments)
    new_result = align_chunks_by_anchor_words(chunks, whisper_segments, n_anchor=8)

    true_start_1, true_end_1 = truths[1]
    old_error = abs(old_result[1]["start_seconds"] - true_start_1) + abs(old_result[1]["end_seconds"] - true_end_1)
    new_error = abs(new_result[1]["start_seconds"] - true_start_1) + abs(new_result[1]["end_seconds"] - true_end_1)

    assert new_error < old_error
    assert new_error <= 1.0


def test_align_chunks_by_anchor_words_empty_segments_uses_fallback():
    """No Whisper word data at all falls back to proportional/approximate distribution."""
    chunks = [{"text": "Some content here"}, {"text": "More content follows"}]
    result = align_chunks_by_anchor_words(chunks, [], n_anchor=8)
    assert len(result) == 2
    for r in result:
        assert r["start_seconds"] >= 0
        assert r["end_seconds"] >= r["start_seconds"]
        assert r["alignment_method"] == "approximate"


def test_align_chunks_by_anchor_words_unmatched_middle_chunk_interpolates():
    """A chunk with no matchable content words is interpolated between its
    successfully-matched neighbors, and the overall output stays monotonic."""
    content_words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
    word_entries = _build_whisper_words(content_words)
    whisper_segments = [
        {
            "start": word_entries[0]["start"],
            "end": word_entries[-1]["end"],
            "text": " ".join(content_words),
            "words": word_entries,
        }
    ]

    chunks = [
        {"text": " ".join(content_words[0:4])},  # matchable
        {"text": "xxzz yyqq zzvv wwrr"},  # unmatched -- no overlap with the word stream
        {"text": " ".join(content_words[8:12])},  # matchable
    ]

    result = align_chunks_by_anchor_words(chunks, whisper_segments, n_anchor=8)

    assert len(result) == 3
    for r in result:
        assert r["start_seconds"] <= r["end_seconds"]
    # Monotonic, non-overlapping-ish across chunk boundaries
    assert result[0]["end_seconds"] <= result[1]["start_seconds"] + 1e-6
    assert result[1]["end_seconds"] <= result[2]["start_seconds"] + 1e-6
    assert result[1]["alignment_method"] == "anchor_word_interpolated"
