"""
Unit tests for supporting modules:
  - pipeline/audio_ingest.py
  - pipeline/segment_embedder.py
"""

import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))


# ---------------------------------------------------------------------------
# Module 1 — audio_ingest.py
# ---------------------------------------------------------------------------

import pipeline.audio_ingest as audio_ingest
from pipeline.audio_ingest import (
    NARRATOR_LABEL,
    _check_ffmpeg,
    _find_speaker_for_segment,
    _segments_to_transcript_txt,
    _transcribe_with_whisper,
)


class TestFindSpeakerForSegment:
    def test_exact_overlap_returns_matching_speaker(self):
        speaker_map = {(0.0, 5.0): "SPEAKER_1", (5.0, 10.0): "SPEAKER_2"}
        result = _find_speaker_for_segment(1.0, 4.0, speaker_map)
        assert result == "SPEAKER_1"

    def test_best_overlap_wins_when_multiple_candidates(self):
        # Segment 4-9 overlaps SPEAKER_1 by 1 second and SPEAKER_2 by 4 seconds
        speaker_map = {(0.0, 5.0): "SPEAKER_1", (5.0, 12.0): "SPEAKER_2"}
        result = _find_speaker_for_segment(4.0, 9.0, speaker_map)
        assert result == "SPEAKER_2"

    def test_no_overlap_returns_narrator(self):
        speaker_map = {(10.0, 20.0): "SPEAKER_1"}
        result = _find_speaker_for_segment(0.0, 5.0, speaker_map)
        assert result == NARRATOR_LABEL

    def test_empty_speaker_map_returns_narrator(self):
        result = _find_speaker_for_segment(0.0, 5.0, {})
        assert result == NARRATOR_LABEL

    def test_adjacent_segments_no_overlap(self):
        # Segment ends exactly where speaker starts — zero overlap
        speaker_map = {(5.0, 10.0): "SPEAKER_1"}
        result = _find_speaker_for_segment(0.0, 5.0, speaker_map)
        assert result == NARRATOR_LABEL


class TestSegmentsToTranscriptTxt:
    def _make_seg(self, start, end, text):
        return {"start": start, "end": end, "text": text}

    def test_without_speaker_map_uses_narrator(self):
        segments = [
            self._make_seg(0.0, 5.0, "Hello world."),
            self._make_seg(5.0, 10.0, "Second line."),
        ]
        result = _segments_to_transcript_txt(segments, speaker_map=None)
        lines = result.splitlines()
        assert len(lines) == 2
        assert lines[0] == "NARRATOR: Hello world."
        assert lines[1] == "NARRATOR: Second line."

    def test_with_speaker_map_assigns_correct_labels(self):
        segments = [
            self._make_seg(0.0, 4.0, "Intro text."),
            self._make_seg(6.0, 9.0, "Response text."),
        ]
        speaker_map = {(0.0, 5.0): "SPEAKER_1", (5.0, 10.0): "SPEAKER_2"}
        result = _segments_to_transcript_txt(segments, speaker_map=speaker_map)
        lines = result.splitlines()
        assert lines[0] == "SPEAKER_1: Intro text."
        assert lines[1] == "SPEAKER_2: Response text."

    def test_empty_text_segments_are_skipped(self):
        segments = [
            self._make_seg(0.0, 2.0, ""),
            self._make_seg(2.0, 5.0, "  "),
            self._make_seg(5.0, 8.0, "Real content."),
        ]
        result = _segments_to_transcript_txt(segments, speaker_map=None)
        lines = result.splitlines()
        assert len(lines) == 1
        assert "Real content." in lines[0]

    def test_empty_segments_list_returns_empty_string(self):
        result = _segments_to_transcript_txt([], speaker_map=None)
        assert result == ""


class TestCheckFfmpeg:
    def test_ffmpeg_missing_raises_runtime_error_with_install_hint(self):
        """subprocess.run raising FileNotFoundError (ffmpeg absent) surfaces as
        the friendly install-instructions RuntimeError instead of an uncaught
        FileNotFoundError."""
        with patch("pipeline.audio_ingest.subprocess.run", side_effect=FileNotFoundError):
            with pytest.raises(RuntimeError, match="ffmpeg not found on PATH"):
                _check_ffmpeg()


class TestWhisperModelCache:
    def test_whisper_model_loaded_once_across_two_transcribe_calls(self, tmp_path):
        """WhisperModel constructor is invoked once even across two transcribe
        calls with identical (model_name, device, compute_type) — the
        module-level cache serves the second call."""
        audio_ingest._WHISPER_MODEL_CACHE.clear()

        mock_info = MagicMock(language="en", language_probability=0.99, duration=5.0)
        mock_model_instance = MagicMock()
        mock_model_instance.transcribe.return_value = (iter([]), mock_info)
        mock_whisper_model_cls = MagicMock(return_value=mock_model_instance)
        fake_faster_whisper = MagicMock(WhisperModel=mock_whisper_model_cls)

        wav_path = tmp_path / "fake.wav"
        wav_path.write_bytes(b"")

        with patch.dict(sys.modules, {"faster_whisper": fake_faster_whisper}):
            _transcribe_with_whisper(wav_path, model_name="tiny", device="cpu", compute_type="int8")
            _transcribe_with_whisper(wav_path, model_name="tiny", device="cpu", compute_type="int8")

        mock_whisper_model_cls.assert_called_once()


# ---------------------------------------------------------------------------
# Module 2 — evolphin_connector.py
# ---------------------------------------------------------------------------

from pipeline.segment_embedder import build_segment_texts, load_enrichments


class TestBuildSegmentTexts:
    def _enrichment(self):
        return {
            "segment_titles": ["The X-15 Era", "Into Orbit"],
            "chunk_summaries": ["Engineers tested the X-15.", "Astronauts reached orbit."],
            "chunk_offsets": [
                {"char_start": 0, "char_end": 500},
                {"char_start": 500, "char_end": 1000},
            ],
            "entity_chunk_map": {
                "people": {"Neil Armstrong": [0, 1]},
                "craft": {"X-15": [0]},
            },
        }

    def test_returns_correct_number_of_segments(self):
        segments = build_segment_texts(self._enrichment())
        assert len(segments) == 2

    def test_segment_text_includes_title_and_summary(self):
        segments = build_segment_texts(self._enrichment())
        assert "X-15 Era" in segments[0]["text"]
        assert "Engineers tested" in segments[0]["text"]

    def test_segment_text_includes_entity_names(self):
        segments = build_segment_texts(self._enrichment())
        assert "Neil Armstrong" in segments[0]["text"]

    def test_segment_index_is_set_correctly(self):
        segments = build_segment_texts(self._enrichment())
        assert segments[0]["segment_index"] == 0
        assert segments[1]["segment_index"] == 1

    def test_char_offsets_are_populated(self):
        segments = build_segment_texts(self._enrichment())
        assert segments[0]["char_start"] == 0
        assert segments[0]["char_end"] == 500

    def test_missing_keys_produce_defaults(self):
        # Partial enrichment — only titles, no summaries or offsets
        partial = {"segment_titles": ["Only Title"]}
        segments = build_segment_texts(partial)
        assert len(segments) == 1
        assert segments[0]["title"] == "Only Title"
        assert segments[0]["char_start"] == 0
        assert segments[0]["char_end"] == 0

    def test_empty_enrichment_returns_empty_list(self):
        segments = build_segment_texts({})
        assert segments == []


class TestLoadEnrichments:
    def test_corrupt_json_is_skipped_good_files_still_load(self, tmp_path, caplog):
        """A corrupt enrichment JSON is skipped (with a warning logged); other
        valid files in the same directory still load successfully."""
        good = tmp_path / "good_episode.json"
        good.write_text(json.dumps({"segment_titles": ["A"]}))

        bad = tmp_path / "bad_episode.json"
        bad.write_text("{not valid json,,,")

        with caplog.at_level("WARNING"):
            enrichments = load_enrichments(str(tmp_path))

        assert "good_episode" in enrichments
        assert "bad_episode" not in enrichments
        assert any("bad_episode.json" in rec.getMessage() for rec in caplog.records)


# ---------------------------------------------------------------------------
# Module 4 — document_hdbscan.py
# ---------------------------------------------------------------------------
