#!/usr/bin/env python3
"""
Timestamp Aligner — Map transcript segments to timecodes via Whisper output.

Accepts Whisper JSON output (word-level or segment-level timestamps) and
aligns enricher chunk boundaries to HH:MM:SS timecodes.

Usage:
    python3 src/workers/timestamp_aligner.py \
        --whisper-json whisper_output.json \
        --chunk-offsets chunk_offsets.json \
        --output aligned.json

Input format (Whisper JSON):
    {
        "segments": [
            {"start": 0.0, "end": 5.2, "text": "Welcome to the program..."},
            {"start": 5.5, "end": 12.1, "text": "Tonight we explore..."},
        ]
    }
    OR word-level:
    {
        "segments": [
            {
                "start": 0.0, "end": 5.2, "text": "...",
                "words": [
                    {"start": 0.0, "end": 0.5, "word": "Welcome"},
                    {"start": 0.6, "end": 0.9, "word": "to"},
                ]
            }
        ]
    }

Output:
    List of segment timecodes: [
        {"chunk_index": 0, "start_time": "00:00:00", "end_time": "00:02:30", ...},
    ]
"""

import argparse
import json
import logging
import math
import re

logger = logging.getLogger(__name__)


def format_timecode(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    if seconds < 0:
        return "00:00:00"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_timecode_ms(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.mmm format."""
    if seconds < 0:
        return "00:00:00.000"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def load_whisper_segments(whisper_json_path: str) -> list[dict]:
    """Load and validate Whisper JSON output.

    Accepts both OpenAI Whisper and faster-whisper formats.
    Returns normalized list of segments with start, end, text.
    """
    with open(whisper_json_path) as f:
        data = json.load(f)

    # Handle different Whisper output formats
    if isinstance(data, dict):
        segments = data.get("segments", [])
    elif isinstance(data, list):
        segments = data
    else:
        raise ValueError(f"Unexpected Whisper JSON format: {type(data)}")

    # Validate and normalize
    normalized = []
    for seg in segments:
        if "start" not in seg or "end" not in seg:
            logger.warning("Segment missing start/end, skipping: %s", seg)
            continue
        normalized.append(
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": seg.get("text", "").strip(),
                "words": seg.get("words", []),
            }
        )

    # Sort by start time
    normalized.sort(key=lambda s: s["start"])

    logger.info(
        "Loaded %d Whisper segments (%.1f - %.1f sec)",
        len(normalized),
        normalized[0]["start"] if normalized else 0,
        normalized[-1]["end"] if normalized else 0,
    )

    return normalized


def build_char_to_time_map(whisper_segments: list[dict]) -> list[tuple[int, float]]:
    """Build a character offset -> timestamp mapping from Whisper segments.

    Returns list of (char_offset, timestamp) tuples, sorted by offset.
    Used for binary-search alignment of chunk boundaries.
    """
    mapping = []
    current_char = 0

    for seg in whisper_segments:
        # If word-level timestamps exist, use them (more precise)
        if seg.get("words"):
            for word in seg["words"]:
                word_text = word.get("word", "").strip()
                if word_text:
                    mapping.append((current_char, float(word.get("start", seg["start"]))))
                    current_char += len(word_text) + 1  # +1 for space
        else:
            # Segment-level: map start of segment text
            text = seg.get("text", "")
            if text:
                mapping.append((current_char, seg["start"]))
                current_char += len(text) + 1  # +1 for separator

    return mapping


def find_time_at_offset(
    char_offset: int,
    char_time_map: list[tuple[int, float]],
) -> float:
    """Binary search for the timestamp closest to a character offset."""
    if not char_time_map:
        return 0.0

    # Binary search
    lo, hi = 0, len(char_time_map) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if char_time_map[mid][0] <= char_offset:
            lo = mid
        else:
            hi = mid - 1

    return char_time_map[lo][1]


def align_chunks_to_timestamps(
    chunk_offsets: list[dict],
    whisper_segments: list[dict],
    segment_titles: list[str] | None = None,
) -> list[dict]:
    """Align enricher chunk boundaries to Whisper timestamps.

    Args:
        chunk_offsets: List of {"char_start": int, "char_end": int} from enricher
        whisper_segments: Loaded Whisper segments
        segment_titles: Optional segment titles from enricher

    Returns list of aligned segments:
        [{"chunk_index": 0, "start_time": "00:00:00", "end_time": "00:02:30",
          "start_seconds": 0.0, "end_seconds": 150.0, "title": "..."}, ...]
    """
    char_time_map = build_char_to_time_map(whisper_segments)

    if not char_time_map:
        logger.warning("Empty char-to-time map, returning approximate alignment")
        # Fallback: distribute evenly across total duration
        total_duration = whisper_segments[-1]["end"] if whisper_segments else 0
        n_chunks = len(chunk_offsets)
        chunk_duration = total_duration / max(n_chunks, 1)
        return [
            {
                "chunk_index": i,
                "start_time": format_timecode(i * chunk_duration),
                "end_time": format_timecode((i + 1) * chunk_duration),
                "start_seconds": round(i * chunk_duration, 2),
                "end_seconds": round((i + 1) * chunk_duration, 2),
                "title": segment_titles[i] if segment_titles and i < len(segment_titles) else None,
                "alignment_method": "approximate",
            }
            for i in range(n_chunks)
        ]

    aligned = []
    for i, offsets in enumerate(chunk_offsets):
        start_sec = find_time_at_offset(offsets["char_start"], char_time_map)
        end_sec = find_time_at_offset(offsets["char_end"], char_time_map)

        # Ensure end > start
        if end_sec <= start_sec:
            end_sec = start_sec + 1.0

        aligned.append(
            {
                "chunk_index": i,
                "start_time": format_timecode(start_sec),
                "end_time": format_timecode(end_sec),
                "start_seconds": round(start_sec, 2),
                "end_seconds": round(end_sec, 2),
                "duration_seconds": round(end_sec - start_sec, 2),
                "title": segment_titles[i] if segment_titles and i < len(segment_titles) else None,
                "alignment_method": "word_level" if any(s.get("words") for s in whisper_segments) else "segment_level",
            }
        )

    logger.info("Aligned %d chunks to timestamps", len(aligned))
    return aligned


# --- Anchor-word alignment (cross-coordinate-system fix) ---
#
# align_chunks_to_timestamps() above binary-searches chunk char offsets against a
# char-to-time map built from the raw Whisper word concatenation. Those char
# offsets, however, are computed by the enricher against a DIFFERENT string --
# one that has gone through speaker-label insertion, credits stripping, and
# sentence re-joining. The two coordinate systems drift apart on every real
# episode. align_chunks_by_anchor_words() sidesteps char offsets entirely and
# instead matches the actual leading/trailing WORDS of each chunk against an
# ordered Whisper word stream.

_SPEAKER_LABEL_TOKEN_RE = re.compile(r"^[A-Z][A-Z .'-]{1,30}:$")


def _normalize_word(word: str) -> str:
    """Lowercase a word token and strip non-alphanumeric characters for matching."""
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _flatten_whisper_words(whisper_segments: list[dict]) -> list[tuple[str, float, float]]:
    """Flatten Whisper segments into an ordered (normalized_word, start, end) stream.

    Only segments with word-level timestamps contribute entries. Segment-level-only
    Whisper output yields an empty stream, signalling the caller to fall back to
    proportional/approximate alignment.
    """
    word_stream = []
    for seg in whisper_segments:
        for word in seg.get("words") or []:
            raw = word.get("word", "").strip()
            if not raw:
                continue
            normalized = _normalize_word(raw)
            if not normalized:
                continue
            start = float(word.get("start", seg.get("start", 0.0)))
            end = float(word.get("end", seg.get("end", start)))
            word_stream.append((normalized, start, end))
    return word_stream


def _chunk_anchor_words(text: str) -> list[str]:
    """Tokenize chunk text into normalized content words, dropping speaker-label tokens.

    Speaker labels (e.g. "NARRATOR:", "HOST:") are never spoken audio, so they never
    appear in the Whisper word stream. Chunks built via the fallback splitter can
    still carry them embedded in "text", so they must be dropped before matching.
    """
    words = []
    for tok in text.split():
        if _SPEAKER_LABEL_TOKEN_RE.match(tok):
            continue
        normalized = _normalize_word(tok)
        if normalized:
            words.append(normalized)
    return words


def _find_anchor_window(
    anchor_words: list[str],
    word_stream: list[tuple[str, float, float]],
    start_idx: int,
    min_match_ratio: float = 0.75,
) -> int | None:
    """Monotonic forward fuzzy search for an anchor word sequence in the word stream.

    Slides a same-length window across word_stream starting at start_idx, and
    returns the first window index where at least min_match_ratio of the anchor
    words match positionally (in order). Returns None if no window qualifies.
    """
    n = len(anchor_words)
    if n == 0:
        return None

    min_required = max(1, math.ceil(min_match_ratio * n))
    last_start = len(word_stream) - n
    for i in range(max(start_idx, 0), last_start + 1):
        matches = sum(1 for j in range(n) if word_stream[i + j][0] == anchor_words[j])
        if matches >= min_required:
            return i
    return None


def _interpolate_unmatched(
    raw_results: list[dict | None],
    word_stream: list[tuple[str, float, float]],
) -> list[dict]:
    """Fill unmatched (None) chunk entries by interpolating between matched neighbors."""
    n = len(raw_results)
    resolved: list[dict | None] = list(raw_results)
    for r in resolved:
        if r is not None:
            r["matched"] = True

    stream_end = word_stream[-1][2] if word_stream else 0.0

    i = 0
    while i < n:
        if resolved[i] is not None:
            i += 1
            continue

        j = i
        while j < n and resolved[j] is None:
            j += 1

        prev_end = resolved[i - 1]["end_seconds"] if i > 0 else 0.0
        next_start = resolved[j]["start_seconds"] if j < n else stream_end
        if next_start <= prev_end:
            next_start = prev_end + float(j - i)

        count = j - i
        step = (next_start - prev_end) / (count + 1)

        for k in range(i, j):
            offset = k - i
            resolved[k] = {
                "start_seconds": prev_end + step * offset,
                "end_seconds": prev_end + step * (offset + 1),
                "matched": False,
            }

        i = j

    return resolved


def align_chunks_by_anchor_words(
    chunks: list[dict],
    whisper_segments: list[dict],
    n_anchor: int = 8,
) -> list[dict]:
    """Align enricher chunks to Whisper timestamps via anchor-word fuzzy matching.

    Unlike align_chunks_to_timestamps() (char-offset lookup against a whisper-word
    char-to-time map), this function matches the actual leading/trailing content
    words of each chunk's text against an ordered Whisper word stream. Chunk char
    offsets are never consulted, so this is immune to drift introduced by
    speaker-label stripping, credits stripping, or sentence re-joining shifting a
    chunk's offsets out of sync with the raw whisper transcript's coordinate system.

    Args:
        chunks: List of dicts with a "text" key (chunk content).
        whisper_segments: Loaded Whisper segments (word-level timestamps required
            for anchor matching; falls back to proportional distribution if none
            of the segments carry word-level data).
        n_anchor: Number of leading/trailing content words used as the matching
            anchor for each chunk (default 8).

    Returns a list of aligned segments in the same shape as
    align_chunks_to_timestamps().
    """
    word_stream = _flatten_whisper_words(whisper_segments)
    n_chunks = len(chunks)

    if not word_stream:
        logger.warning("No Whisper word-level data available, falling back to proportional alignment")
        total_duration = whisper_segments[-1]["end"] if whisper_segments else 0
        chunk_duration = total_duration / max(n_chunks, 1)
        return [
            {
                "chunk_index": i,
                "start_time": format_timecode(i * chunk_duration),
                "end_time": format_timecode((i + 1) * chunk_duration),
                "start_seconds": round(i * chunk_duration, 2),
                "end_seconds": round((i + 1) * chunk_duration, 2),
                "alignment_method": "approximate",
            }
            for i in range(n_chunks)
        ]

    raw_results: list[dict | None] = []
    search_idx = 0
    for chunk in chunks:
        anchor_words = _chunk_anchor_words(chunk.get("text", ""))
        first_anchor = anchor_words[:n_anchor]
        last_anchor = anchor_words[-n_anchor:] if anchor_words else []

        start_match = _find_anchor_window(first_anchor, word_stream, search_idx)
        end_match = None
        if start_match is not None:
            end_match = _find_anchor_window(last_anchor, word_stream, start_match)

        if start_match is None or end_match is None:
            raw_results.append(None)
            continue

        end_word_idx = end_match + len(last_anchor) - 1
        start_seconds = word_stream[start_match][1]
        end_seconds = word_stream[end_word_idx][2]
        if end_seconds <= start_seconds:
            end_seconds = start_seconds + 1.0

        raw_results.append({"start_seconds": start_seconds, "end_seconds": end_seconds})
        search_idx = end_word_idx + 1

    resolved = _interpolate_unmatched(raw_results, word_stream)

    aligned = []
    for i, r in enumerate(resolved):
        start_seconds = r["start_seconds"]
        end_seconds = r["end_seconds"]
        if end_seconds <= start_seconds:
            end_seconds = start_seconds + 1.0
        aligned.append(
            {
                "chunk_index": i,
                "start_time": format_timecode(start_seconds),
                "end_time": format_timecode(end_seconds),
                "start_seconds": round(start_seconds, 2),
                "end_seconds": round(end_seconds, 2),
                "duration_seconds": round(end_seconds - start_seconds, 2),
                "alignment_method": "anchor_word" if r.get("matched", True) else "anchor_word_interpolated",
            }
        )

    logger.info("Anchor-word aligned %d chunks", len(aligned))
    return aligned


def run_timestamp_alignment(
    whisper_json_path: str,
    enrichment_result: dict,
) -> dict:
    """Run timestamp alignment on an enrichment result.

    Expects enrichment_result to contain chunk_offsets (from P0.2)
    and optionally segment_titles (from P1.3).

    Returns the enrichment result with added 'segment_timestamps' key.
    """
    whisper_segments = load_whisper_segments(whisper_json_path)

    chunk_offsets = enrichment_result.get("chunk_offsets", [])
    segment_titles = enrichment_result.get("segment_titles", [])

    if not chunk_offsets:
        logger.warning("No chunk_offsets in enrichment result — cannot align")
        return enrichment_result

    timestamps = align_chunks_to_timestamps(chunk_offsets, whisper_segments, segment_titles)

    enrichment_result["segment_timestamps"] = timestamps
    return enrichment_result


def main():
    parser = argparse.ArgumentParser(description="Align transcript segments to timestamps")
    parser.add_argument("--whisper-json", required=True, help="Path to Whisper JSON output")
    parser.add_argument("--chunk-offsets", help="Path to chunk_offsets JSON (from enricher)")
    parser.add_argument("--enrichment-json", help="Path to full enrichment JSON")
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.enrichment_json:
        with open(args.enrichment_json) as f:
            enrichment = json.load(f)
        result = run_timestamp_alignment(args.whisper_json, enrichment)
        output = args.output or args.enrichment_json.replace(".json", "_timestamped.json")
        with open(output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Aligned {len(result.get('segment_timestamps', []))} segments -> {output}")

    elif args.chunk_offsets:
        with open(args.chunk_offsets) as f:
            offsets = json.load(f)
        whisper_segments = load_whisper_segments(args.whisper_json)
        aligned = align_chunks_to_timestamps(offsets, whisper_segments)
        output = args.output or "aligned_timestamps.json"
        with open(output, "w") as f:
            json.dump(aligned, f, indent=2)
        print(f"Aligned {len(aligned)} segments -> {output}")

    else:
        parser.error("Provide --enrichment-json or --chunk-offsets")


if __name__ == "__main__":
    main()
