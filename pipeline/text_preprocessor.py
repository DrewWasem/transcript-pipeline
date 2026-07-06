#!/usr/bin/env python3
"""Text preprocessing and segmentation for transcript enrichment pipeline."""

import logging
import re

from pipeline.llm_client import DEFAULT_MAX_CHUNK

logger = logging.getLogger("transcript_enricher.text_preprocessor")

# --- spaCy (lazy-loaded, shared with NER prescan) ---
from pipeline.ner_prescan import _SPACY_AVAILABLE, _get_spacy

# --- Topic-boundary segmentation settings ---
SEGMENT_MIN_CHARS = 500
SEGMENT_MAX_CHARS = 3000
SEGMENT_TARGET_MIN = 10
SEGMENT_TARGET_MAX = 25
SIMILARITY_DROP_THRESHOLD = 0.35  # split when consecutive similarity < this
# When True, every speaker turn change forces a segment boundary (causes over-segmentation
# for transcripts with many short turns). Set False to use semantic similarity only.
SPEAKER_TURNS_AS_HARD_BOUNDARIES = False

# Lazy-loaded sentence embedder for topic segmentation
_SENTENCE_EMBEDDER = None


def _get_sentence_embedder():
    """Lazy-load SentenceTransformer for nomic embeddings (used in segmentation)."""
    global _SENTENCE_EMBEDDER
    if _SENTENCE_EMBEDDER is None:
        try:
            from sentence_transformers import SentenceTransformer

            _SENTENCE_EMBEDDER = SentenceTransformer(
                "nomic-ai/nomic-embed-text-v1.5",
                trust_remote_code=True,
            )
            logger.info("Loaded sentence embedder for topic segmentation")
        except Exception as e:
            logger.warning("Could not load sentence embedder: %s. Falling back to narrator-based chunking.", e)
    return _SENTENCE_EMBEDDER


# --- Narrator scene-change keywords for chunk boundary detection ---
NARRATOR_KEYWORDS = [
    "after",
    "meanwhile",
    "now",
    "but",
    "the most",
    "during",
    "with",
    "as they",
    "to build",
    "on this flight",
    "what they",
    "they are",
    "despite",
    "at last",
    "from",
    "it is",
    "to prove",
    "at mission",
    "the team",
    "while",
    "over 13",
    "to store",
    "to conserve",
    "since solar",
    "working day",
    "the hard part",
    "back in",
    "in preparation",
    "just ahead",
    "even though",
    "to be sure",
    "as they arrive",
    "their immediate",
    "the engineers realized",
]


def strip_production_credits(text: str) -> str:
    """Remove production/funding credits from broadcast transcripts.

    Strips both:
    - Header credits (funding acknowledgments before first speaker)
    - Tail credits (everything after "PRODUCTION CREDITS")
    """
    import re

    # --- Strip tail credits ---
    for marker in ["PRODUCTION CREDITS", "Production Credits"]:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx].rstrip()

    # Bare "CREDITS" must stand alone on its own line to count as a tail marker —
    # otherwise an in-dialogue mention of the word (e.g. "watch the CREDITS roll")
    # would truncate everything after it.
    credits_line_match = re.search(r"^[ \t]*CREDITS[ \t]*$", text, re.MULTILINE)
    if credits_line_match:
        text = text[: credits_line_match.start()].rstrip()

    # --- Strip header credits ---
    # Broadcast transcripts often start with nav links, title, airdate, and funding lines.
    # "NARRATOR: Major funding for this program..." is credit text, not content.
    # Find the first speaker line that's NOT a funding acknowledgment.
    lines = text.split("\n")
    first_speaker = None
    speaker_pattern = re.compile(r"^[A-Z][A-Z' ]+(?:\s*\([^)]+\)\s*)?:\s")
    funding_words = ["funding", "provided by", "viewers like you"]
    for i, line in enumerate(lines):
        stripped = line.strip()
        if speaker_pattern.match(stripped):
            # Skip NARRATOR lines that are funding acknowledgments
            lower = stripped.lower()
            if "narrator" in lower and any(fw in lower for fw in funding_words):
                continue
            first_speaker = i
            break

    if first_speaker and first_speaker > 0:
        text = "\n".join(lines[first_speaker:])

    return text


def _split_speaker_turns(text: str) -> list[dict]:
    """Split transcript into speaker turns (hard boundaries).

    Returns list of dicts with text, char_start, char_end, speaker.
    """
    # Match lines starting with SPEAKER_NAME: (all caps + optional punctuation).
    # The match ends right after the colon so turn text (sliced using last_end)
    # excludes the label itself, instead of duplicating it into the "text" field.
    speaker_pattern = re.compile(r"^([A-Z][A-Z\s.\'-]+):", re.MULTILINE)
    turns = []
    last_end = 0
    last_speaker = None

    for m in speaker_pattern.finditer(text):
        if last_speaker is not None and m.start() > last_end:
            turns.append(
                {
                    "text": text[last_end : m.start()].strip(),
                    "char_start": last_end,
                    "char_end": m.start(),
                    "speaker": last_speaker,
                }
            )
        last_speaker = m.group(1).strip()
        last_end = m.end()

    # Final turn
    if last_end < len(text):
        turns.append(
            {
                "text": text[last_end:].strip(),
                "char_start": last_end,
                "char_end": len(text),
                "speaker": last_speaker or "UNKNOWN",
            }
        )

    # If no speaker turns found, treat entire text as one block
    if not turns:
        turns = [{"text": text, "char_start": 0, "char_end": len(text), "speaker": "UNKNOWN"}]

    return [t for t in turns if t["text"]]


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy sentencizer or regex fallback."""
    nlp = _get_spacy() if _SPACY_AVAILABLE else None
    if nlp is not None:
        # Use spaCy sentencizer — add it if not present
        if "sentencizer" not in nlp.pipe_names and "parser" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        doc = nlp(text[:100000])  # cap for performance
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    # Regex fallback: split on sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def _embed_sentences(sentences: list[str]) -> "numpy.ndarray":
    """Embed sentences using nomic for topic segmentation."""
    import numpy as np

    embedder = _get_sentence_embedder()
    if embedder is None:
        return None
    # Nomic requires "search_document:" prefix for indexing
    prefixed = [f"search_document: {s}" for s in sentences]
    embeddings = embedder.encode(prefixed, show_progress_bar=False, normalize_embeddings=True)
    return np.array(embeddings)


def _find_topic_boundaries(embeddings, threshold: float = SIMILARITY_DROP_THRESHOLD) -> list[int]:
    """Find sentence indices where topic shifts occur via cosine similarity drops.

    Returns list of sentence indices where a new segment should start.
    """
    import numpy as np

    if embeddings is None or len(embeddings) < 2:
        return []

    # Consecutive cosine similarity (already L2-normalized, so dot product = cosine)
    similarities = np.sum(embeddings[:-1] * embeddings[1:], axis=1)

    # Find drops below threshold
    boundaries = []
    for i, sim in enumerate(similarities):
        if sim < threshold:
            boundaries.append(i + 1)  # boundary AFTER sentence i

    return boundaries


def _merge_short_segments(segments: list[dict], min_chars: int = SEGMENT_MIN_CHARS) -> list[dict]:
    """Merge segments shorter than min_chars with their neighbors."""
    if len(segments) <= 1:
        return segments

    merged = [segments[0]]
    for seg in segments[1:]:
        if len(merged[-1]["text"]) < min_chars:
            # Merge with previous
            merged[-1]["text"] = merged[-1]["text"] + "\n" + seg["text"]
            merged[-1]["char_end"] = seg["char_end"]
        else:
            merged.append(seg)

    # Final segment might be too short
    if len(merged) > 1 and len(merged[-1]["text"]) < min_chars:
        merged[-2]["text"] = merged[-2]["text"] + "\n" + merged[-1]["text"]
        merged[-2]["char_end"] = merged[-1]["char_end"]
        merged.pop()

    return merged


def _split_overlong_segments(segments: list[dict], max_chars: int = SEGMENT_MAX_CHARS) -> list[dict]:
    """Split segments exceeding max_chars at sentence boundaries."""
    result = []
    for seg in segments:
        if len(seg["text"]) <= max_chars:
            result.append(seg)
            continue

        # Split at sentence boundaries within the segment
        sentences = _split_into_sentences(seg["text"])
        current_text = []
        current_len = 0
        current_start = seg["char_start"]

        for sent in sentences:
            if current_len + len(sent) > max_chars and current_text:
                chunk_text = " ".join(current_text)
                result.append(
                    {
                        "text": chunk_text,
                        "char_start": current_start,
                        "char_end": current_start + len(chunk_text),
                    }
                )
                current_start = current_start + len(chunk_text) + 1
                current_text = [sent]
                current_len = len(sent)
            else:
                current_text.append(sent)
                current_len += len(sent)

        if current_text:
            chunk_text = " ".join(current_text)
            result.append(
                {
                    "text": chunk_text,
                    "char_start": current_start,
                    "char_end": min(current_start + len(chunk_text), seg["char_end"]),
                }
            )

    return result


def split_transcript(text: str, max_chunk: int = DEFAULT_MAX_CHUNK) -> list[dict]:
    """Split transcript using topic-boundary segmentation.

    Algorithm:
    1. Split by speaker turns (hard boundaries)
    2. Collect sentences from all turns
    3. Embed sentences with nomic, compute consecutive cosine similarity
    4. Split where similarity drops below threshold
    5. Speaker turn boundaries are always hard splits
    6. Merge short segments (<500 chars), split overlong (>3000 chars)

    Falls back to narrator-keyword chunking if sentence embedder unavailable.

    Returns a list of chunk dicts with text, char_start, char_end.
    """
    # Try embedding-based segmentation
    embedder = _get_sentence_embedder()
    if embedder is None:
        return _split_transcript_fallback(text, max_chunk)

    # Step 1: Split by speaker turns
    turns = _split_speaker_turns(text)
    logger.info("Speaker turns: %d", len(turns))

    # Step 2: Collect all sentences with turn provenance
    all_sentences = []
    sentence_turn_idx = []  # which turn each sentence belongs to
    for turn_idx, turn in enumerate(turns):
        sents = _split_into_sentences(turn["text"])
        for s in sents:
            all_sentences.append(s)
            sentence_turn_idx.append(turn_idx)

    if len(all_sentences) < 3:
        # Too few sentences for embedding-based segmentation
        return [{"text": text, "char_start": 0, "char_end": len(text)}]

    logger.info("Sentences: %d across %d turns", len(all_sentences), len(turns))

    # Step 3: Embed sentences
    embeddings = _embed_sentences(all_sentences)
    if embeddings is None:
        return _split_transcript_fallback(text, max_chunk)

    # Step 4: Find topic boundaries
    topic_boundaries = set(_find_topic_boundaries(embeddings))

    # Step 5: Optionally add speaker turn boundaries as hard splits.
    # Disabled by default: for transcripts with many short turns this creates
    # excessive fragmentation (65+ segments vs. target 24).
    if SPEAKER_TURNS_AS_HARD_BOUNDARIES:
        for i in range(1, len(all_sentences)):
            if sentence_turn_idx[i] != sentence_turn_idx[i - 1]:
                topic_boundaries.add(i)

    # Build segments from boundaries
    boundary_list = sorted(topic_boundaries)
    segments = []
    seg_start = 0
    char_offset = 0

    for boundary in boundary_list:
        if boundary <= seg_start:
            continue
        seg_text = " ".join(all_sentences[seg_start:boundary])
        if seg_text.strip():
            segments.append(
                {
                    "text": seg_text,
                    "char_start": char_offset,
                    "char_end": char_offset + len(seg_text),
                }
            )
            char_offset += len(seg_text) + 1
        seg_start = boundary

    # Final segment
    if seg_start < len(all_sentences):
        seg_text = " ".join(all_sentences[seg_start:])
        if seg_text.strip():
            segments.append(
                {
                    "text": seg_text,
                    "char_start": char_offset,
                    "char_end": char_offset + len(seg_text),
                }
            )

    logger.info("Raw topic segments: %d", len(segments))

    # Step 6: Merge short, split overlong
    segments = _merge_short_segments(segments)
    segments = _split_overlong_segments(segments)

    # Adjust if too many or too few segments
    if len(segments) > SEGMENT_TARGET_MAX:
        # Raise threshold and retry with stricter merging
        segments = _merge_short_segments(segments, min_chars=SEGMENT_MIN_CHARS * 2)
    if len(segments) < SEGMENT_TARGET_MIN and len(segments) > 1:
        # Lower threshold — re-run with more aggressive splitting
        extra_boundaries = set(_find_topic_boundaries(embeddings, threshold=SIMILARITY_DROP_THRESHOLD + 0.15))
        if SPEAKER_TURNS_AS_HARD_BOUNDARIES:
            for i in range(1, len(all_sentences)):
                if sentence_turn_idx[i] != sentence_turn_idx[i - 1]:
                    extra_boundaries.add(i)
        if len(extra_boundaries) > len(boundary_list):
            boundary_list = sorted(extra_boundaries)
            segments = []
            seg_start = 0
            char_offset = 0
            for boundary in boundary_list:
                if boundary <= seg_start:
                    continue
                seg_text = " ".join(all_sentences[seg_start:boundary])
                if seg_text.strip():
                    segments.append(
                        {
                            "text": seg_text,
                            "char_start": char_offset,
                            "char_end": char_offset + len(seg_text),
                        }
                    )
                    char_offset += len(seg_text) + 1
                seg_start = boundary
            if seg_start < len(all_sentences):
                seg_text = " ".join(all_sentences[seg_start:])
                if seg_text.strip():
                    segments.append(
                        {
                            "text": seg_text,
                            "char_start": char_offset,
                            "char_end": char_offset + len(seg_text),
                        }
                    )
            segments = _merge_short_segments(segments)
            segments = _split_overlong_segments(segments)

    logger.info("Final segments: %d (target %d-%d)", len(segments), SEGMENT_TARGET_MIN, SEGMENT_TARGET_MAX)
    return segments


def _split_transcript_fallback(text: str, max_chunk: int = DEFAULT_MAX_CHUNK) -> list[dict]:
    """Fallback chunking using narrator keywords + character ceiling.

    Used when sentence embedder is unavailable.
    """
    chunks = []
    current_lines = []
    current_start = 0
    lines = text.split("\n")

    for i, line in enumerate(lines):
        current_lines.append(line)
        chunk_text = "\n".join(current_lines)

        is_narrator_scene = line.startswith("NARRATOR:") and any(kw in line.lower() for kw in NARRATOR_KEYWORDS)

        if (is_narrator_scene and len(chunk_text) > 2000) or len(chunk_text) > max_chunk:
            char_end = current_start + len(chunk_text)
            chunks.append(
                {
                    "text": chunk_text,
                    "char_start": current_start,
                    "char_end": char_end,
                }
            )
            current_start = char_end + 1 if char_end < len(text) else char_end
            current_lines = []

    if current_lines:
        remaining = "\n".join(current_lines)
        if remaining.strip():
            chunks.append(
                {
                    "text": remaining,
                    "char_start": current_start,
                    "char_end": current_start + len(remaining),
                }
            )

    return chunks
