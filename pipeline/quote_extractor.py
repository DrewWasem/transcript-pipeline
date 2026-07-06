#!/usr/bin/env python3
"""
Quote Extractor — Extract direct quotes from transcripts with speaker attribution.

Parses transcript text for quotation marks and notable statements, identifies
speakers, computes character offsets, and scores quotability.

Usage:
    python3 src/workers/quote_extractor.py --input transcript.txt --output quotes.json
    python3 src/workers/quote_extractor.py --enrichment-dir outputs/enrichment --output-dir outputs/quotes

Input:  Raw transcript text (or enrichment directory)
Output: JSON with quotes array (text, speaker, offsets, quotability, tags)
"""

import argparse
import json
import logging
import os
import re

logger = logging.getLogger(__name__)

# Minimum quote length to consider (chars)
MIN_QUOTE_LENGTH = 15
# Maximum quote length (avoid paragraph-length "quotes")
MAX_QUOTE_LENGTH = 500

# Speaker patterns in documentary transcripts
# Matches: "SPEAKER_NAME:", "SPEAKER_NAME (ROLE):", "Dr. SPEAKER_NAME:"
SPEAKER_PATTERN = re.compile(
    r"^([A-Z][A-Za-z.\' ]+(?:\s*\([^)]+\))?):\s",
    re.MULTILINE,
)

# Quotation mark patterns (curly and straight)
QUOTE_PATTERNS = [
    # Curly double quotes
    re.compile(r"\u201c([^\u201d]{15,500})\u201d"),
    # Straight double quotes
    re.compile(r'"([^"]{15,500})"'),
    # Curly single quotes (less reliable, only for longer quotes)
    re.compile(r"\u2018([^\u2019]{30,500})\u2019"),
]

# Words that increase quotability score
QUOTABLE_WORDS = {
    "never",
    "always",
    "impossible",
    "incredible",
    "revolutionary",
    "breakthrough",
    "dangerous",
    "critical",
    "amazing",
    "extraordinary",
    "first",
    "only",
    "biggest",
    "fastest",
    "deadliest",
    "hardest",
    "dream",
    "nightmare",
    "miracle",
    "disaster",
    "crisis",
    "triumph",
    "secret",
    "mystery",
    "discovery",
    "invention",
    "challenge",
}

# Use case tags based on content
TAG_PATTERNS = {
    "promotional": [
        "incredible",
        "amazing",
        "extraordinary",
        "revolutionary",
        "breakthrough",
        "first ever",
        "never before",
        "dream",
    ],
    "educational": [
        "because",
        "reason",
        "explains",
        "means",
        "process",
        "science",
        "technology",
        "research",
        "theory",
        "principle",
    ],
    "dramatic": [
        "died",
        "killed",
        "crashed",
        "exploded",
        "failed",
        "lost",
        "danger",
        "risk",
        "fear",
        "terror",
        "nightmare",
        "impossible",
        "survived",
        "rescue",
        "emergency",
    ],
}


def find_speaker_at_position(text: str, quote_start: int) -> str | None:
    """Find the most recent speaker label before a quote position.

    Scans backwards from the quote start to find the nearest SPEAKER: pattern.
    """
    # Look at the text before the quote (up to 500 chars back)
    search_start = max(0, quote_start - 500)
    preceding = text[search_start:quote_start]

    # Find all speaker labels in the preceding text
    speakers = list(SPEAKER_PATTERN.finditer(preceding))
    if speakers:
        # Return the most recent speaker
        last_match = speakers[-1]
        speaker = last_match.group(1).strip()
        # Clean up: remove trailing punctuation
        speaker = speaker.rstrip(":")
        return speaker

    return None


def score_quotability(quote_text: str) -> float:
    """Score how quotable a text excerpt is (0.0 to 1.0).

    Factors:
    - Length (medium quotes score higher than very short or very long)
    - Presence of quotable/dramatic words
    - Sentence completeness (ends with punctuation)
    - Contains named entities (capitalized words)
    """
    score = 0.0
    lower = quote_text.lower()

    # Length score: prefer 30-200 chars
    length = len(quote_text)
    if 30 <= length <= 200:
        score += 0.3
    elif 15 <= length <= 300:
        score += 0.15

    # Quotable words
    word_matches = sum(1 for w in QUOTABLE_WORDS if w in lower)
    score += min(0.3, word_matches * 0.1)

    # Sentence completeness
    if quote_text.rstrip()[-1:] in ".!?":
        score += 0.1

    # Named entities (capitalized words not at sentence start)
    words = quote_text.split()
    capitalized = sum(1 for i, w in enumerate(words) if i > 0 and w[0:1].isupper() and len(w) > 2)
    score += min(0.2, capitalized * 0.05)

    # First person adds drama/authenticity
    first_person = any(w in lower.split() for w in ["i", "we", "my", "our", "me", "us"])
    if first_person:
        score += 0.1

    return round(min(1.0, score), 2)


def classify_quote_tags(quote_text: str) -> list[str]:
    """Assign use-case tags to a quote based on content."""
    lower = quote_text.lower()
    tags = []
    for tag, patterns in TAG_PATTERNS.items():
        if any(p in lower for p in patterns):
            tags.append(tag)
    if not tags:
        tags.append("general")
    return tags


def extract_quotes(
    text: str,
    min_length: int = MIN_QUOTE_LENGTH,
    max_length: int = MAX_QUOTE_LENGTH,
) -> list[dict]:
    """Extract direct quotes from transcript text.

    Returns list of quote dicts with:
    - text: the quoted text
    - speaker: attributed speaker (or None)
    - char_start: character offset of quote start (including quote mark)
    - char_end: character offset of quote end (including quote mark)
    - quotability: 0.0-1.0 score
    - tags: list of use-case tags
    """
    quotes = []
    seen_texts = set()  # Dedup identical quotes

    for pattern in QUOTE_PATTERNS:
        for match in pattern.finditer(text):
            quote_text = match.group(1).strip()

            # Skip if too short, too long, or duplicate
            if len(quote_text) < min_length or len(quote_text) > max_length:
                continue
            if quote_text.lower() in seen_texts:
                continue
            seen_texts.add(quote_text.lower())

            # Skip if it looks like a title or label (all caps, no spaces)
            if quote_text.isupper() and " " not in quote_text:
                continue

            char_start = match.start()
            char_end = match.end()

            speaker = find_speaker_at_position(text, char_start)
            quotability = score_quotability(quote_text)
            tags = classify_quote_tags(quote_text)

            quotes.append(
                {
                    "text": quote_text,
                    "speaker": speaker,
                    "char_start": char_start,
                    "char_end": char_end,
                    "quotability": quotability,
                    "tags": tags,
                }
            )

    # Sort by quotability descending
    quotes.sort(key=lambda q: -q["quotability"])

    logger.info(f"Extracted {len(quotes)} quotes from {len(text)} chars")
    return quotes


def extract_notable_statements(
    text: str,
    min_length: int = 40,
    max_length: int = 300,
) -> list[dict]:
    """Extract notable statements (not in quotes) that are highly quotable.

    Finds sentences with dramatic/notable language that could be used
    as pull quotes even if they weren't originally in quotation marks.
    """
    statements = []
    seen = set()

    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    for sent in sentences:
        sent = sent.strip()
        if len(sent) < min_length or len(sent) > max_length:
            continue

        lower = sent.lower()

        # Must contain at least one quotable word
        if not any(w in lower for w in QUOTABLE_WORDS):
            continue

        # Skip narration stage directions
        if sent.startswith("NARRATOR:"):
            continue

        if lower in seen:
            continue
        seen.add(lower)

        # Find position in original text
        idx = text.find(sent)
        speaker = find_speaker_at_position(text, idx) if idx >= 0 else None
        quotability = score_quotability(sent)

        if quotability >= 0.3:  # Only include reasonably quotable statements
            statements.append(
                {
                    "text": sent,
                    "speaker": speaker,
                    "char_start": idx if idx >= 0 else -1,
                    "char_end": idx + len(sent) if idx >= 0 else -1,
                    "quotability": quotability,
                    "tags": classify_quote_tags(sent),
                    "is_direct_quote": False,
                }
            )

    statements.sort(key=lambda s: -s["quotability"])
    logger.info(f"Found {len(statements)} notable statements")
    return statements


def _run_llm_quote_prompt(excerpt: str, full_text: str, model: str, run_ollama) -> list[dict]:
    """Run the LLM quote-extraction prompt over a single transcript window.

    char_start is resolved against full_text so offsets stay meaningful
    regardless of which window (head/middle/tail) produced the quote.
    """
    prompt = (
        "You are extracting NOTABLE QUOTES and DIRECT STATEMENTS from a documentary transcript.\n\n"
        "Find 8-15 quotes that are:\n"
        "  1. Directly spoken by an identified person (verbatim or near-verbatim)\n"
        "  2. Highly quotable: dramatic, surprising, authoritative, or emotionally resonant\n"
        "  3. Between 20-300 characters in length\n\n"
        "For each quote, return a JSON object. Return a JSON array of objects.\n"
        "Each object must have these exact keys:\n"
        '  "text": the quote text (do not include the speaker label)\n'
        '  "speaker": the full name or label of the speaker (or null if unknown)\n'
        '  "context": one sentence explaining why this quote is significant\n\n'
        "IMPORTANT RULES:\n"
        "- Only include text ACTUALLY SPOKEN in the transcript (not narration describing what happened).\n"
        "- Speaker labels in the transcript appear as 'NAME:' or 'NAME (role):' before the spoken text.\n"
        "- Include quotes that do NOT have quotation marks if the speaker label is clearly present.\n"
        "- Do NOT fabricate or paraphrase. Use the exact transcript wording.\n"
        "- Return ONLY the JSON array. No preamble, no explanation.\n\n"
        f"TRANSCRIPT EXCERPT:\n{excerpt}\n\n"
        "JSON ARRAY:"
    )

    response = run_ollama(model, prompt, timeout=120)
    if not response:
        return []

    import json as _json

    bracket_idx = response.find("[")
    if bracket_idx == -1:
        logger.warning("LLM quote extraction: no JSON array in response")
        return []
    try:
        raw = _json.loads(response[bracket_idx:])
    except _json.JSONDecodeError:
        end_idx = response.rfind("]")
        if end_idx > bracket_idx:
            try:
                raw = _json.loads(response[bracket_idx : end_idx + 1])
            except _json.JSONDecodeError:
                logger.warning("LLM quote extraction: JSON parse failed")
                return []
        else:
            logger.warning("LLM quote extraction: JSON parse failed")
            return []

    quotes = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        qt = item.get("text", "").strip()
        if not qt or len(qt) < MIN_QUOTE_LENGTH or len(qt) > MAX_QUOTE_LENGTH:
            continue
        quotes.append(
            {
                "text": qt,
                "speaker": item.get("speaker"),
                "char_start": full_text.find(qt[:40]) if full_text.find(qt[:40]) >= 0 else -1,
                "char_end": -1,
                "quotability": score_quotability(qt),
                "tags": classify_quote_tags(qt),
                "is_direct_quote": True,
                "source": "llm",
            }
        )

    return quotes


def _llm_quote_extraction(text: str, model: str, chunks: list[str] | None = None) -> list[dict]:
    """LLM-based quote extraction for quotes that regex misses.

    For transcripts longer than one context window (~15000 chars) — or when
    `chunks` is supplied, signaling the caller wants full-episode coverage —
    runs the extraction prompt over up to three ~15K-char windows spanning the
    head, middle, and tail of the transcript instead of only the first
    ~20-30%. Quotes from each window are merged and deduplicated by their
    first 40 characters (case-insensitive), mirroring the regex/LLM dedup in
    run_quote_extraction().
    """
    try:
        from pipeline.llm_client import run_ollama
    except ImportError:
        try:
            from pipeline.llm_client import run_ollama
        except ImportError:
            logger.warning("llm_client not available — skipping LLM quote pass")
            return []

    window_size = 15000
    if chunks or len(text) > window_size:
        if len(text) <= window_size:
            windows = [text]
        else:
            head = text[:window_size]
            tail = text[-window_size:]
            mid_start = max(0, (len(text) - window_size) // 2)
            middle = text[mid_start : mid_start + window_size]
            windows = []
            for w in (head, middle, tail):
                if w not in windows:
                    windows.append(w)
    else:
        windows = [text[:window_size]]

    quotes = []
    seen_prefixes = set()
    for excerpt in windows:
        for wq in _run_llm_quote_prompt(excerpt, text, model, run_ollama):
            prefix = wq["text"][:40].lower()
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)
            quotes.append(wq)

    logger.info("LLM quote extraction: %d quotes found across %d window(s)", len(quotes), len(windows))
    return quotes


def run_quote_extraction(
    text: str,
    include_notable: bool = True,
    model: str = None,
    chunks: list | None = None,
) -> dict:
    """Run the full quote extraction pipeline.

    Returns dict with:
    - quotes: list of direct quotes with attribution
    - notable_statements: list of quotable non-quoted text
    - stats: extraction statistics
    """
    quotes = extract_quotes(text)

    # LLM-based pass (supplement regex quotes if model provided)
    if model:
        llm_quotes = _llm_quote_extraction(text, model=model, chunks=chunks)
        regex_texts = {q["text"][:40].lower() for q in quotes}
        for lq in llm_quotes:
            if lq["text"][:40].lower() not in regex_texts:
                quotes.append(lq)
                regex_texts.add(lq["text"][:40].lower())
        logger.info("Merged LLM quotes: total %d quotes", len(quotes))

    # Mark direct quotes
    for q in quotes:
        q["is_direct_quote"] = True

    notable = []
    if include_notable:
        notable = extract_notable_statements(text)

    return {
        "quotes": quotes,
        "notable_statements": notable,
        "stats": {
            "input_chars": len(text),
            "direct_quotes": len(quotes),
            "notable_statements": len(notable),
            "avg_quotability": round(sum(q["quotability"] for q in quotes) / max(len(quotes), 1), 2),
        },
    }


def process_enrichment_dir(
    enrichment_dir: str,
    transcript_dir: str,
    output_dir: str,
) -> dict:
    """Process all transcripts in an enrichment directory.

    For each enrichment JSON, finds the corresponding transcript and
    extracts quotes.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for fname in sorted(os.listdir(enrichment_dir)):
        if not fname.endswith(".json") or fname.startswith("_"):
            continue
        slug = fname.replace(".json", "")

        # Find transcript file
        transcript_path = os.path.join(transcript_dir, f"{slug}.txt")
        if not os.path.exists(transcript_path):
            logger.warning(f"No transcript for {slug}, skipping")
            continue

        with open(transcript_path) as f:
            text = f.read()

        result = run_quote_extraction(text)
        results[slug] = result

        # Save per-episode
        out_path = os.path.join(output_dir, f"{slug}_quotes.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

    # Save combined
    combined_path = os.path.join(output_dir, "all_quotes.json")
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2)

    total_quotes = sum(r["stats"]["direct_quotes"] for r in results.values())
    total_notable = sum(r["stats"]["notable_statements"] for r in results.values())

    logger.info(f"Processed {len(results)} episodes: {total_quotes} quotes, {total_notable} notable statements")

    return {
        "episodes_processed": len(results),
        "total_quotes": total_quotes,
        "total_notable": total_notable,
        "output_dir": output_dir,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract quotes from transcripts")
    parser.add_argument("--input", help="Single transcript file")
    parser.add_argument("--enrichment-dir", help="Directory with enrichment JSONs")
    parser.add_argument("--transcript-dir", help="Directory with transcript .txt files")
    parser.add_argument("--output", help="Output JSON file (single mode)")
    parser.add_argument("--output-dir", help="Output directory (batch mode)")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.input:
        with open(args.input) as f:
            text = f.read()
        result = run_quote_extraction(text)
        output = args.output or args.input.replace(".txt", "_quotes.json")
        with open(output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Extracted {result['stats']['direct_quotes']} quotes -> {output}")

    elif args.enrichment_dir and args.transcript_dir:
        output_dir = args.output_dir or os.path.join(args.enrichment_dir, "..", "quotes")
        result = process_enrichment_dir(args.enrichment_dir, args.transcript_dir, output_dir)
        print(json.dumps(result, indent=2))

    else:
        parser.error("Provide --input (single) or --enrichment-dir + --transcript-dir (batch)")


if __name__ == "__main__":
    main()
