"""Quality scoring and hallucination filtering for transcript enrichment."""

import logging
import re

logger = logging.getLogger("transcript_enricher.quality_scorer")

ENTITY_CATEGORIES = [
    "people",
    "organizations",
    "locations",
    "dates_and_time_periods",
    "technology",
    "scientific_concepts",
    "events_and_milestones",
    "statistics_and_measurements",
    "themes",
]

# Categories where the LLM legitimately synthesizes labels (not verbatim text).
# These get a relaxed verification — only flag if ZERO words match.
SYNTHESIZED_CATEGORIES = {"events_and_milestones", "themes", "statistics_and_measurements"}


def _extract_name(line: str) -> str:
    """Extract the entity name (part before the first — or - dash)."""
    for sep in (" — ", " – ", " - "):
        if sep in line:
            return line.split(sep, 1)[0].strip()
    return line.strip()


def verify_entity(entity_name: str, source_text: str, nlp) -> bool:
    """Verify that an extracted entity actually appears in the source text.

    Uses word-level matching to handle structured LLM output vs spoken transcripts.
    Steps:
    1. Strip dash prefix formatting from entity name
    2. Case-insensitive substring match of full name
    3. Word-level check — split entity into words, check if ANY significant
       word appears in source (catches "F-16" when transcript says "the F-16")
    4. spaCy token overlap — at least 1/3 of significant tokens must appear
    """
    # Strip leading dash/bullet formatting
    name = entity_name.lstrip("-•* ").strip()
    if not name:
        return True

    source_lower = source_text.lower()
    name_lower = name.lower()

    # Step 1: Full substring match
    if name_lower in source_lower:
        return True

    # Step 2: Word-level check — any significant word (3+ chars) in source
    words = [w for w in re.split(r"[\s,;/()]+", name_lower) if len(w) >= 3]
    if words:
        # For short entities (1-2 words), require any word to match
        # For longer entities, require at least 1/3 of words
        threshold = max(1, len(words) // 3)
        word_hits = sum(1 for w in words if w in source_lower)
        if word_hits >= threshold:
            return True

    # Step 3: spaCy fallback for morphological matching
    if nlp is None:
        return False
    doc = nlp(name)
    significant = [t.text.lower() for t in doc if not t.is_stop and len(t.text) > 2]
    if not significant:
        return True  # no significant tokens to check
    found = sum(1 for tok in significant if tok in source_lower)
    return found >= max(1, len(significant) // 3)


def filter_hallucinated_entities(extractions: dict, segment_text: str, nlp) -> tuple:
    """Filter out entities not grounded in source text.

    Synthesized categories (events, themes, statistics) use relaxed verification
    since the LLM creates descriptive labels rather than extracting verbatim text.

    Returns (filtered_extractions, hallucination_rate).
    """
    total = 0
    discarded = 0
    filtered = {}
    source_lower = segment_text.lower()
    for cat in ENTITY_CATEGORIES:
        raw = extractions.get(cat, "")
        if not raw:
            filtered[cat] = raw
            continue
        kept = []
        is_synthesized = cat in SYNTHESIZED_CATEGORIES
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            total += 1
            name = _extract_name(line)

            if is_synthesized:
                # Relaxed: accept if ANY significant word (3+ chars) appears
                words = [w for w in re.split(r"[\s,;/()]+", name.lower()) if len(w) >= 3]
                if not words or any(w in source_lower for w in words):
                    kept.append(line)
                else:
                    discarded += 1
                    logger.debug("Hallucination filtered (synthesized): %s (cat=%s)", name, cat)
            elif verify_entity(name, segment_text, nlp):
                kept.append(line)
            else:
                discarded += 1
                logger.debug("Hallucination filtered: %s (cat=%s)", name, cat)
        filtered[cat] = "\n".join(kept)
    rate = discarded / total if total > 0 else 0.0
    if discarded:
        logger.info("Hallucination filter: %d/%d entities removed (%.1f%%)", discarded, total, rate * 100)
    return filtered, rate


def compute_quality_score(enrichment: dict, hallucination_rate: float = 0.0) -> dict:
    """Score enrichment quality on a 0-100 scale with letter grade.

    Evaluates entity count, category coverage, description length,
    hallucination rate, and entity name specificity.
    """
    extractions = enrichment.get("extractions", {})
    entity_count = 0
    name_lengths = []
    cats_with_output = 0
    for cat in ENTITY_CATEGORIES:
        raw = extractions.get(cat, "")
        lines = [l for l in raw.splitlines() if l.strip()] if raw else []
        if lines:
            cats_with_output += 1
        for line in lines:
            entity_count += 1
            name = _extract_name(line)
            name_lengths.append(len(name))

    avg_entity_length = sum(name_lengths) / len(name_lengths) if name_lengths else 0.0
    description = enrichment.get("description", "")
    desc_len = len(description)

    # Additive scoring (0-100)
    points = 0
    if entity_count >= 100:
        points += 30
    elif entity_count >= 50:
        points += 20
    elif entity_count >= 20:
        points += 10

    if cats_with_output == 9:
        points += 20
    elif cats_with_output >= 7:
        points += 15
    elif cats_with_output >= 5:
        points += 10

    if desc_len >= 600:
        points += 20
    elif desc_len >= 300:
        points += 10

    if hallucination_rate <= 0.05:
        points += 20
    elif hallucination_rate <= 0.15:
        points += 10
    elif hallucination_rate > 0.30:
        points -= 10

    if avg_entity_length >= 15:
        points += 10

    grade = "A" if points >= 90 else "B" if points >= 75 else "C" if points >= 60 else "D" if points >= 45 else "F"

    return {
        "entity_count": entity_count,
        "categories_with_output": cats_with_output,
        "avg_entity_length": round(avg_entity_length, 1),
        "hallucination_rate": round(hallucination_rate, 4),
        "description_length": desc_len,
        "points": points,
        "grade": grade,
    }
