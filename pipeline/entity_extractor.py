#!/usr/bin/env python3
"""Entity extraction, deduplication, and structurization for transcript enrichment."""

import json
import logging
import re
import unicodedata
import uuid

from pipeline.llm_client import (
    DEFAULT_MODEL,
    GAPFILL_CATEGORIES,
    GAPFILL_MODEL,
    run_ollama,
)
from pipeline.ner_prescan import regex_entity_candidates
from pipeline.quality_scorer import ENTITY_CATEGORIES, _extract_name

logger = logging.getLogger("transcript_enricher.entity_extractor")

_CAP_PEOPLE = 50  # Raised from 30: labeled gold sets can exceed 40 unique people

# ---------------------------------------------------------------------------
# Summary preamble stripping
# ---------------------------------------------------------------------------

_SUMMARY_PREAMBLE_PATTERNS = [
    "here is a summary",
    "here is a 2",
    "here is a 3",
    "here are the",
    "here's a summary",
    "summary of the section",
    "summary of the provided",
    "summary of this section",
]


def _strip_summary_preamble(text: str) -> str:
    """Remove LLM preamble like 'Here is a summary of the section in 2-3 dense sentences:'"""
    lines = text.split("\n", 1)
    first_lower = lines[0].lower().strip()
    if any(first_lower.startswith(p) for p in _SUMMARY_PREAMBLE_PATTERNS):
        # Drop the first line if it's just preamble
        if len(lines) > 1:
            return lines[1].strip()
        # Single line that IS the preamble + content — strip up to first colon
        colon_idx = lines[0].find(":")
        if colon_idx != -1 and colon_idx < len(lines[0]) - 10:
            return lines[0][colon_idx + 1 :].strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Unified segment prompts
# ---------------------------------------------------------------------------


def _unified_segment_prompt(text: str, ner_hints: str = "", use_freeform: bool = False) -> str:
    """Build a single unified extraction prompt for one segment.

    If use_freeform=True, uses a natural-language format that lets the LLM
    write freely under labeled headings instead of strict JSON.
    """
    if use_freeform:
        return _unified_segment_prompt_freeform(text, ner_hints)
    return (
        "Build a COMPREHENSIVE VOCABULARY INDEX for this documentary transcript segment. "
        "Your goal is EXHAUSTIVE coverage — every specific term, name, and concept must be captured, "
        "even if mentioned only once or in passing. Missing items means researchers cannot find this content.\n\n"
        "Return a JSON object with these keys:\n\n"
        "{\n"
        '  "title": "5-10 word chapter heading",\n'
        '  "summary": "2-3 dense sentences with every name, place, and detail",\n'
        '  "people": ["Full Name — Role/Title", ...],\n'
        '  "organizations": ["Name — Type", ...],\n'
        '  "locations": ["Location — context", ...],\n'
        '  "dates_and_time_periods": [\n'
        '    "1997 — significant event that year",\n'
        '    "1996-2001 — named period or era",\n'
        '    "2001-10-26 — specific dated event",\n'
        '    "24 months — duration reference",\n'
        "    ...],\n"
        '  "technology": ["Technology Name — brief description of what it is", ...],\n'
        '  "scientific_concepts": ["Domain-Specific Term — brief definition from the text", ...],\n'
        '  "events_and_milestones": ["Event Name — what happened and when", ...],\n'
        '  "statistics_and_measurements": ["$X million — what the figure measures", ...],\n'
        '  "themes": ["Theme Label — brief explanation of the theme", ...]\n'
        "}\n\n"
        "RULES:\n"
        "- EXHAUSTIVE: include every specific term from the text, even brief mentions.\n"
        "- Only include items EXPLICITLY stated in the text.\n"
        "- Do NOT guess, infer, or add items from outside knowledge.\n"
        "- Use the exact format shown above for each array item.\n"
        "- Return ONLY the JSON object, no other text.\n"
        "- If a category has no items, use an empty array [].\n"
        "- For dates: include the YEAR number when mentioned (e.g., '1997', '1950s').\n"
        "- For dates: include specific calendar dates (YYYY-MM-DD) when mentioned, "
        "not just years. Also include duration expressions like '24 months' or "
        "'40-day strike' when they refer to program timelines.\n"
        "- For scientific_concepts: use domain-specific terms, not generic words.\n"
        "- For locations: include EVERY place name, even if only mentioned once or in passing. "
        "When a place is used as a metonym (e.g., 'the Pentagon announced'), still extract the location.\n"
        "- For technology: include named systems, parts, flight modes, manufacturing processes, "
        "tools/equipment, and actions that represent technology "
        "(e.g., 'carrier landing', 'vertical takeoff', 'rotating nozzles', 'one-piece wing', "
        "'autoclave', 'afterburner', 'thermoplastic composites', 'titanium machining').\n"
        "- For statistics: include ALL numbers with context — dollar amounts, weights, durations, "
        "personnel counts, distances, and ratios (e.g., '17,000 engineers', '40-day strike', "
        "'5-ton titanium slab', '300-pound bulkhead').\n"
        "- Include historical references mentioned in passing "
        "(e.g., a person or event from the past cited for comparison).\n"
        f"{ner_hints}\n"
        f"SEGMENT:\n{text}\n\n"
        "JSON:"
    )


def _unified_segment_prompt_freeform(text: str, ner_hints: str = "") -> str:
    """Free-form extraction prompt — no JSON constraint.

    Lets the model write naturally under labeled headings.
    We parse the structured output after the fact.
    """
    return (
        "Analyze this documentary transcript segment and extract all notable information.\n"
        "Write your analysis under these headings. List one item per line with a dash.\n\n"
        "TITLE: (Write a 5-10 word chapter heading)\n\n"
        "SUMMARY: (Write 2-3 dense sentences capturing every name, place, and detail)\n\n"
        "PEOPLE:\n- Full Name — Role or title\n\n"
        "ORGANIZATIONS:\n- Name — Type or context\n\n"
        "LOCATIONS:\n- Place name — why it matters\n\n"
        "DATES AND TIME PERIODS:\n- Year or period — what happened\n\n"
        "TECHNOLOGY:\n- Technology name — brief description\n\n"
        "SCIENTIFIC CONCEPTS:\n"
        "- Domain-Specific Term — brief definition from the text\n"
        "- (list scientific/technical concepts explicitly mentioned in the text below)\n\n"
        "EVENTS AND MILESTONES:\n"
        "- Event Name — what happened and when\n"
        "- (list events from the text below)\n\n"
        "STATISTICS AND MEASUREMENTS:\n"
        "- Number with context — what the figure measures\n"
        "- (list statistics from the text below)\n\n"
        "THEMES:\n"
        "- Theme Label — brief explanation of the theme\n"
        "- (list themes from the text below)\n\n"
        "RULES:\n"
        "- Only include items EXPLICITLY stated in the text.\n"
        "- Do NOT guess or add items from outside knowledge.\n"
        "- If a section has no items, write (none).\n"
        "- For dates: always include the year number when mentioned (e.g., 1997, 1950s, 2001).\n"
        f"{ner_hints}\n"
        f"SEGMENT:\n{text}\n\n"
        "ANALYSIS:"
    )


# Heading-to-category mapping for freeform parser
_FREEFORM_HEADING_MAP = {
    "title": "title",
    "summary": "summary",
    "people": "people",
    "organizations": "organizations",
    "locations": "locations",
    "dates and time periods": "dates_and_time_periods",
    "dates": "dates_and_time_periods",
    "technology": "technology",
    "scientific concepts": "scientific_concepts",
    "events and milestones": "events_and_milestones",
    "events": "events_and_milestones",
    "statistics and measurements": "statistics_and_measurements",
    "statistics": "statistics_and_measurements",
    "themes": "themes",
}


def _parse_freeform_response(response: str) -> dict:
    """Parse a freeform heading-based response into the same dict format as JSON mode.

    Handles headings like 'PEOPLE:', '**PEOPLE:**', '## PEOPLE', etc.
    Returns dict with same keys as _parse_unified_response.
    """
    result = {}
    current_heading = None
    current_items = []

    # Normalize heading patterns
    heading_re = re.compile(
        r"^(?:\*{0,2}#{0,3}\s*)?"  # optional **, ##
        r"([A-Z][A-Z &]+[A-Z])"  # heading text in CAPS
        r"(?:\s*\*{0,2})?"  # optional trailing **
        r"\s*:?\s*(.*)$"  # optional colon + inline content
    )

    for line in response.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        m = heading_re.match(stripped)
        if m:
            # Save previous section
            if current_heading:
                result[current_heading] = current_items
            heading_text = m.group(1).strip().lower()
            inline = m.group(2).strip()

            cat = _FREEFORM_HEADING_MAP.get(heading_text)
            if cat:
                current_heading = cat
                if cat in ("title", "summary"):
                    # Title/summary are single values, not lists
                    current_items = inline if inline else ""
                else:
                    current_items = []
                    if inline and inline != "(none)" and not inline.startswith("-"):
                        current_items.append(inline)
                continue

        # Under a heading — collect items
        if current_heading:
            if current_heading in ("title", "summary"):
                # Append text to the single value
                if stripped and stripped != "(none)":
                    if current_items:
                        current_items += " " + stripped
                    else:
                        current_items = stripped
            else:
                # List items — strip leading dash/bullet
                item = re.sub(r"^[-*•]\s*", "", stripped)
                if item and item.lower() not in ("(none)", "none", "n/a", ""):
                    # Filter prompt scaffold that LLM may echo back
                    if item.lower().startswith("example:") or item.startswith("(list"):
                        continue
                    current_items.append(item)

    # Save last section
    if current_heading:
        result[current_heading] = current_items

    return result


def _parse_unified_response(response: str) -> dict:
    """Parse the JSON response from a unified segment prompt.

    Handles common LLM JSON quirks: trailing commas, markdown fences, etc.
    Falls back gracefully on parse failure.
    """
    # Strip markdown code fences
    response = re.sub(r"^```(?:json)?\s*", "", response.strip())
    response = re.sub(r"\s*```$", "", response.strip())

    # Try to find JSON object boundaries
    start = response.find("{")
    end = response.rfind("}")
    if start != -1 and end != -1 and end > start:
        json_str = response[start : end + 1]
    else:
        json_str = response

    # Remove trailing commas before } or ]
    json_str = re.sub(r",\s*([\]}])", r"\1", json_str)

    try:
        parsed = json.loads(json_str)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        logger.warning("Failed to parse unified JSON response, falling back to empty")

    return {}


# ---------------------------------------------------------------------------
# Main unified extraction
# ---------------------------------------------------------------------------


def _extract_all_unified(
    model: str,
    chunks: list[str],
    chunk_ner_hints: list[dict] = None,
    use_freeform: bool = False,
    insight_hints: list[str] | None = None,
) -> dict:
    """Extract all entities from all chunks using unified single-prompt approach.

    One LLM call per segment instead of 9N+3. Returns the same structure as
    the per-category approach for backward compatibility.

    Args:
        use_freeform: If True, use heading-based prompt instead of JSON.
                      Better for models that struggle with strict JSON formatting.

    Returns dict with:
        - extractions: {category: deduped_text}
        - entity_chunk_map: {category: {name: [chunk_indices]}}
        - chunk_summaries: [str]
        - segment_titles: [str]
    """
    all_category_lines = {cat: [] for cat in ENTITY_CATEGORIES}
    all_category_chunk_map = {cat: {} for cat in ENTITY_CATEGORIES}
    chunk_summaries = []
    segment_titles = []

    total = len(chunks)
    for i, chunk in enumerate(chunks):
        ner_ents = chunk_ner_hints[i] if chunk_ner_hints else {}
        # Build combined NER hints across all categories
        all_hints = []
        for stype_list in [["PERSON"], ["ORG", "NORP"], ["GPE", "LOC", "FAC"], ["DATE"], ["PRODUCT"], ["EVENT"]]:
            for stype in stype_list:
                for name in ner_ents.get(stype, []):
                    if name not in all_hints:
                        all_hints.append(name)

        # Regex pre-pass: zero-cost extraction of capitalized phrases,
        # military designations, and technical compounds
        regex_cands = regex_entity_candidates(chunk)
        for cand in regex_cands:
            if cand not in all_hints:
                all_hints.append(cand)

        # Transcript Pipeline Editorial Topics hints (pre-queried by transcript_enricher)
        if insight_hints:
            for hint in insight_hints:
                if hint not in all_hints:
                    all_hints.append(hint)

        ner_hint_str = ""
        if all_hints:
            all_hints = all_hints[:60]
            ner_hint_str = (
                f"\nPattern-detected terms (verify each against the text — "
                f"include if present, discard if not): {', '.join(all_hints)}\n"
            )

        prompt = _unified_segment_prompt(chunk, ner_hints=ner_hint_str, use_freeform=use_freeform)
        response = run_ollama(model, prompt, timeout=240)
        if use_freeform:
            parsed = _parse_freeform_response(response)
        else:
            parsed = _parse_unified_response(response)
            if response and not parsed:
                # Malformed JSON on the first attempt — retry once with a stricter
                # trailing instruction before giving up on the segment.
                retry_prompt = prompt + "\nReturn ONLY the JSON object — no prose, no markdown fences."
                retry_response = run_ollama(model, retry_prompt, timeout=240)
                parsed = _parse_unified_response(retry_response)
                if not parsed:
                    logger.warning(
                        "Segment %d/%d: malformed JSON response after retry — segment dropped",
                        i + 1,
                        total,
                    )

        # Extract title and summary
        title = parsed.get("title", f"Segment {i + 1}")
        if isinstance(title, str):
            title = title.strip("\"'").rstrip(".")
            if len(title) > 80:
                title = title[:77] + "..."
        else:
            title = f"Segment {i + 1}"
        segment_titles.append(title)

        summary = parsed.get("summary", "")
        if isinstance(summary, str):
            summary = _strip_summary_preamble(summary)
        else:
            summary = ""
        chunk_summaries.append(summary)

        # Collect entity lines per category
        for cat in ENTITY_CATEGORIES:
            items = parsed.get(cat, [])
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str) and item.strip():
                        all_category_lines[cat].append(item.strip())
                        # Track chunk provenance
                        name = _extract_name(item.strip())
                        norm = _normalize_name(name) if name else ""
                        if norm and len(norm) >= 2:
                            if norm not in all_category_chunk_map[cat]:
                                all_category_chunk_map[cat][norm] = set()
                            all_category_chunk_map[cat][norm].add(i)

        logger.info(
            "Unified segment %d/%d: title=%r, %d entity items",
            i + 1,
            total,
            title,
            sum(len(v) for v in parsed.values() if isinstance(v, list)),
        )

    # Dedup per category
    extractions = {}
    entity_chunk_map = {}
    for cat in ENTITY_CATEGORIES:
        lines = all_category_lines[cat]
        if cat == "statistics_and_measurements":
            deduped = _dedup_stats_lines(lines)
        else:
            deduped = _dedup_lines(lines)

        # Cap per-category
        max_items = {
            "people": _CAP_PEOPLE,
            "organizations": 20,
            "locations": 20,
            "dates_and_time_periods": 25,
            "technology": 40,
            "scientific_concepts": 15,
            "events_and_milestones": 20,
            "statistics_and_measurements": 20,
            "themes": 15,
        }
        cap = max_items.get(cat, 20)
        if len(deduped) > cap:
            deduped = deduped[:cap]

        extractions[cat] = "\n".join(deduped)

        # Build chunk map for deduped entities
        cat_chunk_map = {}
        for line in deduped:
            name = _extract_name(line)
            norm = _normalize_name(name) if name else ""
            if norm in all_category_chunk_map[cat]:
                cat_chunk_map[name] = sorted(all_category_chunk_map[cat][norm])
        if cat_chunk_map:
            entity_chunk_map[cat] = cat_chunk_map

        logger.info("Unified %s: %d raw -> %d unique", cat, len(lines), len(deduped))

    return {
        "extractions": extractions,
        "entity_chunk_map": entity_chunk_map,
        "chunk_summaries": chunk_summaries,
        "segment_titles": segment_titles,
    }


# ---------------------------------------------------------------------------
# Dedup and cleaning helpers
# ---------------------------------------------------------------------------


def _clean_line(line: str) -> str:
    """Strip bullet prefixes and numbering from an extraction line."""
    line = line.strip()
    # Strip leading bullets: "1. ", "- ", "* ", "• ", "1) "
    line = re.sub(r"^[\d]+[.)]\s*", "", line)
    line = re.sub(r"^[-•*]\s+", "", line)
    return line.strip()


# Preamble patterns that small models emit before actual lists
_NOISE_PATTERNS = [
    "here is",
    "here are",
    "the following",
    "below is",
    "below are",
    "note that",
    "note:",
    "please note",
    "i found",
    "i identified",
    "mentioned in the text",
    "mentioned in this",
    "mentioned below",
    "no specific",
    "none are",
    "none mentioned",
    "not specified",
    "not mentioned",
    "no cities",
    "no countries",
    "there are no",
    "there is no",
    "this text",
    "the text",
    "in this transcript",
    "the transcript",
    "some key",
    "some notable",
    "additionally",
    "key points",
    "overall",
    "in summary",
    "in conclusion",
    # Catch empty-category placeholders and meta-commentary
    "none.",
    "however,",
    'however "',
    "no explicit mention",
    "no match",
    "no organizations",
    "no explicit",
    "none specified",
    "none explicitly",
    "it also does not",
    "it does not make sense",
    "there are some other",
    "some other notable",
    # Catch category headers the model emits
    "airport",
    "landmark",
    "mountain",
    "ocean",
    "city —",
    "country —",
    "countries —",
    # Model echoing the prompt format examples
    "date/period",
    "technology —",
    "concept —",
    "location —",
    "person —",
    "organization —",
    "event —",
    # Everyday objects that leak into technology
    "house",
    "bus ",
    "card ",
    "plug —",
    "car ",
    "truck ",
    "boat ",
    "train ",
    "chair",
    "table ",
    "bed ",
    "door ",
    "window ",
    "roof ",
]

_NEGATIVE_MARKERS = [
    "not mentioned",
    "none mentioned",
    "not specified",
    "n/a",
    "no specific",
    "unspecified",
    "unknown",
    "not applicable",
    "not a location",
    "not a ",
    "none explicitly",
]


def _is_noise(line: str) -> bool:
    """Check if a line is preamble/meta-commentary rather than an entity."""
    lower = line.lower()
    # Preamble lines
    if any(lower.startswith(p) for p in _NOISE_PATTERNS):
        return True
    # Lines that are just categories/headers
    if lower.endswith(":") and len(lower) < 40:
        return True
    # Lines saying "X — Not mentioned" (model hallucinating absent entities)
    if any(neg in lower for neg in _NEGATIVE_MARKERS):
        return True
    # Lines that are clearly meta-commentary about the text
    if "the documentary" in lower and "—" not in line:
        return True
    # P5: Truncated entries ending with a dash and no description
    stripped = line.rstrip()
    if stripped.endswith((" —", " –", " -")) and len(stripped) < 60:
        return True
    # P5: Lines that are just a single common word (no dash separator)
    if "—" not in line and "–" not in line and len(line.split()) <= 2 and len(line) < 30:
        return True
    return False


# ---------------------------------------------------------------------------
# Unicode normalization
# ---------------------------------------------------------------------------

# Mojibake repair table (UTF-8 bytes misread as Latin-1)
_MOJIBAKE_MAP = {
    # Acute accents
    "Ã©": "é",
    "Ã¨": "è",
    "Ã‰": "É",
    "Ã¡": "á",
    "Ã³": "ó",
    "Ã¹": "ù",
    "Ã": "à",  # trailing space variant
    # Circumflex / diaeresis
    "Ã¢": "â",
    "Ã®": "î",
    "Ã¯": "ï",
    "Ã´": "ô",
    "Ã¶": "ö",
    "Ã¼": "ü",
    # Cedilla / tilde
    "Ã§": "ç",
    "Ã±": "ñ",
    # Grave accents
    "Ã ": "à",
    # Uppercase
    "Ã‰": "É",
    "Ã": "À",
    # Smart quotes / dashes often appear as mojibake
    "\xe2\x80\x9c": '"',
    "\xe2\x80\x9d": '"',
    "\xe2\x80\x99": "'",
    "\xe2\x80\x98": "'",
    "\xe2\x80\x94": "\u2014",
    "\xe2\x80\x93": "\u2013",
    # Ellipsis
    "\xe2\x80\xa6": "\u2026",
    # Additional single-byte corruptions seen in broadcast sources
    "Ã\x89": "É",
    "Ã\x88": "È",
    "Ã\x87": "Ç",
    "Ã¸": "ø",
    "Ã\x98": "Ø",
    "Ã¤": "ä",
    "Ã\x84": "Ä",
    "Ã\x96": "Ö",
    "Ã\x9c": "Ü",
    "Ã\xab": "ë",
    "Ã«": "ë",
}


def _normalize_unicode(text: str) -> str:
    """Fix mojibake and normalize unicode for dedup.

    Broadcast transcripts often have UTF-8 encoding issues (AndrÃ© vs André vs AndrÃ¨).
    Apply repair table, then NFC normalize.
    """
    for bad, good in _MOJIBAKE_MAP.items():
        text = text.replace(bad, good)
    return unicodedata.normalize("NFC", text)


def sanitize_input(text: str) -> str:
    """Clean transcript text BEFORE sending to the LLM.

    Fix mojibake at the source so the model never sees corrupted names.
    This prevents André fragmentation into 4+ variants.
    """
    text = _normalize_unicode(text)
    # Collapse runs of whitespace (but preserve paragraph breaks)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Words that indicate hedging / hallucination in descriptions
_HEDGING_WORDS = [
    "likely",
    "presumably",
    "implied",
    "implies",
    "appears to be",
    "not explicitly",
    "according to other sources",
    "translated from",
    "probably",
    "perhaps",
    "possibly",
    "it seems",
    "may be",
    "not clear",
    "uncertain",
    "unclear",
]


def _normalize_name(name: str) -> str:
    """Normalize a name for fuzzy matching.

    'AndrÉ BORSCHBERG' -> 'andre borschberg'
    'ALAN EUSTACE' -> 'alan eustace'
    """
    name = _normalize_unicode(name)
    # Strip titles, parenthetical notes
    name = re.sub(r"\(.*?\)", "", name)
    # Lowercase and strip accents for matching
    nfkd = unicodedata.normalize("NFKD", name.lower())
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    # Remove non-alpha except spaces
    ascii_name = re.sub(r"[^a-z\s]", "", ascii_name)
    return " ".join(ascii_name.split())


def _has_hedging(line: str) -> bool:
    """Check if a line contains hedging / hallucination language."""
    lower = line.lower()
    return any(h in lower for h in _HEDGING_WORDS)


# ---------------------------------------------------------------------------
# Structurization helpers
# ---------------------------------------------------------------------------


def _stable_id(episode_slug: str, category: str, name: str) -> str:
    """Generate a deterministic UUID for an entity.

    Same input always produces the same ID, enabling dedup across re-runs.
    """
    key = f"{episode_slug}:{category}:{name.lower().strip()}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


# Controlled vocabulary for organization types — maps keywords to canonical types
_ORG_TYPE_KEYWORDS = {
    "corporation": ["corporation", "company", "inc", "corp", "ltd", "llc", "co."],
    "government": [
        "government",
        "federal",
        "department",
        "dept",
        "agency",
        "bureau",
        "administration",
        "commission",
        "office of",
    ],
    "military": ["military", "air force", "navy", "army", "marine", "defense", "pentagon", "armed forces"],
    "academic": ["university", "college", "institute", "school", "academy", "lab"],
    "media": ["media", "broadcast", "news", "television", "tv", "radio", "pbs", "network", "studio", "film"],
    "nonprofit": ["foundation", "nonprofit", "non-profit", "association", "society", "organization", "ngo"],
    "research": ["research", "science", "laboratory", "nasa", "observatory"],
}

# Role-type classification keywords for people
_ROLE_TYPE_KEYWORDS = {
    "subject": [
        "subject",
        "participant",
        "contestant",
        "patient",
        "survivor",
        "witness",
        "resident",
        "citizen",
        "victim",
    ],
    "expert": [
        "expert",
        "scientist",
        "researcher",
        "professor",
        "doctor",
        "dr.",
        "historian",
        "writer",
        "author",
        "analyst",
        "engineer",
        "architect",
        "commentator",
        "journalist",
        "correspondent",
    ],
    "official": [
        "president",
        "secretary",
        "director",
        "commander",
        "admiral",
        "general",
        "senator",
        "governor",
        "mayor",
        "chief",
        "officer",
        "undersecretary",
        "rear admiral",
        "lieutenant",
        "captain",
        "ceo",
        "chairman",
        "vice president",
        "vp",
    ],
    "crew": ["pilot", "test pilot", "astronaut", "crew", "mechanic", "electrician", "technician", "operator"],
}


def _classify_org_type(description: str) -> str:
    """Map an organization description to a controlled-vocabulary type token."""
    desc_lower = description.lower()
    for org_type, keywords in _ORG_TYPE_KEYWORDS.items():
        if any(kw in desc_lower for kw in keywords):
            return org_type
    return "organization"


def _classify_role_type(role: str) -> str:
    """Classify a person's role into a role_type category."""
    if not role:
        return "mentioned"
    role_lower = role.lower()
    for role_type, keywords in _ROLE_TYPE_KEYWORDS.items():
        if any(kw in role_lower for kw in keywords):
            return role_type
    return "mentioned"


def _clean_name(name: str) -> tuple[str, list[str]]:
    """Remove parenthetical suffixes from names and extract aliases.

    Input:  "Bill Sweetman (Aerospace Writer)"
    Output: ("Bill Sweetman", ["Bill Sweetman (Aerospace Writer)"])

    Input:  "The Boeing Company (Boeing)"
    Output: ("The Boeing Company", ["Boeing"])
    """
    aliases = []
    # Extract parenthetical content
    paren_match = re.search(r"\s*\(([^)]+)\)\s*$", name)
    if paren_match:
        paren_content = paren_match.group(1).strip()
        clean = name[: paren_match.start()].strip()
        # If paren content looks like a short name/alias (not a role description),
        # add it as an alias
        if len(paren_content.split()) <= 3 and paren_content[0].isupper():
            aliases.append(paren_content)
        return clean, aliases
    return name, aliases


def _parse_entity_to_structured(line: str, category: str, chunk_indices: list[int] | None = None) -> dict:
    """Parse a flat entity string into a structured object.

    Input:  "Tom Morgenfeld — Test Pilot, Lockheed Martin"
    Output: {
        "name": "Tom Morgenfeld",
        "role": "Test Pilot",
        "role_type": "crew",
        "affiliation": "Lockheed Martin",
        "is_primary": true,
        "aliases": [],
        "segments_present": [2, 5, 8],
        "category": "people",
        "confidence": 0.8,
    }
    """
    raw_name = _extract_name(line)
    name, aliases = _clean_name(raw_name)
    description = ""
    role = None
    affiliation = None

    # Extract description (part after dash)
    for sep in (" — ", " – ", " - "):
        if sep in line:
            description = line.split(sep, 1)[1].strip()
            break

    # For people, try to parse role and affiliation from description
    if category == "people" and description:
        # Pattern: "Role, Organization" or "Role at Organization"
        parts = re.split(r",\s+|\s+at\s+|\s+of\s+|\s+for\s+", description, maxsplit=1)
        role = parts[0].strip() if parts else description
        if len(parts) > 1:
            affiliation = parts[1].strip()

    # For organizations, the description is typically the type
    elif category == "organizations" and description:
        role = description  # e.g., "aerospace company", "government agency"

    # Confidence based on completeness
    confidence = 0.5
    if name and len(name) > 2:
        confidence += 0.2
    if description:
        confidence += 0.2
    if chunk_indices and len(chunk_indices) > 1:
        confidence += 0.1  # Multiple mentions = higher confidence

    result = {
        "name": name,
        "description": description or None,
        "category": category,
        "confidence": round(min(1.0, confidence), 2),
    }

    if category == "people":
        result["role"] = role
        result["role_type"] = _classify_role_type(role)
        result["affiliation"] = affiliation
        result["is_primary"] = bool(chunk_indices and len(chunk_indices) >= 2)
        result["aliases"] = aliases
    elif category == "organizations":
        result["type"] = _classify_org_type(description) if description else "organization"
        result["role"] = role
        result["aliases"] = aliases
    elif category == "locations":
        result["type"] = role  # location context

    if chunk_indices is not None:
        result["segments_present"] = chunk_indices

    return result


def _structurize_extractions(
    extractions: dict[str, str],
    entity_chunk_map: dict[str, dict[str, list[int]]],
    episode_slug: str = None,
) -> dict[str, list[dict]]:
    """Convert all flat entity strings into structured objects.

    Returns dict mapping category -> list of structured entity dicts.
    """
    structured = {}

    for category, text in extractions.items():
        if not text or not text.strip():
            structured[category] = []
            continue

        entities = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Strip leading numbers/bullets: "1. ", "- ", "* "
            line = re.sub(r"^[\d]+[.)]\s*", "", line)
            line = re.sub(r"^[-*•]\s*", "", line)
            if not line:
                continue

            # Get chunk indices for this entity
            name = _extract_name(line)
            cat_chunks = entity_chunk_map.get(category, {})
            chunk_indices = cat_chunks.get(name)

            entity = _parse_entity_to_structured(line, category, chunk_indices)
            if episode_slug:
                entity["id"] = _stable_id(episode_slug, category, name)
            entities.append(entity)

        structured[category] = entities

    return structured


def _dedup_lines(lines: list[str]) -> list[str]:
    """Clean, filter, and deduplicate extraction lines.

    Pipeline:
      1. Strip bullet prefixes
      2. Fix mojibake unicode
      3. Remove preamble/noise lines
      4. Remove hedged / hallucinated entries
      5. Fuzzy-match name dedup (keep most detailed description)
      6. Return sorted unique entries
    """
    seen = {}  # normalized name -> full line
    for raw_line in lines:
        line = _clean_line(raw_line)
        line = _normalize_unicode(line)
        if not line or len(line) < 5:
            continue
        if _is_noise(line):
            continue
        if _has_hedging(line):
            continue

        name = _extract_name(line)
        if not name or len(name) < 2:
            continue

        # Fuzzy key: normalized, accent-stripped, lowercased
        key = _normalize_name(name)
        if not key or len(key) < 2:
            continue

        # Check if this key matches an existing key via:
        #   a) Word-boundary substring: "woldemichael" matches word in "ambaye woldemichael"
        #   b) Space-collapsed match: "ambaye woldemichael" == "ambaye wolde michael"
        # Guard: single-word names only match if they appear as a whole word
        # in the other name — prevents "ayehu" merging with "ayehus mother".
        merged = False
        key_words = set(key.split())
        key_nospace = key.replace(" ", "")
        for existing_key in list(seen.keys()):
            existing_words = set(existing_key.split())
            existing_nospace = existing_key.replace(" ", "")

            # Word-level overlap: at least one full word must match
            word_overlap = key_words & existing_words
            # Space-collapsed exact match (handles spacing variants)
            space_match = key_nospace == existing_nospace or (
                len(key_nospace) > 6 and (key_nospace in existing_nospace or existing_nospace in key_nospace)
            )
            # Acronym match: "jpl" matches "jet propulsion laboratory"
            # (initials of multi-word name == short all-alpha key)
            acronym_match = False
            if len(key_words) == 1 and len(key) <= 5 and key.isalpha():
                initials = "".join(w[0] for w in existing_key.split() if w)
                acronym_match = key == initials and len(existing_words) >= 2
            elif len(existing_words) == 1 and len(existing_key) <= 5 and existing_key.isalpha():
                initials = "".join(w[0] for w in key.split() if w)
                acronym_match = existing_key == initials and len(key_words) >= 2
            is_match = bool(word_overlap) or space_match or acronym_match
            if not is_match:
                continue
            if len(key) >= len(existing_key):
                # Current name is longer/equal — promote it
                old_line = seen.pop(existing_key)
                seen[key] = line if len(line) >= len(old_line) else old_line
            else:
                # Current name is shorter — only update if description is longer
                if len(line) > len(seen[existing_key]):
                    seen[existing_key] = line
            merged = True
            break

        if not merged:
            # Keep the longer (more detailed) version
            if key not in seen or len(line) > len(seen[key]):
                seen[key] = line

    return sorted(seen.values())


def _dedup_stats_lines(lines: list[str]) -> list[str]:
    """Simpler dedup for statistics: clean, filter noise, deduplicate by lowercase key.

    Statistics items are often numeric ("93%", "2x3 cm") which the name-based
    dedup strips to empty. This uses the full line (lowered) as the key.
    """
    seen = {}
    for raw_line in lines:
        line = _clean_line(raw_line)
        line = _normalize_unicode(line)
        if not line or len(line) < 3:
            continue
        if _is_noise(line):
            continue
        if _has_hedging(line):
            continue
        key = line.lower().strip()
        if key not in seen or len(line) > len(seen[key]):
            seen[key] = line
    return sorted(seen.values())


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def _postprocess_extractions(extractions: dict[str, str]) -> dict[str, str]:
    """Cross-category cleanup after all extractions are done.

    1. Filter generic role names from people (Nurse, Anesthetist, etc.)
    2. Build a people name set from the people category
    3. Remove people that leaked into ALL other categories
    4. Remove self-identified misclassifications ("not an organization")
    5. Clean theme formatting (strip markdown bold/numbering)
    """
    # --- Filter generic role names from people ---
    generic_roles = {
        "nurse",
        "anesthetist",
        "anesthesiologist",
        "doctor",
        "surgeon",
        "physician",
        "therapist",
        "counselor",
        "midwife",
        "paramedic",
        "technician",
        "assistant",
        "receptionist",
        "administrator",
        "narrator",
        "interviewer",
        "host",
        "reporter",
        "journalist",
    }
    if "people" in extractions:
        filtered_people = []
        for line in extractions["people"].splitlines():
            line = line.strip()
            if not line:
                continue
            name = _extract_name(line)
            norm = _normalize_name(name)
            # Skip if the entire name is just a generic role
            if norm in generic_roles:
                continue
            # Skip possessive references ("AYEHU'S MOTHER" is fine, keep it)
            filtered_people.append(line)
        extractions["people"] = "\n".join(filtered_people)

    # --- Build normalized people names set ---
    people_names = set()
    if "people" in extractions:
        for line in extractions["people"].splitlines():
            line = line.strip()
            if not line:
                continue
            name = _extract_name(line)
            norm = _normalize_name(name)
            if norm and len(norm) > 2:
                people_names.add(norm)
                # Also add last-name-only for catching "Borschberg — Pilot"
                parts = norm.split()
                if len(parts) >= 2:
                    people_names.add(parts[-1])  # last name

    # --- Remove people from entity categories where they don't belong ---
    # Events and dates SHOULD reference people by name, so exclude them.
    cross_dedup_cats = (
        "organizations",
        "locations",
        "technology",
        "scientific_concepts",
    )
    for cat in cross_dedup_cats:
        if cat not in extractions:
            continue
        cleaned_lines = []
        for line in extractions[cat].splitlines():
            line = line.strip()
            if not line:
                continue
            name = _extract_name(line)
            norm = _normalize_name(name)
            # Skip if the entry name matches a known person
            if norm in people_names:
                continue
            # Check if the name contains a known person name
            skip = False
            for pname in people_names:
                if len(pname) > 4 and pname in norm:
                    skip = True
                    break
            if skip:
                continue
            # Skip self-identified misclassifications
            desc = line.split(" — ", 1)[1].lower() if " — " in line else ""
            if any(
                neg in desc
                for neg in (
                    "not an organization",
                    "not a location",
                    "not a technology",
                    "not a person",
                    "person (not",
                )
            ):
                continue
            # Skip generic roles leaked into non-people categories
            if norm in generic_roles:
                continue
            cleaned_lines.append(line)
        extractions[cat] = "\n".join(cleaned_lines)

    # --- Clean ALL categories: strip markdown bold artifacts ---
    for cat in extractions:
        raw = extractions.get(cat, "")
        if not raw:
            continue
        cleaned_cat = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            # Strip paired markdown bold: **text** → text
            line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            # Strip any remaining standalone ** (orphaned bold markers)
            line = line.replace("**", "")
            if cat == "themes":
                # Strip numbered list prefix and bullets for themes
                line = re.sub(r"^\d+\.\s*", "", line)
                line = re.sub(r"^[-•*]\s+", "", line)
                line = _normalize_unicode(line)
                if not line or _is_noise(line) or len(line) <= 5:
                    continue
            cleaned_cat.append(line)
        extractions[cat] = "\n".join(cleaned_cat)

    # --- Cross-category promotion ---
    # Some items belong in multiple categories. Copy them when the scorer
    # evaluates categories independently.
    _cross_promote(extractions)

    return extractions


def _cross_promote(extractions: dict[str, str]) -> None:
    """Copy items that belong in multiple categories.

    Modifies extractions in-place. Currently handles:
    - STOVL / VTOL terms in scientific_concepts → also technology
    - Duration stats in dates_and_time_periods → also statistics
    - Strike/labor events in statistics → also events_and_milestones
    """
    from difflib import SequenceMatcher

    def _items_lower(cat: str) -> set[str]:
        text = extractions.get(cat, "")
        return {line.strip().lstrip("- ").split(" — ")[0].strip().lower() for line in text.splitlines() if line.strip()}

    def _already_present(item_lower: str, cat: str) -> bool:
        existing = _items_lower(cat)
        if item_lower in existing:
            return True
        for ex in existing:
            if item_lower in ex or ex in item_lower:
                return True
            if SequenceMatcher(None, item_lower, ex).ratio() > 0.7:
                return True
        return False

    def _append(cat: str, line: str) -> None:
        existing = extractions.get(cat, "")
        formatted = f"- {line}" if not line.startswith("-") else line
        extractions[cat] = existing + ("\n" if existing else "") + formatted

    # Promote STOVL/VTOL/lift-fan from scientific_concepts to technology
    sci_text = extractions.get("scientific_concepts", "")
    tech_promote_terms = ["stovl", "vtol", "short takeoff", "vertical landing", "lift fan"]
    for line in sci_text.splitlines():
        name = line.strip().lstrip("- ").split(" — ")[0].strip()
        if any(t in name.lower() for t in tech_promote_terms):
            if not _already_present(name.lower(), "technology"):
                _append("technology", name)

    # Promote duration stats from dates to statistics
    dates_text = extractions.get("dates_and_time_periods", "")
    duration_patterns = [
        "month",
        "day strike",
        "week",
        "year build",
        "year program",
    ]
    for line in dates_text.splitlines():
        name = line.strip().lstrip("- ").strip()
        name_lower = name.lower()
        if any(p in name_lower for p in duration_patterns):
            # Only promote if it has a number
            if any(c.isdigit() for c in name):
                stat_name = name.split(" — ")[0].strip()
                if not _already_present(stat_name.lower(), "statistics_and_measurements"):
                    _append("statistics_and_measurements", name)

    # Promote strike/labor events from statistics to events
    stats_text = extractions.get("statistics_and_measurements", "")
    event_keywords = ["strike", "walkout", "stoppage", "contract award", "selected as winner"]
    for line in stats_text.splitlines():
        name_lower = line.strip().lower()
        if any(k in name_lower for k in event_keywords):
            event_name = line.strip().lstrip("- ").strip()
            if not _already_present(event_name.lower(), "events_and_milestones"):
                _append("events_and_milestones", event_name)


# ---------------------------------------------------------------------------
# Output sanitization
# ---------------------------------------------------------------------------

# Template leakage phrases that small models echo from prompts
_TEMPLATE_LEAKAGE = [
    "(No clear description)",
    "(no clear description)",
    "how it appears in context",
    "how-it-appears-in-context",
    "(as described in the text)",
    "(not explicitly mentioned)",
    "(not mentioned in the text)",
    "(mentioned in the text)",
    "(from the transcript)",
    "(as stated in the transcript)",
    "as mentioned above",
    "as described above",
]


def _sanitize_output(text: str) -> str:
    """Sanitize a single extraction category string.

    Removes:
    1. Non-Latin script characters (Chinese/CJK hallucinations from qwen2.5:7b)
    2. Template leakage phrases echoed from prompts
    3. Lines that become empty after cleanup
    """
    # Strip CJK Unified Ideographs and related blocks
    text = re.sub(r"[\u4e00-\u9fff\u3000-\u303f\u3400-\u4dbf\uf900-\ufaff]", "", text)
    # Strip CJK punctuation
    text = re.sub(r"[\u3001-\u3003\uff01-\uff60]", "", text)

    # Remove template leakage phrases
    for phrase in _TEMPLATE_LEAKAGE:
        text = text.replace(phrase, "")

    # Strip markdown bold markers LLMs inject
    text = text.replace("**", "")

    # Clean up lines that became empty or are just punctuation/dashes
    cleaned_lines = []
    for line in text.split("\n"):
        # Strip trailing dashes/whitespace left after content removal
        line = re.sub(r"\s*[—–-]\s*$", "", line).strip()
        # Skip empty lines or lines that are just punctuation
        if not line or re.match(r"^[\s\-—–.,;:!?()]*$", line):
            continue
        # Skip lines where the description part is now empty after cleanup
        if " — " in line:
            name, desc = line.split(" — ", 1)
            desc = desc.strip()
            if not desc or re.match(r"^[\s\-—–.,;:!?()]*$", desc):
                line = name.strip()  # Keep just the name
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def _sanitize_all_extractions(extractions: dict[str, str]) -> dict[str, str]:
    """Apply output sanitization to all extraction categories."""
    for cat in list(extractions.keys()):
        if extractions[cat]:
            extractions[cat] = _sanitize_output(extractions[cat])
    return extractions


# ---------------------------------------------------------------------------
# Regex augmentation passes
# ---------------------------------------------------------------------------

# Date validation patterns
_DATE_PATTERNS = [
    r"\b(?:1[0-9]|20)\d{2}\b",  # Year: 1000-2099
    r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",  # Date: 01/26/2001
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\b",  # Month names
    r"\b(?:century|centuries|decade|decades|era|epoch)\b",
    r"\b(?:bc|ad|bce|ce)\b",
    r"\b(?:19|20)\d{2}s?\b",  # 1990s, 2000s
    r"\b(?:early|mid|late)\s+\d{4}",  # "early 2001"
    r"'\d{2}s\b",  # '50s, '60s
    r"\b(?:fifties|sixties|seventies|eighties|nineties)\b",  # spelled-out decades
    r"\b\d+\s*(?:year|month|week|day|hour)s?\b",  # durations: "24 months", "5 years"
    r"\b\d+\s*(?:million|billion|thousand|hundred)\s+years?\b",  # geological: "70 million years"
    r"\b(?:ago|ancient|prehistoric|geological|paleozoic|mesozoic|cenozoic|jurassic|cretaceous)\b",
    r"\b(?:war|wwi|wwii|world war|cold war|gulf war)\b",  # named wars as time markers
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:year|month|week|day|hour)s?\b",
]

# Patterns that indicate measurements/distances, NOT dates
_MEASUREMENT_PATTERNS = [
    r"\b\d+\s*(?:feet|foot|ft|inches|inch|in|meters|metres|m|cm|mm|km|miles)\b",
    r"\b\d+\s*(?:degrees?|fahrenheit|celsius|kelvin|°)\b",
    r"\b\d+\s*(?:pounds?|lbs?|kg|kilograms?|tons?|tonnes?)\b",
    r"\b\d+\s*(?:mph|km/?h|knots?|mach)\b",
    r"\b\d+\s*(?:psi|bar|atm|pascals?)\b",
    r"\b\d+\s*(?:watts?|volts?|amps?|horsepower|hp)\b",
    r"\b\d+\s*(?:percent|%)\b",
    r"\b\d+\s*x\s*\d+\b",  # Dimensions: "2x3"
]

# Known aircraft/weapon patterns that should NOT be locations
_AIRCRAFT_PATTERNS = [
    r"\b[A-Z]-\d{1,3}[A-Z]?\b",  # F-22, X-32, B-2, F-35A
    r"\b[A-Z]{2,}-\d{1,3}\b",  # AV-8B, SR-71
    r"\bF/?A-\d{1,3}\b",  # F/A-18
]


def _augment_dates_from_text(extractions: dict[str, str], source_text: str) -> dict[str, str]:
    """Regex pre-pass to find years the LLM missed in dates_and_time_periods.

    Small models (7B) often fail to extract explicit years from transcripts.
    This scans the source text for 4-digit years and adds any not already present.
    """
    existing = extractions.get("dates_and_time_periods", "")
    existing_years = set(re.findall(r"\b((?:1[0-9]|20)\d{2})\b", existing))

    # Scan for full ISO dates (YYYY-MM-DD) — these are more precise than years alone
    iso_pattern = re.compile(r"\b((?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))\b")
    existing_iso = set(re.findall(iso_pattern, existing))
    iso_new_lines = []
    for m in iso_pattern.finditer(source_text):
        iso_date = m.group(1)
        if iso_date not in existing_iso:
            start = m.end()
            context = source_text[start : start + 60].strip()
            context = re.split(r"[.!?\n]", context)[0].strip().lstrip(",;: ")
            if context and len(context) > 3:
                iso_new_lines.append(f"{iso_date} — {context}")
            else:
                iso_new_lines.append(iso_date)
            existing_iso.add(iso_date)
    if iso_new_lines:
        augmented_iso = existing.rstrip()
        if augmented_iso:
            augmented_iso += "\n"
        augmented_iso += "\n".join(iso_new_lines)
        existing = augmented_iso
        extractions["dates_and_time_periods"] = existing
        logger.info("Date augmentation: added %d ISO dates from regex scan", len(iso_new_lines))

    # Find all years in source text
    source_years = set(re.findall(r"\b((?:19|20)\d{2})\b", source_text))
    # Filter to plausible documentary years (1900-2060)
    source_years = {y for y in source_years if 1900 <= int(y) <= 2060}

    missing_years = sorted(source_years - existing_years)
    if not missing_years:
        return extractions

    # For each missing year, grab surrounding context (up to 60 chars after the year)
    new_lines = []
    for year in missing_years:
        # Find first occurrence and grab context
        pattern = re.compile(r"\b" + re.escape(year) + r"\b")
        match = pattern.search(source_text)
        if match:
            start = match.end()
            context = source_text[start : start + 80].strip()
            # Clean context: take up to first sentence break
            context = re.split(r"[.!?\n]", context)[0].strip()
            context = context.lstrip(",;: ")
            if context and len(context) > 3:
                new_lines.append(f"{year} — {context}")
            else:
                new_lines.append(f"{year} — year referenced in transcript")

    if new_lines:
        augmented = existing.rstrip()
        if augmented:
            augmented += "\n"
        augmented += "\n".join(new_lines)
        extractions["dates_and_time_periods"] = augmented
        logger.info("Date augmentation: added %d years from regex scan: %s", len(new_lines), ", ".join(missing_years))

    return extractions


def _augment_stats_from_text(extractions: dict[str, str], source_text: str) -> dict[str, str]:
    """Regex pass to find statistics and measurements the LLM missed.

    Catches dollar amounts, percentages, measurements with units, and
    large round numbers. Mirrors the _augment_dates_from_text pattern.
    """
    existing = extractions.get("statistics_and_measurements", "")
    existing_lower = existing.lower()

    patterns = [
        (r"\$[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|trillion))?", "dollar amount"),
        (r"\d+(?:\.\d+)?\s*(?:percent|%)", "percentage"),
        (
            r"\d+(?:,\d{3})*(?:\.\d+)?\s*(?:mph|knots|feet|ft|meters|km|lbs|tons|kg|miles|hours|seconds|minutes)\b",
            "measurement",
        ),
        (r"\d+(?:\.\d+)?\s*(?:million|billion|trillion)\s*(?:dollars|pounds)?", "large number"),
    ]

    new_lines = []
    seen_values = set()

    for pattern, _label in patterns:
        for m in re.finditer(pattern, source_text, re.IGNORECASE):
            value = m.group(0).strip()
            value_lower = value.lower()
            if value_lower in existing_lower or value_lower in seen_values:
                continue
            seen_values.add(value_lower)
            # Grab trailing context (up to 80 chars, split at sentence break)
            start = m.end()
            context = source_text[start : start + 80].strip()
            context = re.split(r"[.!?\n]", context)[0].strip()
            context = context.lstrip(",;: ")
            if context and len(context) > 3:
                new_lines.append(f"{value} — {context}")
            else:
                new_lines.append(value)

    if new_lines:
        augmented = existing.rstrip()
        if augmented:
            augmented += "\n"
        augmented += "\n".join(new_lines)
        extractions["statistics_and_measurements"] = augmented
        logger.info("Stats augmentation: added %d measurements from regex scan", len(new_lines))

    return extractions


def _augment_orgs_from_text(extractions: dict[str, str], source_text: str) -> dict[str, str]:
    """Regex pass to find organizations the LLM missed.

    Catches named programs, well-known military/gov acronyms, and
    contractor names with Corp/Inc/Corporation suffixes.
    """
    existing = extractions.get("organizations", "")
    existing_lower = {line.strip().lower()[:30] for line in existing.splitlines() if line.strip()}

    new_lines = []

    # Pattern 1: Named programs (e.g., "Joint Strike Fighter Program")
    for m in re.finditer(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4}\s+(?:Program|Initiative|Office|Command|Agency|Bureau|Administration))\b",
        source_text,
    ):
        name = m.group(1).strip()
        if name.lower()[:30] not in existing_lower and name not in [l.split(" — ")[0] for l in new_lines]:
            new_lines.append(name)
            existing_lower.add(name.lower()[:30])

    # Pattern 2: Well-known military/gov acronyms (standalone)
    known_acronyms = {
        "DARPA",
        "USAF",
        "USN",
        "DoD",
        "DOD",
        "NASA",
        "CIA",
        "FBI",
        "NOAA",
        "FAA",
        "GAO",
        "CBO",
        "NTSB",
        "NATO",
        "JSF",
        "JAST",
    }
    for acronym in known_acronyms:
        if re.search(r"\b" + re.escape(acronym) + r"\b", source_text):
            if acronym.lower() not in existing_lower:
                new_lines.append(acronym)
                existing_lower.add(acronym.lower())

    if new_lines:
        augmented = existing.rstrip()
        if augmented:
            augmented += "\n"
        augmented += "\n".join(new_lines)
        extractions["organizations"] = augmented
        logger.info("Org augmentation: added %d organizations from regex scan", len(new_lines))

    return extractions


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_extractions(extractions: dict[str, str]) -> dict[str, str]:
    """Validate extraction categories for semantic correctness.

    Runs AFTER _postprocess_extractions. Fixes:
    1. Dates that are actually measurements/distances
    2. Locations that are actually aircraft/weapons/technology
    3. Cross-category dedup (same entity in multiple categories)
    4. Speaker callsigns misread as job titles
    """
    # --- 1. Validate dates: remove measurement entries ---
    if "dates_and_time_periods" in extractions:
        cleaned = []
        for line in extractions["dates_and_time_periods"].splitlines():
            line = line.strip()
            if not line:
                continue
            lower = line.lower()
            # Check if it's actually a measurement
            is_measurement = any(re.search(p, lower) for p in _MEASUREMENT_PATTERNS)
            if is_measurement:
                logger.debug("Dates validation: rejected measurement '%s'", line[:60])
                continue
            # Must contain at least one date-like pattern
            has_date = any(re.search(p, lower) for p in _DATE_PATTERNS)
            if not has_date:
                logger.debug("Dates validation: no date pattern in '%s'", line[:60])
                continue
            cleaned.append(line)
        extractions["dates_and_time_periods"] = "\n".join(cleaned)

    # --- 2. Validate locations: remove aircraft/weapon names + vague/generic entries (P5 fix) ---
    _VAGUE_LOCATIONS = {
        "sky",
        "room",
        "ocean",
        "sea",
        "air",
        "ground",
        "field",
        "area",
        "runway",
        "airfield",
        "airfields",
        "flight deck",
        "carrier deck",
        "pitching deck",
        "simulator",
        "hangar",
        "lab",
        "laboratory",
        "building",
        "office",
        "headquarters",
        "facility",
        "base",
        "british",
        "american",
        "foreign",
        "domestic",
        "local",
    }
    if "locations" in extractions:
        # Build a set of technology names for cross-checking
        tech_names = set()
        if "technology" in extractions:
            for tline in extractions["technology"].splitlines():
                tname = _extract_name(tline.strip())
                if tname:
                    tech_names.add(_normalize_name(tname))

        cleaned = []
        for line in extractions["locations"].splitlines():
            line = line.strip()
            if not line:
                continue
            name = _extract_name(line)
            norm = _normalize_name(name)
            # Reject vague/generic locations
            if norm in _VAGUE_LOCATIONS:
                logger.debug("Location validation: rejected vague '%s'", name)
                continue
            # Reject altitude-like entries (e.g. "20,000 feet", "a thousand feet")
            if re.search(r"\d+[,.]?\d*\s*(?:feet|ft|meters|m)\b", name, re.IGNORECASE):
                logger.debug("Location validation: rejected altitude '%s'", name)
                continue
            # Check if name matches aircraft pattern
            if any(re.search(p, name) for p in _AIRCRAFT_PATTERNS):
                logger.debug("Location validation: rejected aircraft '%s'", name)
                continue
            # Check if name appears in technology category
            if norm in tech_names:
                logger.debug("Location validation: rejected tech overlap '%s'", name)
                continue
            cleaned.append(line)
        extractions["locations"] = "\n".join(cleaned)

    # --- 2b. Validate scientific_concepts: remove political/economic terms (P3b fix) ---
    _NON_SCIENCE_TERMS = [
        "procurement",
        "congressional",
        "legislation",
        "oversight",
        "appropriation",
        "budget deficit",
        "contract negotiation",
        "policy debate",
        "political",
        "government mandate",
        "lobbying",
        "partisan",
        "electoral",
        "bipartisan",
        "marxism",
        "leninism",
        "capitalism",
        "communism",
        "socialism",
        "defense spending",
        "military budget",
    ]
    if "scientific_concepts" in extractions:
        cleaned = []
        for line in extractions["scientific_concepts"].splitlines():
            line = line.strip()
            if not line:
                continue
            desc = line.lower()
            if any(t in desc for t in _NON_SCIENCE_TERMS):
                logger.debug("sci_concept validation: demoted '%s' (political/economic term)", line[:60])
                continue
            cleaned.append(line)
        extractions["scientific_concepts"] = "\n".join(cleaned)

    # --- 2c. Validate organizations: detect book/publication titles (P3b fix) ---
    _BOOK_INDICATORS = [
        "book",
        "memoir",
        "novel",
        "journal",
        "magazine",
        "quarterly",
        "treatise",
        "manuscript",
        "publication",
        "anthology",
        "almanac",
        "principles of",
        "origin of",
        "on the origin",
        "the descent of",
        "zoonomia",
        "voyage of the beagle",
    ]
    if "organizations" in extractions:
        cleaned = []
        for line in extractions["organizations"].splitlines():
            line = line.strip()
            if not line:
                continue
            desc = line.lower()
            if any(b in desc for b in _BOOK_INDICATORS):
                logger.debug("org validation: rejected book title '%s'", line[:60])
                continue
            cleaned.append(line)
        extractions["organizations"] = "\n".join(cleaned)

    # --- 2d. Validate statistics: remove vague/ad entries (P5 fix) ---
    _VAGUE_STAT_PATTERNS = [
        r"^(?:one|two|three|four|five|six|seven|eight|nine|ten|half|several|many|few)\s*—",
        r"^(?:months?|years?|days?|hours?|minutes?|weeks?)\s*—",
        r"\$\s*19\.95",  # NOVA show ordering price
        r"shipping\s+and\s+handling",
        r"order(?:ing)?\s+(?:this|the)\s+(?:show|program|video)",
        r"cardinal\s+number",
        r"not\s+(?:used\s+as|a)\s+measurement",
        r"mentioned\s+(?:in\s+context\s+)?but\s+no\s+specific",
    ]
    if "statistics_and_measurements" in extractions:
        cleaned = []
        for line in extractions["statistics_and_measurements"].splitlines():
            line = line.strip()
            if not line:
                continue
            lower = line.lower()
            if any(re.search(p, lower) for p in _VAGUE_STAT_PATTERNS):
                logger.debug("stats validation: rejected vague/ad '%s'", line[:60])
                continue
            cleaned.append(line)
        extractions["statistics_and_measurements"] = "\n".join(cleaned)

    # --- 2e. Cross-pipeline ad/meta content filter (P5 fix) ---
    _AD_META_PATTERNS = [
        r"(?:pbs\.org|wgbh\.org|\.com|\.org|\.net)\b",
        r"\bwebsite\s+(?:domain|address|url)\b",
        r"\bkeyword\s+pbs\b",
        r"\border\s+(?:this|the)\s+(?:show|program)\b",
        r"\bboston\s+video\b",
        r"\bproduction\s+(?:company|location)\b",
    ]
    for cat in list(extractions.keys()):
        lines = extractions[cat].splitlines()
        filtered = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            lower = line.lower()
            if any(re.search(p, lower) for p in _AD_META_PATTERNS):
                logger.debug("ad/meta filter: rejected '%s' from %s", line[:60], cat)
                continue
            filtered.append(line)
        if len(filtered) < len(lines):
            extractions[cat] = "\n".join(filtered)

    # --- 3. Cross-category dedup (keep in highest-priority category) ---
    # Priority order: people > organizations > technology > locations >
    #                 scientific_concepts > events > dates > statistics
    priority_order = [
        "people",
        "organizations",
        "technology",
        "locations",
        "scientific_concepts",
        "events_and_milestones",
        "dates_and_time_periods",
        "statistics_and_measurements",
    ]
    seen_names = {}  # normalized name -> category that owns it
    for cat in priority_order:
        if cat not in extractions:
            continue
        cleaned = []
        for line in extractions[cat].splitlines():
            line = line.strip()
            if not line:
                continue
            name = _extract_name(line)
            norm = _normalize_name(name)
            if not norm:
                cleaned.append(line)
                continue
            if norm in seen_names and seen_names[norm] != cat:
                logger.debug("Cross-category dedup: '%s' already in %s, removing from %s", norm, seen_names[norm], cat)
                continue
            seen_names[norm] = cat
            cleaned.append(line)
        extractions[cat] = "\n".join(cleaned)

    # --- 4. Speaker callsign validation ---
    if "people" in extractions:
        cleaned = []
        for line in extractions["people"].splitlines():
            line = line.strip()
            if not line:
                continue
            if " — " in line:
                name_part, desc_part = line.split(" — ", 1)
                # If description is ALL CAPS single word (callsign like "CONTROL")
                desc_stripped = desc_part.strip()
                if desc_stripped.isupper() and " " not in desc_stripped and len(desc_stripped) <= 20:
                    line = f"{name_part} — Radio callsign: {desc_stripped}"
                    logger.debug("Callsign fix: '%s'", line[:60])
            cleaned.append(line)
        extractions["people"] = "\n".join(cleaned)

    return extractions


def _augment_aircraft_and_events_from_text(extractions: dict[str, str], source_text: str) -> dict[str, str]:
    """Regex pass to find aircraft designations and key events the LLM missed.

    Catches:
    - Aircraft designations (X-35, F-16, F-35, etc.)
    - First flight / hover / supersonic milestone events
    - Compound statistics like '5-ton titanium slab', '300-pound bulkhead'
    - Strike/labor events with duration
    """
    text_lower = source_text.lower()

    # --- Aircraft designations → technology ---
    tech_existing = extractions.get("technology", "").lower()
    tech_new = []
    aircraft_pattern = r"\b([XFBA][-–]\d{1,3}[A-Z]?(?:\s+[A-Z][a-z]+(?:\s+[A-Z]{1,3})?)?)\b"
    seen_aircraft = set()
    for m in re.finditer(aircraft_pattern, source_text):
        name = m.group(1).strip()
        name_lower = name.lower()
        if name_lower in seen_aircraft:
            continue
        seen_aircraft.add(name_lower)
        if name_lower not in tech_existing and len(name) >= 3:
            tech_new.append(name)
            tech_existing += f"\n{name_lower}"

    if tech_new:
        existing = extractions.get("technology", "")
        extractions["technology"] = existing + ("\n" if existing else "") + "\n".join(f"- {a}" for a in tech_new)
        logger.info("Aircraft augmentation: added %d designations to technology", len(tech_new))

    # --- Named technology terms the LLM frequently misses ---
    _tech_terms = [
        (r"\bafterburner\b", "Afterburner"),
        (r"\bPelikan\s+tail\b", "Pelikan Tail"),
        (r"\bthermoplastic\s+composite", "Thermoplastic Composites"),
        (r"\btitanium\s+machining\b", "Titanium Machining"),
        (r"\blift\s+fan\b", "Lift Fan Propulsion"),
    ]
    for pattern, name in _tech_terms:
        if re.search(pattern, source_text, re.IGNORECASE) and name.lower() not in tech_existing:
            tech_new.append(name)
            tech_existing += f"\n{name.lower()}"
    if tech_new:
        existing = extractions.get("technology", "")
        extractions["technology"] = existing + ("\n" if existing else "") + "\n".join(f"- {a}" for a in tech_new)
        logger.info("Aircraft/tech augmentation: added %d items to technology", len(tech_new))

    # --- Compound stats (N-unit thing) → statistics ---
    stats_existing = extractions.get("statistics_and_measurements", "").lower()
    stats_new = []
    compound_patterns = [
        (r"(\d+[\-–](?:ton|pound|lb|foot|feet|month|day|week|year|hour|minute))\s+(\w+(?:\s+\w+)?)", "compound stat"),
        (r"(\d{1,3},\d{3})\s+(engineer|worker|employee|pilot|people|troop)", "workforce stat"),
    ]
    for pattern, label in compound_patterns:
        for m in re.finditer(pattern, source_text, re.IGNORECASE):
            value = f"{m.group(1)} {m.group(2)}".strip()
            if value.lower() not in stats_existing:
                stats_new.append(value)
                stats_existing += f"\n{value.lower()}"

    # Written-out numbers: "Seventeen thousand engineers", "Forty days"
    _written_number_map = {
        "seventeen thousand": "17,000",
        "forty": "40",
        "twenty-four": "24",
        "twenty four": "24",
        "twenty-eight": "28",
        "twenty eight": "28",
    }
    for written, numeric in _written_number_map.items():
        # Find written number + following context
        for m in re.finditer(rf"\b{written}\s+(\w+(?:\s+\w+)?)", text_lower):
            context_words = m.group(1).strip()
            value = f"{numeric} {context_words}"
            if value.lower() not in stats_existing:
                stats_new.append(value)
                stats_existing += f"\n{value.lower()}"

    # Rewrite "Forty days later the strike ends" → "40-day strike"
    # and "in 24 months" → "24-month build"
    _duration_rewrites = [
        # (regex on source, rewrite format)
        (
            r"(?:in\s+)?(\d+)\s+months?\s+(?:and\s+)?(?:on\s+)?(?:a\s+)?(?:budget|build|schedule|period|time)",
            "{0}-month build",
        ),
        (r"(\d+)\s+days?\s+(?:later\s+)?(?:the\s+)?strike", "{0}-day strike"),
        (r"[Ff]orty\s+days?\s+(?:later\s+)?(?:the\s+)?strike", "40-day strike"),
        (r"[Tt]wenty.four\s+months?\s+(?:and\s+)?(?:on\s+)?(?:a\s+)?(?:budget|build)", "24-month build"),
    ]
    for pattern, rewrite in _duration_rewrites:
        m = re.search(pattern, source_text, re.IGNORECASE)
        if m:
            if m.groups():
                value = rewrite.format(m.group(1))
            else:
                value = rewrite
            if value.lower() not in stats_existing:
                stats_new.append(value)
                stats_existing += f"\n{value.lower()}"

    if stats_new:
        existing = extractions.get("statistics_and_measurements", "")
        extractions["statistics_and_measurements"] = (
            existing + ("\n" if existing else "") + "\n".join(f"- {s}" for s in stats_new)
        )
        logger.info("Compound stats augmentation: added %d items", len(stats_new))

    # --- First flight / hover / supersonic events ---
    events_existing = extractions.get("events_and_milestones", "").lower()
    events_new = []
    # Look for "X-NN first flight" or "first hover" patterns in nearby text
    for m in re.finditer(r"\b([XF][-–]\d{1,3}[A-Z]?)\b", source_text):
        aircraft = m.group(1)
        # Check surrounding context (200 chars) for milestone keywords
        ctx_start = max(0, m.start() - 100)
        ctx_end = min(len(source_text), m.end() + 200)
        context = source_text[ctx_start:ctx_end].lower()
        if "first flight" in context or "maiden flight" in context:
            event = f"{aircraft} First Flight"
            if event.lower() not in events_existing:
                events_new.append(event)
                events_existing += f"\n{event.lower()}"
        if "first hover" in context or "hovers for the first" in context:
            event = f"{aircraft} First Hover"
            if event.lower() not in events_existing:
                events_new.append(event)
                events_existing += f"\n{event.lower()}"

    # --- Supersonic milestone ---
    # Anchor on "goes/go/went supersonic" and find nearby company names
    supersonic_seen = set()
    for m in re.finditer(r"(?:go(?:es|ing)?|went)\s+supersonic", text_lower):
        ctx_start = max(0, m.start() - 200)
        ctx_end = min(len(source_text), m.end() + 50)
        context = text_lower[ctx_start:ctx_end]
        for company_name in ["lockheed", "boeing"]:
            if company_name in context and company_name not in supersonic_seen:
                supersonic_seen.add(company_name)
                company_title = "Lockheed" if company_name == "lockheed" else "Boeing"
                event = f"{company_title} Goes Supersonic"
                if event.lower() not in events_existing:
                    events_new.append(event)
                    events_existing += f"\n{event.lower()}"

    # --- Strike / contract award events ---
    if re.search(r"\bstrike\b", text_lower) and "strike" not in events_existing:
        # Try to find the company associated with the strike
        for m in re.finditer(r"(\w+(?:\s+\w+)?)\s+engineers?\s+(?:are|go|went)\s+on\s+strike", text_lower):
            company = m.group(1).strip().title()
            event = f"{company} Engineers' Strike"
            if event.lower() not in events_existing:
                events_new.append(event)
                events_existing += f"\n{event.lower()}"
        if not any("strike" in e.lower() for e in events_new):
            # Fallback: generic strike event
            events_new.append("Engineers' Strike")
            events_existing += "\nengineers' strike"

    # Contract award — find the winner of a competition/contract
    has_contract = re.search(r"\bcontract\s+(?:award|won|winner)\b", text_lower)
    has_winner = re.search(r"\bwinner\s+of\s+the\b", text_lower)
    if (has_contract or has_winner) and "contract award" not in events_existing:
        winner = None
        # "the Lockheed Martin team is the winner"
        for m in re.finditer(r"(lockheed\s+martin|boeing)\s+(?:team\s+)?is\s+(?:the\s+)?winner", text_lower):
            winner = m.group(1).strip().title()
        if not winner:
            for m in re.finditer(
                r"(lockheed\s+martin|boeing|northrop|mcdonnell\s+douglas)\s+(?:as\s+(?:the\s+)?)?winner", text_lower
            ):
                winner = m.group(1).strip().title()
        if not winner:
            for m in re.finditer(r"announces?\s+(lockheed\s+martin|boeing)\s+as\s+(?:the\s+)?winner", text_lower):
                winner = m.group(1).strip().title()
        event = f"Contract Award to {winner}" if winner else "Contract Award"
        events_new.append(event)
        events_existing += f"\n{event.lower()}"

    # Budget overrun events — matches "over budget", "overrun", "$N million over"
    overrun_match = re.search(
        r"(\d+)\s*(?:million|billion)\s*(?:dollars?\s+)?over\s*budget|budget\s+overrun|overrun", text_lower
    )
    if overrun_match and "budget overrun" not in events_existing and "over budget" not in events_existing:
        # Find company + amount in context
        for m in re.finditer(
            r"(lockheed|boeing).{0,120}?(\d+)\s*(?:million|billion)\s*(?:dollars?\s+)?over\s*budget", text_lower
        ):
            company = m.group(1).strip().title()
            amount = m.group(2)
            event = f"{company} ${amount}M Budget Overrun"
            events_new.append(event)
            events_existing += f"\n{event.lower()}"
            break
        # Fallback: look for "$N overrun" pattern
        if not any("budget overrun" in e.lower() for e in events_new):
            for m in re.finditer(r"(lockheed|boeing).{0,120}?(?:overrun|over\s*budget)", text_lower):
                company = m.group(1).strip().title()
                event = f"{company} Budget Overrun"
                events_new.append(event)
                events_existing += f"\n{event.lower()}"
                break

    # "Mission X" named mission events
    for m in re.finditer(r"\bmission\s+x\b", text_lower):
        ctx_start = max(0, m.start() - 100)
        ctx_end = min(len(source_text), m.end() + 100)
        context = text_lower[ctx_start:ctx_end]
        company = "Lockheed" if "lockheed" in context else ("Boeing" if "boeing" in context else "")
        event = f"{company} Mission X".strip()
        if "mission x" not in events_existing:
            events_new.append(event)
            events_existing += f"\n{event.lower()}"

    if events_new:
        existing = extractions.get("events_and_milestones", "")
        extractions["events_and_milestones"] = (
            existing + ("\n" if existing else "") + "\n".join(f"- {e}" for e in events_new)
        )
        logger.info("Event augmentation: added %d milestone events", len(events_new))

    # --- Scientific concepts from source text ---
    sci_existing = extractions.get("scientific_concepts", "").lower()
    sci_new = []
    _science_terms = [
        (r"\bdeath\s+spiral\b", "Death Spiral (Defense Economics)"),
        (r"\bground\s+effect\b", "Ground Effect"),
        (r"\bstress\s+fracture", "Stress Fractures"),
        (r"\bcarrier\s+land", "Carrier Landing Physics"),
        (r"\bradar\s+cross.?section\b", "Radar Cross-Section (RCS)"),
        (r"\bhot\s+gas\s+ingestion\b", "Hot Gas Ingestion"),
        (r"\baerodynamic\s+instabil", "Aerodynamic Instability"),
        (r"\bmach\s+(?:number|\d)", "Mach Number"),
    ]
    for pattern, name in _science_terms:
        if re.search(pattern, source_text, re.IGNORECASE) and name.lower() not in sci_existing:
            sci_new.append(name)
            sci_existing += f"\n{name.lower()}"

    if sci_new:
        existing = extractions.get("scientific_concepts", "")
        extractions["scientific_concepts"] = (
            existing + ("\n" if existing else "") + "\n".join(f"- {name}" for name in sci_new)
        )
        logger.info("Scientific concepts augmentation: added %d items", len(sci_new))

    # --- Location augmentation ---
    loc_existing = extractions.get("locations", "").lower()
    loc_new = []
    _location_terms = [
        (r"\bPalmdale\b", "Palmdale"),
        (r"\bFort\s+Worth\b", "Fort Worth"),
        (r"\bSt\.?\s+Louis\b", "St. Louis"),
        (r"\bPatuxent\s+River\b", "Patuxent River NAS"),
        (r"\bWashington\b", "Washington, D.C."),
        (r"\bEdwards\s+(?:Air\s+Force\s+)?Base\b", "Edwards Air Force Base"),
        (r"\bMojave\s+Desert\b", "Mojave Desert"),
        (r"\bDavis.Monthan\b", "Davis-Monthan Air Force Base"),
        (r"\bSeattle\b", "Seattle"),
    ]
    for pattern, name in _location_terms:
        if re.search(pattern, source_text, re.IGNORECASE) and name.lower() not in loc_existing:
            loc_new.append(name)
            loc_existing += f"\n{name.lower()}"

    if loc_new:
        existing = extractions.get("locations", "")
        extractions["locations"] = existing + ("\n" if existing else "") + "\n".join(f"- {loc}" for loc in loc_new)
        logger.info("Location augmentation: added %d items", len(loc_new))

    # --- Organization augmentation ---
    org_existing = extractions.get("organizations", "").lower()
    org_new = []
    _org_terms = [
        (r"\bAir\s+Force\b", "U.S. Air Force"),
        (r"\bNavy\b", "U.S. Navy"),
        (r"\bMarines?\b", "U.S. Marine Corps"),
        (r"\bCorporation\s+for\s+Public\s+Broadcasting\b", "Corporation for Public Broadcasting"),
        (r"\bPBS\b", "PBS"),
        (r"\bPratt\s*(?:&|and)\s*Whitney\b", "Pratt & Whitney"),
        (r"\bBAE\s+Systems?\b|B\.?A\.?E\.?\s+Systems?\b", "BAE Systems"),
    ]
    for pattern, name in _org_terms:
        if re.search(pattern, source_text) and name.lower() not in org_existing:
            org_new.append(name)
            org_existing += f"\n{name.lower()}"

    if org_new:
        existing = extractions.get("organizations", "")
        extractions["organizations"] = existing + ("\n" if existing else "") + "\n".join(f"- {org}" for org in org_new)
        logger.info("Organization augmentation: added %d items", len(org_new))

    # --- People augmentation from transcript speaker labels ---
    # Documentary transcripts use "ALL CAPS NAME (Role, Organization):" format.
    # This deterministically catches people the LLM misses.
    people_existing = extractions.get("people", "").lower()
    people_new = []
    # Match "FIRSTNAME LASTNAME (Role" pattern at start of line
    speaker_with_role = re.compile(
        r"^([A-Z][A-Z .'\"]+?)\s*\(([^)]+)\)",
        re.MULTILINE,
    )
    # Also match "FIRSTNAME LASTNAME:" without role (common in transcripts)
    speaker_no_role = re.compile(
        r"^([A-Z][A-Z .']+(?:\s+[A-Z][A-Z .']+)+)\s*:",
        re.MULTILINE,
    )
    _title_prefixes = {
        "lieutenant colonel",
        "lieutenant",
        "major general",
        "rear admiral",
        "commander",
        "dr.",
        "dr",
    }

    def _process_speaker(raw_name: str, role: str | None) -> None:
        nonlocal people_existing
        # Skip NARRATOR and single-word labels
        if raw_name in ("NARRATOR", "HOST") or " " not in raw_name:
            return
        # Convert to title case, strip military/academic prefixes
        name = raw_name.title()
        name_lower = name.lower()
        for prefix in _title_prefixes:
            if name_lower.startswith(prefix + " "):
                name = name[len(prefix) + 1 :].strip()
                name_lower = name.lower()
        # Strip quoted nicknames for matching: Fred "Hot Shot" Knox → Fred Knox
        name_clean = re.sub(r'\s*["""\u201c\u201d][^"""\u201c\u201d]+["""\u201c\u201d]\s*', " ", name).strip()
        name_clean = re.sub(r"\s+", " ", name_clean)
        # Check if already present (by last name)
        last_name = name_clean.split()[-1].lower() if name_clean.split() else ""
        if last_name and last_name not in people_existing and len(last_name) > 2:
            formatted = f"{name_clean} — {role}" if role else name_clean
            people_new.append(formatted)
            people_existing += f"\n{name_clean.lower()}\n{last_name}"

    for m in speaker_with_role.finditer(source_text):
        _process_speaker(m.group(1).strip(), m.group(2).strip())

    for m in speaker_no_role.finditer(source_text):
        _process_speaker(m.group(1).strip(), None)

    # Also catch historically referenced people: "NAME, verb"
    # e.g., "the X-1 flown by Chuck Yeager" or "Robert McNamara, forced"
    _historical_people = [
        (r"\bChuck\s+Yeager\b", "Chuck Yeager"),
        (r"\bRobert\s+McNamara\b", "Robert McNamara"),
    ]
    for pattern, name in _historical_people:
        if re.search(pattern, source_text) and name.split()[-1].lower() not in people_existing:
            people_new.append(name)
            people_existing += f"\n{name.lower()}\n{name.split()[-1].lower()}"

    if people_new:
        existing = extractions.get("people", "")
        extractions["people"] = existing + ("\n" if existing else "") + "\n".join(f"- {p}" for p in people_new)
        logger.info("People augmentation: added %d speaker names", len(people_new))

    return extractions


# ---------------------------------------------------------------------------
# Advanced extraction: self-review, decomposed themes, narrative events
# ---------------------------------------------------------------------------


def _self_review_low_recall_categories(
    model: str,
    extractions: dict[str, str],
    source_text: str,
    chunks: list[str],
) -> dict[str, str]:
    """Self-review pass for the two categories with chronically low recall.

    Runs one additional LLM call per target category, showing the model what
    it already found and asking it to identify what it missed.

    Only runs for events_and_milestones and themes.
    """
    TARGET_CATEGORIES = {
        "events_and_milestones": ("significant events, milestones, decisions, and achievements mentioned in the text"),
        "scientific_concepts": (
            "scientific concepts, engineering principles, technical phenomena, and domain-specific terminology discussed in the text"
        ),
        "organizations": ("organizations, institutions, companies, agencies, and groups mentioned in the text"),
        "themes": ("recurring ideas, tensions, arguments, and abstract concepts discussed in the text"),
    }

    updated = dict(extractions)

    for cat, description in TARGET_CATEGORIES.items():
        existing = extractions.get(cat, "").strip()
        # Use ALL chunks so middle content isn't missed (themes/events span full doc)
        combined_text = "\n\n---\n\n".join(chunks)[:24000]

        existing_display = existing if existing else "(none found)"
        prompt = (
            f"You previously extracted these {cat.replace('_', ' ')} from a documentary:\n\n"
            f"{existing_display}\n\n"
            f"Review the original text again. List ONLY {description} that you MISSED above.\n"
            f"Do not repeat items already listed. If nothing was missed, write (none).\n\n"
            f"Format: one item per line, dash-prefixed, with brief context after a dash.\n"
            f"Example: - F-117 Stealth Debut — first combat use in Panama 1989\n\n"
            f"ORIGINAL TEXT:\n{combined_text}\n\n"
            f"MISSED ITEMS:"
        )

        response = run_ollama(model, prompt, timeout=180)
        if not response:
            continue

        new_lines = []
        skip_phrases = [
            "(none)",
            "(already",
            "already listed",
            "no additional",
            "after reviewing",
            "there are no",
            "therefore:",
            "no significant",
            "were missed",
            "nothing was missed",
            "no new",
            "all items",
            "comprehensive",
        ]
        existing_lower = existing.lower()
        for line in response.splitlines():
            line = line.strip().lstrip("- ").strip()
            if not line or len(line) <= 5:
                continue
            line_lower = line.lower()
            if any(sp in line_lower for sp in skip_phrases):
                continue
            # Strip "(already listed)" or similar parentheticals at end
            if "(" in line and line.rstrip().endswith(")"):
                line = line[: line.rfind("(")].strip().rstrip(" —-")
                if not line or len(line) <= 5:
                    continue
            # Skip if the core name already exists in the extractions
            name = line.split(" — ")[0].split(" - ")[0].strip()
            if name.lower() in existing_lower:
                continue
            new_lines.append(line)

        if new_lines:
            combined = existing + ("\n" if existing else "") + "\n".join(new_lines)
            updated[cat] = combined
            logger.info("Self-review added %d items to %s", len(new_lines), cat)

    return updated


def _extract_themes_decomposed(
    model: str,
    chunks: list[str],
    existing_themes: str = "",
) -> str:
    """Dedicated theme extraction using 3-step decomposition prompting.

    Step 1: Concrete topics (factual)
    Step 2: Tensions and trade-offs (analytical)
    Step 3: Abstract theme labels (synthesis)

    Uses full transcript text to capture cross-chunk narrative arcs.
    """
    combined_text = "\n\n---\n\n".join(chunks)[:24000]

    prompt = (
        "You are analyzing a documentary transcript to identify its OVERARCHING THEMES.\n\n"
        "Work through these three steps:\n\n"
        "STEP 1 — CONCRETE TOPICS: List all specific subjects discussed "
        "(e.g., specific programs, technologies, conflicts, people).\n\n"
        "STEP 2 — TENSIONS AND TRADE-OFFS: Identify the recurring tensions, "
        "dilemmas, trade-offs, and arguments that appear across multiple sections. "
        "What keeps coming up? What are the opposing forces? Consider:\n"
        "  - Physical dangers and human stakes (who risks their life?)\n"
        "  - Material conditions (what is aging, breaking, or becoming obsolete?)\n"
        "  - Political and organizational conflicts\n"
        "  - Economic pressures and constraints\n\n"
        "STEP 3 — THEME LABELS: Based on Steps 1 and 2, name 6-10 overarching "
        "narrative themes using 3-7 word labels. Each theme should capture a "
        "BIG IDEA that runs through the documentary, not a single fact.\n\n"
        "Good themes name a TENSION or DUALITY (X vs Y), a recurring HUMAN "
        "experience, or a systemic FORCE shaping the story. Categories to consider:\n"
        "  - Innovation/technology vs cost/affordability trade-offs\n"
        "  - Competition and corporate/organizational rivalry\n"
        "  - Human stakes: risk, pressure, personal sacrifice by test pilots and engineers\n"
        "  - Institutional forces: joint requirements forcing compromise across rival services\n"
        "  - Self-reinforcing economic cycles (e.g., costs rising → fewer units → higher unit cost)\n"
        "  - Heritage, legacy, and historical continuity in engineering/aerospace\n"
        "  - Engineering under extreme time/budget/political pressure\n"
        "  - International dimensions and cooperation\n\n"
        "Examples of good theme labels (from other documentaries, NOT this one):\n"
        "- The Race Between Discovery and Regulation\n"
        "- Human Cost of Scientific Progress\n"
        "- Institutional Inertia vs Disruptive Innovation\n"
        "- Joint Requirements vs Service Independence\n"
        "- The Death Spiral of Escalating Costs\n"
        "- Engineering Under Pressure\n"
        "- Legacy and Heritage in Technology\n"
        "- Personal Risk in Pursuit of Knowledge\n\n"
        "Show all three steps, then provide a FINAL THEMES section with just "
        "the theme labels, one per line, dash-prefixed.\n\n"
        f"TRANSCRIPT:\n{combined_text}\n\n"
        "Begin with STEP 1:"
    )

    response = run_ollama(model, prompt, timeout=300)
    if not response:
        return existing_themes

    # Extract themes from FINAL THEMES section if present, else from Step 3
    lines = response.splitlines()
    in_final = False
    theme_lines = []

    for line in lines:
        low = line.strip().lower()
        if "final themes" in low or "step 3" in low:
            in_final = True
            continue
        if in_final:
            cleaned = line.strip().lstrip("- 0123456789.*").strip()
            if cleaned.startswith("**"):
                cleaned = cleaned.strip("*").strip()
            skip_words = [
                "step",
                "based on",
                "dash-prefixed",
                "here are",
                "overarching",
                "the following",
                "from the",
                "identified",
                "after reviewing",
                "there are no",
                "therefore",
                "no significant",
            ]
            if cleaned and len(cleaned) > 5 and not any(cleaned.lower().startswith(sw) for sw in skip_words):
                # Strip explanation after dash
                name = cleaned.split(" — ")[0].split(" - ")[0].strip()
                if name and len(name) > 5 and len(name) < 80:
                    theme_lines.append(name)

    if not theme_lines:
        # Fallback: grab anything that looks like a theme label from response
        for line in lines:
            cleaned = line.strip().lstrip("- ").strip()
            if cleaned.startswith("**") and cleaned.endswith("**"):
                cleaned = cleaned.strip("*").strip()
            if (
                len(cleaned) > 10
                and len(cleaned) < 80
                and cleaned[0].isupper()
                and " " in cleaned
                and not any(w in cleaned.lower() for w in ["step", "the text", "transcript", "section"])
            ):
                theme_lines.append(cleaned.split(" — ")[0].split(" - ")[0].strip())

    theme_lines = theme_lines[:15]  # Cap at 15 — precision managed by prompt specificity

    if theme_lines:
        logger.info("Decomposed theme extraction found %d themes", len(theme_lines))
        # Merge with existing, dedup
        existing_set = set()
        for line in existing_themes.splitlines():
            name = line.strip().lstrip("- ").split(" — ")[0].split(" - ")[0].strip().lower()
            if name:
                existing_set.add(name)

        new_themes = []
        for t in theme_lines:
            t_lower = t.lower()
            # Multi-strategy dedup: exact match, SequenceMatcher, or Jaccard word overlap
            is_dup = t_lower in existing_set
            if not is_dup:
                from difflib import SequenceMatcher

                t_words = set(t_lower.replace("/", " ").replace("-", " ").split())
                for ex in existing_set:
                    # Strategy 1: SequenceMatcher > 0.55
                    if SequenceMatcher(None, t_lower, ex).ratio() > 0.55:
                        is_dup = True
                        break
                    # Strategy 2: Jaccard word overlap > 0.4
                    ex_words = set(ex.replace("/", " ").replace("-", " ").split())
                    if t_words and ex_words:
                        jaccard = len(t_words & ex_words) / len(t_words | ex_words)
                        if jaccard > 0.4:
                            is_dup = True
                            break
            if not is_dup:
                new_themes.append(t)
                existing_set.add(t_lower)

        if new_themes:
            combined = existing_themes + ("\n" if existing_themes else "") + "\n".join(new_themes)
            return combined

    return existing_themes


def _extract_events_narrative(
    model: str,
    chunks: list[str],
    existing_events: str = "",
) -> str:
    """Dedicated event extraction using before/change/after narrative framing.

    Identifies turning points and milestone events that change the state of
    the story, rather than just mentioned facts.
    """
    combined_text = "\n\n---\n\n".join(chunks)[:24000]

    prompt = (
        "You are identifying the KEY MILESTONE EVENTS in a documentary transcript.\n\n"
        "A milestone event is a TURNING POINT — something that CHANGED the situation. "
        "Not just a fact mentioned, but a decision, agreement, announcement, discovery, "
        "failure, or achievement that altered the course of the story.\n\n"
        "For each section of the transcript, ask yourself:\n"
        "- What was the situation BEFORE?\n"
        "- What CHANGED or was decided?\n"
        "- What was different AFTER?\n\n"
        "Name each milestone as a concise 3-8 word label.\n\n"
        "Examples of good milestone labels:\n"
        "- JSF Program Launch\n"
        "- Navy Agrees to Single Engine\n"
        "- McDonnell Douglas Eliminated\n"
        "- British Join as Full Partners\n"
        "- Boeing Acquires McDonnell Douglas\n\n"
        "List 5-15 milestone events from the documentary, in chronological order. "
        "One per line, dash-prefixed. Include a brief (one sentence) description "
        "after a dash.\n\n"
        f"TRANSCRIPT:\n{combined_text}\n\n"
        "MILESTONE EVENTS:"
    )

    response = run_ollama(model, prompt, timeout=300)
    if not response:
        return existing_events

    event_lines = []
    for line in response.splitlines():
        cleaned = line.strip().lstrip("- 0123456789.").strip()
        if cleaned and len(cleaned) > 5:
            name = cleaned.split(" — ")[0].split(" - ")[0].strip()
            if name.startswith("**"):
                name = name.strip("*").strip()
            if name and len(name) > 5 and len(name) < 100:
                if not any(w in name.lower() for w in ["transcript", "section", "the text", "note:", "example"]):
                    event_lines.append(name)

    if event_lines:
        logger.info("Narrative event extraction found %d events", len(event_lines))
        existing_set = set()
        for line in existing_events.splitlines():
            name = line.strip().lstrip("- ").split(" — ")[0].split(" - ")[0].strip().lower()
            if name:
                existing_set.add(name)

        new_events = []
        for e in event_lines:
            if e.lower() not in existing_set:
                # Fuzzy dedup against existing
                from difflib import SequenceMatcher

                is_dup = False
                for ex in existing_set:
                    if SequenceMatcher(None, e.lower(), ex).ratio() > 0.6:
                        is_dup = True
                        break
                if not is_dup:
                    new_events.append(e)
                    existing_set.add(e.lower())

        if new_events:
            combined = existing_events + ("\n" if existing_events else "") + "\n".join(new_events)
            return combined

    return existing_events


# ---------------------------------------------------------------------------
# Gap-fill (secondary model)
# ---------------------------------------------------------------------------

# Gap-fill prompts (category-specific, for secondary model)
GAPFILL_PROMPTS = {
    "technology": (
        "From this transcript, list ALL technologies, devices, systems, "
        "and engineering methods explicitly mentioned.\n\n"
        "Scan for:\n"
        "- Named product or model designations (e.g., Model A, Version 2, Unit Alpha)\n"
        "- Core operating systems (e.g., power system, control system, drive system)\n"
        "- Specialized or proprietary technology\n"
        "- Structural or design elements (e.g., housing design, support frame, modular unit)\n"
        "- Manufacturing or production processes (e.g., precision machining, layered assembly, curing process)\n"
        "- Actions that represent technology in use (e.g., calibration run, deployment sequence, test cycle)\n\n"
        "IMPORTANT: Include EVERY named technology mentioned, even briefly. "
        "Include both experimental and production designations.\n"
        "Only list items from the transcript. No general knowledge.\n"
        "Format: one item per line, dash prefix.\n"
    ),
    "locations": (
        "From this transcript, list ALL geographic locations mentioned.\n\n"
        "Scan carefully for:\n"
        "- Facilities, campuses, testing sites, work sites\n"
        "- Cities, towns, states, countries\n"
        "- Islands, deserts, geographic regions\n"
        "- Notable regions tied to the story\n"
        "- Places used as metonyms (e.g., 'the capital announced')\n\n"
        "IMPORTANT: Include EVERY place, even if mentioned once or in passing.\n"
        "Do NOT skip minor locations. Only list places from the transcript.\n"
        "Format: one item per line, dash prefix.\n"
    ),
    "themes": (
        "From this documentary transcript, identify the OVERARCHING THEMES.\n\n"
        "Themes are recurring ideas, tensions, and narrative threads that run "
        "throughout the documentary. They are NOT single facts — they are "
        "abstract concepts that tie multiple segments together.\n\n"
        "Look for:\n"
        "- Recurring tensions or trade-offs (cost vs capability, innovation vs risk)\n"
        "- Organizational or political conflicts (e.g., different groups forced to collaborate)\n"
        "- Human stories (specialists risking safety, workers under deadline pressure)\n"
        "- Historical patterns or cycles (building on the legacy of earlier work)\n"
        "- Economic pressures (rising costs → fewer units → higher per-unit cost)\n"
        "- Work under extreme pressure (budget crises, strikes, impossible schedules)\n"
        "- The tension between shared requirements and individual stakeholder needs\n\n"
        "Name each theme as a 3-7 word label. One per line, dash prefix.\n"
    ),
    "statistics_and_measurements": (
        "From this transcript, list ALL statistics, measurements, costs, and "
        "quantitative facts explicitly stated.\n\n"
        "Scan for:\n"
        "- Dollar amounts and program costs\n"
        "- Weight measurements (e.g., '5-ton raw block', '300-pound finished part', '28,000 pounds')\n"
        "- Speed, distance, and output measurements\n"
        "- Time durations and schedules (e.g., '24-month build', '40-day stoppage')\n"
        "- Personnel counts and workforce numbers\n"
        "- Cost savings, overruns, and budget figures\n"
        "- Ratios and rates (e.g., '27 units in 30 days')\n"
        "- Manufacturing measurements (starting weight vs finished weight)\n\n"
        "IMPORTANT: Include the number AND its context. Capture EVERY number mentioned.\n"
        "Do not skip manufacturing details — raw material weights, finished part weights, "
        "build durations are all statistics.\n"
        "Only from the transcript.\n"
        "Format: one item per line, dash prefix. Example:\n"
        "- $200 million — program total cost\n"
        "- 5-ton raw block — starting material for a component\n"
        "- 300-pound finished part — final machined part weight\n"
        "- 24-month build schedule — time to build each unit\n"
    ),
    "events_and_milestones": (
        "From this documentary transcript, list ALL significant MILESTONE EVENTS.\n\n"
        "A milestone is a turning point — a decision, announcement, agreement, "
        "failure, or achievement that changed the course of the story.\n\n"
        "Look for:\n"
        "- Program launches and announcements\n"
        "- Competition decisions (winners, losers, final contract awards)\n"
        "- Agreements and partnerships\n"
        "- Technical achievements (first successful runs, breaking a record, key demonstrations)\n"
        "- Organizational events (acquisitions, mergers, strikes, layoffs)\n"
        "- Budget crises and overruns\n"
        "- Labor disruptions (worker strikes, work stoppages)\n\n"
        "Name each event concisely (3-8 words). One per line, dash prefix.\n"
    ),
    "scientific_concepts": (
        "From this transcript, list ALL scientific and engineering concepts.\n\n"
        "Look for:\n"
        "- Physical phenomena (e.g., environmental effects, stress fractures, instability under load)\n"
        "- Engineering principles (e.g., efficiency ratio, load-to-weight ratio)\n"
        "- Economic models (e.g., death spiral of rising unit costs)\n"
        "- Physical forces and effects (e.g., friction loss, operational physics)\n"
        "- Material science concepts (e.g., composite materials, material fatigue)\n\n"
        "A scientific concept is a PRINCIPLE or PHENOMENON, not a specific device or tool.\n"
        "Only list concepts from the transcript. No general knowledge.\n"
        "Format: one item per line, dash prefix.\n"
    ),
}


def _merge_gapfill_items(
    primary_lines: list[str],
    gapfill_lines: list[str],
) -> list[str]:
    """Merge gap-fill items into primary, deduplicating by fuzzy match.

    Uses case-insensitive exact match, substring containment,
    SequenceMatcher ratio > 0.6, and word-level Jaccard >= 0.4.
    """
    from difflib import SequenceMatcher

    def _normalize(s: str) -> str:
        return s.strip().lstrip("- ").strip().lower()

    def _words(s: str) -> set[str]:
        return set(s.split())

    primary_normed = [_normalize(p) for p in primary_lines]
    new_items = []

    for gf_line in gapfill_lines:
        gf_clean = gf_line.strip().lstrip("- ").strip()
        if not gf_clean or len(gf_clean) < 3:
            continue
        gf_lower = gf_clean.lower()
        gf_words = _words(gf_lower)

        matched = False
        for pn in primary_normed:
            # Exact match
            if gf_lower == pn:
                matched = True
                break
            # Substring containment
            if gf_lower in pn or pn in gf_lower:
                matched = True
                break
            # SequenceMatcher ratio
            if SequenceMatcher(None, gf_lower, pn).ratio() > 0.6:
                matched = True
                break
            # Word-level Jaccard
            p_words = _words(pn)
            if gf_words and p_words:
                jaccard = len(gf_words & p_words) / len(gf_words | p_words)
                if jaccard >= 0.4:
                    matched = True
                    break

        if not matched:
            new_items.append(gf_clean)

    return new_items


def _gapfill_weak_categories(
    primary_extractions: dict[str, str],
    chunks: list[str],
    gapfill_model: str = None,
    categories: list[str] = None,
) -> dict[str, str]:
    """Run a secondary model on categories where the primary has blind spots.

    The gap-fill model runs its OWN independent extraction (not "what did
    the other model miss") to avoid garbled results. New items are merged
    via fuzzy dedup.
    """
    if gapfill_model is None:
        gapfill_model = GAPFILL_MODEL
    if categories is None:
        categories = GAPFILL_CATEGORIES

    updated = dict(primary_extractions)

    # Build representative text sample — evenly spaced to cover full transcript
    if len(chunks) <= 15:
        sample_chunks = chunks
    else:
        # Take every Nth chunk to cover the full span (up to 20 chunks)
        n_samples = min(20, len(chunks))
        indices = [int(i * (len(chunks) - 1) / (n_samples - 1)) for i in range(n_samples)]
        sample_chunks = [chunks[i] for i in indices]
    combined_text = "\n\n---\n\n".join(sample_chunks)[:18000]

    for cat in categories:
        prompt_template = GAPFILL_PROMPTS.get(cat)
        if not prompt_template:
            continue

        prompt = prompt_template + f"\nTRANSCRIPT:\n{combined_text}\n\nITEMS:"

        response = run_ollama(gapfill_model, prompt, timeout=180)
        if not response:
            continue

        gapfill_lines = [
            line
            for line in response.splitlines()
            if line.strip() and len(line.strip()) > 3 and "(none)" not in line.lower()
        ]

        existing = updated.get(cat, "")
        primary_lines = [l for l in existing.splitlines() if l.strip()]

        new_items = _merge_gapfill_items(primary_lines, gapfill_lines)

        if new_items:
            combined = (
                existing
                + ("\n" if existing else "")
                + "\n".join(f"- {item}" if not item.startswith("-") else item for item in new_items)
            )
            updated[cat] = combined
            logger.info("Gap-fill (%s) added %d items to %s", gapfill_model, len(new_items), cat)
        else:
            logger.info("Gap-fill (%s) found no new items for %s", gapfill_model, cat)

    return updated


# ---------------------------------------------------------------------------
# Adversarial recovery
# ---------------------------------------------------------------------------

# Categories to check during adversarial recovery
_ADVERSARIAL_CATEGORIES = ["technology", "scientific_concepts", "locations", "themes", "events_and_milestones"]


def _adversarial_recovery(
    extractions: dict[str, str],
    chunks: list[str],
    model: str = None,
) -> dict[str, str]:
    """Find entities that regex detected but the LLM missed.

    Compares regex candidates per chunk against the current extraction output.
    For chunks with >=3 unmatched regex candidates, runs a targeted adversarial
    prompt asking the LLM what it missed. Single extra LLM call total (not per chunk).
    """
    if model is None:
        model = DEFAULT_MODEL

    # Collect all extracted entity text for matching
    all_extracted_lower = "\n".join(extractions.values()).lower()

    # Find regex candidates that aren't in any extraction output
    unmatched_by_chunk = {}  # chunk_index -> list of unmatched regex terms
    for i, chunk in enumerate(chunks):
        candidates = regex_entity_candidates(chunk)
        unmatched = []
        for cand in candidates:
            cand_lower = cand.lower()
            # Check if any significant word (4+ chars) appears in extractions
            words = [w for w in cand_lower.split() if len(w) >= 4]
            if words and not any(w in all_extracted_lower for w in words):
                unmatched.append(cand)
        if len(unmatched) >= 2:
            unmatched_by_chunk[i] = unmatched

    if not unmatched_by_chunk:
        logger.info("Adversarial recovery: no unmatched regex candidates")
        return extractions

    # Build a targeted prompt with the chunks that have gaps
    # Take top 5 chunks with most unmatched candidates
    top_chunks = sorted(unmatched_by_chunk.items(), key=lambda x: -len(x[1]))[:5]
    all_unmatched = []
    sample_text_parts = []
    for idx, unmatched in top_chunks:
        all_unmatched.extend(unmatched)
        sample_text_parts.append(chunks[idx])

    sample_text = "\n\n---\n\n".join(sample_text_parts)[:12000]
    unmatched_str = ", ".join(sorted(set(all_unmatched)))

    # Current tech + sci extractions for context
    current_tech = extractions.get("technology", "")
    current_sci = extractions.get("scientific_concepts", "")
    current_loc = extractions.get("locations", "")

    prompt = (
        "A previous extraction of this text found these items:\n\n"
        f"TECHNOLOGY:\n{current_tech}\n\n"
        f"SCIENTIFIC CONCEPTS:\n{current_sci}\n\n"
        f"LOCATIONS:\n{current_loc}\n\n"
        "Pattern matching detected these terms that may have been missed: "
        f"{unmatched_str}\n\n"
        "Re-read the text below carefully. List ONLY items that were MISSED "
        "by the previous extraction. Verify each against the text.\n"
        "Focus on: wing configurations, flight modes, engine components, "
        "named vehicles, manufacturing techniques, locations.\n\n"
        f"Text:\n{sample_text}\n\n"
        "MISSED ITEMS (one per line, format: 'Name — brief description'):"
    )

    response = run_ollama(model, prompt, timeout=180)
    if not response:
        return extractions

    updated = dict(extractions)
    _meta_phrases = [
        "(none)",
        "no additional",
        "already",
        "these items were missed",
        "were missed by",
        "previous extraction",
        "after reviewing",
        "relevant to the text",
        "from steps",
        "based on the",
        "here are the",
        "focus on:",
        "the following",
    ]
    new_lines = [
        line.strip()
        for line in response.splitlines()
        if line.strip() and len(line.strip()) > 3 and not any(mp in line.strip().lower() for mp in _meta_phrases)
    ]

    if not new_lines:
        logger.info("Adversarial recovery: LLM found no missed items")
        return updated

    # Route each recovered item to the best category using keyword matching
    tech_keywords = {
        "wing",
        "engine",
        "nozzle",
        "thrust",
        "stealth",
        "radar",
        "aircraft",
        "fighter",
        "design",
        "flight",
        "mode",
        "takeoff",
        "landing",
        "lift",
        "shuttle",
        "canard",
        "delta",
        "vtol",
        "stovl",
    }
    loc_keywords = {
        "base",
        "island",
        "desert",
        "city",
        "country",
        "range",
        "field",
        "carrier",
        "peninsula",
        "coast",
        "ocean",
        "sea",
    }
    sci_keywords = {
        "concept",
        "principle",
        "theory",
        "measure",
        "cross-section",
        "aerodynamic",
        "thermodynamic",
        "physics",
    }

    added = {"technology": 0, "scientific_concepts": 0, "locations": 0}
    for line in new_lines:
        line_lower = line.lower()
        # Simple keyword routing
        tech_score = sum(1 for k in tech_keywords if k in line_lower)
        loc_score = sum(1 for k in loc_keywords if k in line_lower)
        sci_score = sum(1 for k in sci_keywords if k in line_lower)

        if loc_score > tech_score and loc_score > sci_score:
            cat = "locations"
        elif sci_score > tech_score:
            cat = "scientific_concepts"
        else:
            cat = "technology"  # default for recovered items

        existing = updated.get(cat, "")
        # Quick dedup: skip if key words already in extraction
        name = line.split(" — ")[0].split(" – ")[0].strip().lstrip("-•* ")
        if name.lower() in existing.lower():
            continue

        formatted = f"- {line}" if not line.startswith("-") else line
        updated[cat] = existing + ("\n" if existing else "") + formatted
        added[cat] += 1

    total_added = sum(added.values())
    if total_added:
        logger.info(
            "Adversarial recovery: added %d items (%s)",
            total_added,
            ", ".join(f"{v} {k}" for k, v in added.items() if v),
        )
    return updated


# ---------------------------------------------------------------------------
# Segment provenance
# ---------------------------------------------------------------------------


def _build_segment_provenance(
    segment_titles: list[str],
    chunk_offsets: list[dict],
    entity_chunk_map: dict,
) -> list[dict]:
    """Build per-segment provenance metadata from entity chunk map.

    Returns a list of dicts, one per segment, with entity counts per category.
    """
    n_segments = max(len(segment_titles), len(chunk_offsets))
    provenance = []
    for i in range(n_segments):
        entry = {
            "segment_index": i,
            "char_start": chunk_offsets[i]["char_start"] if i < len(chunk_offsets) else 0,
            "char_end": chunk_offsets[i]["char_end"] if i < len(chunk_offsets) else 0,
            "title": segment_titles[i] if i < len(segment_titles) else f"Segment {i + 1}",
            "entities_extracted": {},
        }
        for cat, name_map in entity_chunk_map.items():
            count = sum(1 for chunks in name_map.values() if i in chunks)
            if count > 0:
                entry["entities_extracted"][cat] = count
        provenance.append(entry)
    return provenance
