"""
Production wrappers for the NER+V9 extraction pipelines.

These functions are the pipeline's programmatic entry points.
All stage-level logic lives in pipeline/ner_guided.py and
pipeline/entity_extractor.py — this module is a thin orchestration layer.
"""

import logging
import re
from collections import defaultdict

logger = logging.getLogger("pipeline.extraction_pipeline")


# ---------------------------------------------------------------------------
# NER Pipeline (11 stages)
# ---------------------------------------------------------------------------


def run_ner_pipeline(
    transcript: str,
    model: str = "qwen2.5:14b",
    ollama_url: str = "http://localhost:11434/api/generate",
) -> dict[str, list[str]]:
    """Run the 11-stage NER-guided pipeline.

    Stages: spacy_prescan → gliner_prescan → regex_prescan → split_sentences →
    find_entity_sentences → group_sentences → group_extraction (per-group LLM) →
    dates_pass → themes_pass → stats_pass → regex_safety_net.

    Returns dict[str, list[str]] — category → list of entity strings.
    """
    try:
        from pipeline.ner_guided import (  # noqa: PLC0415
            SPONSOR_NAMES,
            apply_regex_safety_net,
            extract_from_group,
            find_entity_sentences,
            gliner_prescan,
            group_nearby_sentences,
            regex_prescan,
            run_ollama,
            spacy_prescan,
            split_into_sentences,
            strip_sponsor_blocks,
        )
    except ImportError as exc:
        raise ImportError("Cannot import pipeline.ner_guided. Ensure the project root is on sys.path.") from exc

    logger.info("NER pipeline: starting (model=%s)", model)

    # Strip sponsor content before extraction
    transcript = strip_sponsor_blocks(transcript)

    # Stage 1-3: NER prescans
    spacy_entities = spacy_prescan(transcript)
    gliner_entities = gliner_prescan(transcript)
    regex_entities = regex_prescan(transcript)
    all_ner = spacy_entities + gliner_entities + regex_entities

    # Stage 4-6: Sentence grouping
    sentences = split_into_sentences(transcript)
    entity_sentences = find_entity_sentences(sentences, all_ner)
    groups = group_nearby_sentences(entity_sentences, sentences)

    # Stage 7: Per-group LLM extraction
    all_extractions: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        result = extract_from_group(model, group)
        for category, items in result.items():
            if isinstance(items, list):
                all_extractions[category].extend(items)
            elif items:
                all_extractions[category].append(str(items))

    # Stage 8: Dates pass (full-context LLM)
    _run_dates_pass(transcript, all_extractions, model, run_ollama)

    # Stage 9: Themes pass (3-step decomposition)
    _run_themes_pass(transcript, all_extractions, model, run_ollama)

    # Stage 10: Stats pass (full-context LLM)
    _run_stats_pass(transcript, all_extractions, model, run_ollama)

    # Stage 11: Regex safety net
    final = apply_regex_safety_net(dict(all_extractions), transcript)

    # Post-filter sponsor names
    for cat in list(final.keys()):
        if isinstance(final[cat], list):
            final[cat] = [item for item in final[cat] if not any(sn in item.lower() for sn in SPONSOR_NAMES)]

    logger.info("NER pipeline: complete (%d categories)", len(final))
    return final


def _run_dates_pass(
    transcript: str,
    extractions: dict[str, list[str]],
    model: str,
    run_ollama,
) -> None:
    """Full-context date extraction pass (inline from ner_guided_pipeline.main)."""
    date_lines = []
    for line in transcript.split("\n"):
        if re.search(
            r"\b(19\d{2}|20\d{2}|cold\s+war|decade|century|era|years?\s+(?:later|earlier|ago|before))\b",
            line,
            re.IGNORECASE,
        ):
            date_lines.append(line.strip())
    date_context = "\n".join(date_lines[:200])

    prompt = f"""Extract ALL dates, years, time periods, and temporal references from this documentary transcript.

Include:
- Specific years (e.g., "1997", "2001")
- Year ranges (e.g., "1993-1995", "1950s-1960s")
- Named eras (e.g., "Cold War era")
- Specific dates if mentioned (e.g., "2001-10-26")
- Air dates or production dates
- Future projections (e.g., "2050")
- Decade references (e.g., "the 1950s")

Format each as: "Date/Period — context of what happened"
One per line, dash-prefixed. List chronologically.

TRANSCRIPT (date-relevant lines):
{date_context}

DATES AND TIME PERIODS:"""

    try:
        response = run_ollama(model, prompt, timeout=120)
        for line in response.split("\n"):
            line = line.strip().lstrip("- •*").strip()
            if line and len(line) > 3:
                existing = "\n".join(extractions.get("dates_and_time_periods", [])).lower()
                date_part = re.split(r"\s*[—–-]\s*", line)[0].strip().lower()
                if date_part and date_part not in existing:
                    extractions["dates_and_time_periods"].append(line)
    except Exception as e:
        logger.warning("Dates pass failed: %s", e)


def _run_themes_pass(
    transcript: str,
    extractions: dict[str, list[str]],
    model: str,
    run_ollama,
) -> None:
    """Full-context theme extraction using 3-step decomposition."""
    full_context_text = transcript[:28000]
    existing_themes = "\n".join(f"- {t}" for t in extractions.get("themes", []))

    prompt = f"""Analyze the themes in this documentary transcript in three steps.

STEP 1: List 10-15 CONCRETE topics discussed (specific things, events, people).

STEP 2: For each dimension below, identify tensions or trade-offs present:
- Cost vs capability
- Inter-service rivalry
- Corporate competition under government oversight
- Innovation vs proven technology
- Schedule pressure vs engineering quality
- The human element
- International partnerships
- Economic pressures
- Legacy and heritage

STEP 3: From Steps 1-2, name 8-12 overarching THEMES as concise labels (3-7 words each).

Already found:
{existing_themes if existing_themes else "(none)"}

Write ALL three steps. Mark the final section clearly as "FINAL THEMES:" with one theme per line, dash-prefixed.

TRANSCRIPT:
{full_context_text}"""

    _SCAFFOLD_PREFIXES = (
        "step",
        "already",
        "cost vs",
        "inter-service",
        "corporate comp",
        "innovation vs",
        "schedule pressure",
        "test pilot",
        "international",
        "economic",
        "legacy",
        "identifying",
        "tensions",
        "concrete topics",
        "overarching",
        "from steps",
        "based on",
        "here are",
        "the following",
    )

    try:
        response = run_ollama(model, prompt, timeout=180)
        final_section = response
        for marker_re in [
            r"(?:^|\n)\s*(?:#+ )?\*{0,2}FINAL THEMES\*{0,2}\s*:?",
            r"(?:^|\n)\s*(?:#+ )?\*{0,2}STEP\s*3\*{0,2}\s*[—:\-]",
            r"(?:^|\n)\s*(?:#+ )?\*{0,2}Final Themes\*{0,2}\s*:?",
        ]:
            m = re.search(marker_re, response, re.IGNORECASE | re.MULTILINE)
            if m:
                final_section = response[m.end() :]
                break

        for line in final_section.split("\n"):
            line = line.strip().lstrip("- •*1234567890.)#").strip()
            if not line or len(line) <= 5:
                continue
            if any(line.lower().startswith(p) for p in _SCAFFOLD_PREFIXES):
                continue
            existing = "\n".join(extractions.get("themes", [])).lower()
            theme_part = re.split(r"\s*[—–:]\s*", line)[0].strip().lower()
            if theme_part and len(theme_part) > 3 and theme_part not in existing:
                extractions["themes"].append(line)
    except Exception as e:
        logger.warning("Themes pass failed: %s", e)


def _run_stats_pass(
    transcript: str,
    extractions: dict[str, list[str]],
    model: str,
    run_ollama,
) -> None:
    """Full-context statistics extraction pass."""
    full_context_text = transcript[:28000]
    existing_stats = "\n".join("- " + s for s in extractions.get("statistics_and_measurements", [])[:10])

    prompt = f"""Extract ALL statistics, measurements, and numerical facts from this documentary transcript.

Include:
- Dollar amounts with context ("$200 billion — total JSF program cost")
- Weights and measures ("5-ton titanium slab")
- Counts ("17,000 engineers")
- Performance metrics ("27 flights in 30 days")
- Percentages ("75% cost reduction")
- Duration stats ("40-day strike", "24-month build")

Format: "Statistic — what it measures"
One per line, dash-prefixed.

Already found:
{existing_stats}

TRANSCRIPT:
{full_context_text}

STATISTICS AND MEASUREMENTS:"""

    try:
        response = run_ollama(model, prompt, timeout=120)
        for line in response.split("\n"):
            line = line.strip().lstrip("- •*1234567890.").strip()
            if line and len(line) > 3:
                existing = "\n".join(extractions.get("statistics_and_measurements", [])).lower()
                stat_part = re.split(r"\s*[—–-]\s*", line)[0].strip().lower()
                if stat_part and stat_part not in existing:
                    extractions["statistics_and_measurements"].append(line)
    except Exception as e:
        logger.warning("Stats pass failed: %s", e)


# ---------------------------------------------------------------------------
# V9 Pipeline (14 stages)
# ---------------------------------------------------------------------------


def run_v9_pipeline(
    transcript: str,
    model: str = "qwen2.5:14b",
    gapfill_model: str = "qwen2.5:7b",
) -> dict[str, str]:
    """Run the 14-stage V9 extraction pipeline.

    Stages: preprocess → split_transcript → ner_prescan → chunk_extraction →
    postprocess → regex_augmentation → self_review → theme_decomposition →
    narrative_events → gapfill → adversarial_recovery → sanitize → validate →
    sponsor_filter.

    Returns dict[str, str] — category → newline-joined entity string.
    """
    try:
        from pipeline.entity_extractor import (  # noqa: PLC0415
            _adversarial_recovery,
            _augment_aircraft_and_events_from_text,
            _augment_dates_from_text,
            _augment_orgs_from_text,
            _augment_stats_from_text,
            _dedup_lines,
            _extract_all_unified,
            _extract_events_narrative,
            _extract_themes_decomposed,
            _gapfill_weak_categories,
            _postprocess_extractions,
            _sanitize_all_extractions,
            _self_review_low_recall_categories,
            _validate_extractions,
            sanitize_input,
        )
        from pipeline.ner_guided import (  # noqa: PLC0415
            SPONSOR_NAMES,
            strip_sponsor_blocks,
        )
        from pipeline.ner_prescan import (  # noqa: PLC0415
            _GLINER_AVAILABLE,
            _SPACY_AVAILABLE,
            gliner_ner_prescan,
            spacy_ner_prescan,
        )
        from pipeline.text_preprocessor import (  # noqa: PLC0415
            split_transcript,
            strip_production_credits,
        )
    except ImportError as exc:
        raise ImportError(
            "Cannot import V9 pipeline dependencies. Ensure the project root is on sys.path."
        ) from exc

    logger.info("V9 pipeline: starting (model=%s, gapfill=%s)", model, gapfill_model)

    # Stage 1: Preprocess
    clean_text = strip_production_credits(transcript)
    clean_text = strip_sponsor_blocks(clean_text)
    clean_text = sanitize_input(clean_text)

    # Stage 2: Split transcript
    chunk_dicts = split_transcript(clean_text)
    chunks = [cd["text"] if isinstance(cd, dict) else cd for cd in chunk_dicts]

    # Stage 3: NER prescan
    chunk_ner_hints = []
    for ck in chunks:
        merged: dict[str, list[str]] = defaultdict(list)
        if _SPACY_AVAILABLE:
            spacy_h = spacy_ner_prescan(ck)
            for cat, vals in spacy_h.items():
                merged[cat].extend(vals)
        if _GLINER_AVAILABLE:
            gliner_h = gliner_ner_prescan(ck)
            for cat, vals in gliner_h.items():
                merged[cat].extend(vals)
        chunk_ner_hints.append(dict(merged))

    # Stage 4: Chunk extraction (LLM per-chunk)
    unified = _extract_all_unified(model, chunks, chunk_ner_hints)
    chunk_summaries = unified.get("chunk_summaries", [])
    extractions: dict[str, str] = unified.get("extractions", {})

    # Stage 5: Postprocess
    extractions = _postprocess_extractions(extractions)
    extractions = _sanitize_all_extractions(extractions)
    extractions = _validate_extractions(extractions)

    # Stage 6: Regex augmentation
    extractions = _augment_dates_from_text(extractions, clean_text)
    extractions = _augment_stats_from_text(extractions, clean_text)
    extractions = _augment_orgs_from_text(extractions, clean_text)
    extractions = _augment_aircraft_and_events_from_text(extractions, clean_text)

    # Stage 7: Self-review
    extractions = _self_review_low_recall_categories(model, extractions, clean_text, chunks)

    # Stage 8: Theme decomposition
    existing_themes = extractions.get("themes", "")
    themes_out = _extract_themes_decomposed(model, chunks, existing_themes)
    if themes_out:
        lines = [line.strip() for line in themes_out.split("\n") if line.strip()]
        extractions["themes"] = "\n".join(_dedup_lines(lines))

    # Stage 9: Narrative events
    existing_events = extractions.get("events_and_milestones", "")
    events_out = _extract_events_narrative(model, chunks, existing_events)
    if events_out:
        lines = [line.strip() for line in events_out.split("\n") if line.strip()]
        extractions["events_and_milestones"] = "\n".join(_dedup_lines(lines))

    # Stage 10: Gapfill
    extractions = _gapfill_weak_categories(extractions, chunks, gapfill_model)

    # Stage 11: Adversarial recovery
    extractions = _adversarial_recovery(extractions, chunks, model)

    # Stage 12-13: Final sanitize + validate
    extractions = _sanitize_all_extractions(extractions)
    extractions = _validate_extractions(extractions)

    # Stage 14: Sponsor name filter
    for cat in list(extractions.keys()):
        lines = [line.strip() for line in extractions[cat].split("\n") if line.strip()]
        filtered = [line for line in lines if not any(sn in line.lower() for sn in SPONSOR_NAMES)]
        if len(filtered) < len(lines):
            extractions[cat] = "\n".join(filtered)

    logger.info("V9 pipeline: complete (%d categories)", len(extractions))
    return extractions


# ---------------------------------------------------------------------------
# Union Merge
# ---------------------------------------------------------------------------


def merge_ner_v9(
    ner_result: dict[str, list[str]],
    v9_result: dict[str, str],
) -> dict[str, list[str]]:
    """Combine NER and V9 pipeline outputs, deduplicating per category.

    NER result:  dict[str, list[str]]  (category → list of strings)
    V9 result:   dict[str, str]        (category → newline-joined string)
    Returns:     dict[str, list[str]]  (category → deduplicated list)
    """
    merged: dict[str, list[str]] = {}

    all_categories = set(ner_result.keys()) | set(v9_result.keys())
    for category in sorted(all_categories):
        combined: list[str] = []

        ner_items = ner_result.get(category, [])
        if isinstance(ner_items, list):
            combined.extend(ner_items)
        elif ner_items:
            combined.extend(str(ner_items).split("\n"))

        v9_items = v9_result.get(category, "")
        if isinstance(v9_items, str) and v9_items.strip():
            combined.extend(line.strip() for line in v9_items.split("\n") if line.strip())
        elif isinstance(v9_items, list):
            combined.extend(v9_items)

        # Deduplicate preserving order (case-insensitive key)
        seen: set[str] = set()
        deduped: list[str] = []
        for item in combined:
            key = item.strip().lower()
            if key and key not in seen:
                seen.add(key)
                deduped.append(item.strip())

        if deduped:
            merged[category] = deduped

    logger.info(
        "Union merge: %d categories, %d total items",
        len(merged),
        sum(len(v) for v in merged.values()),
    )
    return merged
