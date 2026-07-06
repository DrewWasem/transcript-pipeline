#!/usr/bin/env python3
"""
Transcript Enricher — chunked multi-pass entity extraction via local LLM.

MVP standalone worker: file-in, enriched-summary-out. No DB integration.

Strategy (from benchmark findings):
  1. Split transcript at natural breaks (NARRATOR scene changes)
  2. Per-chunk summaries via ollama
  3. Per-category entity extraction via ollama
  4. **Programmatic assembly** (no LLM combine — destroys entity recall)

Usage:
  python3 src/workers/transcript_enricher.py --input docs/transcripts/transcript.txt
  python3 src/workers/transcript_enricher.py --input transcript.txt --format json --output enriched.json
  cat transcript.txt | python3 src/workers/transcript_enricher.py
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid

logger = logging.getLogger("transcript_enricher")

from pipeline.entity_dedup import deduplicate_entities as _deduplicate_entities
from pipeline.quote_extractor import run_quote_extraction as _run_quote_extraction

_QUOTES_AVAILABLE = True

# The insight-library feedback loop is not part of the standalone pipeline.
# Flags kept so downstream guards stay valid no-ops.
_INSIGHT_FEEDBACK_AVAILABLE = False
query_insight_library = None
format_insight_hints = None
promote_entities_to_insights = None

from pipeline.entity_extractor import (
    _adversarial_recovery,
    _augment_aircraft_and_events_from_text,
    _augment_dates_from_text,
    _augment_orgs_from_text,
    _augment_stats_from_text,
    _build_segment_provenance,
    _extract_all_unified,
    _extract_events_narrative,
    _extract_themes_decomposed,
    _gapfill_weak_categories,
    _normalize_unicode,
    _postprocess_extractions,
    _sanitize_all_extractions,
    _self_review_low_recall_categories,
    _strip_summary_preamble,
    _structurize_extractions,
    _validate_extractions,
    sanitize_input,
)
from pipeline.llm_client import DEFAULT_MODEL, GAPFILL_CATEGORIES, GAPFILL_MODEL, run_ollama
from pipeline.ner_guided import strip_sponsor_blocks
from pipeline.ner_prescan import (
    _GLINER_AVAILABLE,
    _SPACY_AVAILABLE,
    _get_spacy,
    gliner_ner_prescan,
    spacy_ner_prescan,
)
from pipeline.quality_scorer import (
    ENTITY_CATEGORIES,
    _extract_name,
    compute_quality_score,
    filter_hallucinated_entities,
)
from pipeline.text_preprocessor import (
    split_transcript,
    strip_production_credits,
)

# Models that produce better results with freeform (heading-based) prompts
# instead of strict JSON output constraints. Currently empty — qwen uses JSON.
FREEFORM_MODELS: set[str] = set()


def generate_description(model: str, chunk_summaries: list[str]) -> str:
    """Generate a concise <1000 char description from the chunk summaries.

    Uses the LLM to condense the narrative — this is safe because we're
    compressing summaries (not raw entities), so the LLM can't drop
    entities we've already extracted separately.
    """
    joined = "\n".join(f"- {s}" for s in chunk_summaries)
    # Truncate input if summaries are very long
    if len(joined) > 30000:
        joined = joined[:30000]

    prompt = (
        "Below are section-by-section summaries of a documentary.\n"
        "Write a single cohesive description in under 900 characters (4-6 sentences).\n"
        "Cover: what it's about, key people, main challenge, and outcome.\n"
        "Be specific — include names, places, and dates.\n"
        "Do NOT include any preamble like 'Here is a summary'. "
        "Start directly with the description.\n\n"
        f"SECTION SUMMARIES:\n{joined}\n\n"
        "DESCRIPTION:"
    )
    response = run_ollama(model, prompt, timeout=180)
    # Clean mojibake and preamble from the LLM output
    response = _normalize_unicode(response)
    response = _strip_summary_preamble(response)

    # Hard-truncate as safety net
    if len(response) > 1000:
        # Cut at last sentence boundary before 1000
        cut = response[:1000].rfind(".")
        if cut > 400:
            response = response[: cut + 1]
        else:
            response = response[:997] + "..."

    logger.info("Description: %d chars", len(response))
    return response


def synthesize_episode(model: str, segment_summaries: list[str], episode_title: str = "Unknown") -> dict:
    """Synthesize an episode-level summary from all segment summaries.

    Uses a single LLM call with labeled output (not JSON) to produce
    a holistic description, headline, themes, and narrative arc.

    Returns dict with keys: description, headline, themes, narrative_arc.
    """
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(segment_summaries))
    if len(numbered) > 30000:
        numbered = numbered[:30000]

    prompt = (
        f'Here are {len(segment_summaries)} segment summaries from "{episode_title}":\n\n'
        f"{numbered}\n\n"
        "Produce the following fields, one per line, using the exact labels shown:\n\n"
        "DESCRIPTION: 4-6 sentence description of the full episode (600-900 chars)\n"
        "HEADLINE: 8-12 word headline with NO colons\n"
        "THEMES: thematic phrase 1 | thematic phrase 2 | thematic phrase 3 "
        "(5-8 items, 2-5 words each, separated by pipes)\n"
        "NARRATIVE_ARC: The central story in 2 sentences\n\n"
        "Be specific — include names, places, and dates. "
        "Do NOT include preamble. Start directly with the labels."
    )
    response = run_ollama(model, prompt, timeout=180)
    response = _normalize_unicode(response)

    # Parse labeled response
    synthesis = {"description": "", "headline": "", "themes": [], "narrative_arc": ""}
    label_map = {
        "DESCRIPTION": "description",
        "HEADLINE": "headline",
        "THEMES": "themes",
        "NARRATIVE_ARC": "narrative_arc",
    }
    found_any = False
    for line in response.strip().split("\n"):
        stripped = line.strip()
        for label, key in label_map.items():
            if stripped.upper().startswith(label + ":"):
                value = stripped[len(label) + 1 :].strip()
                if key == "themes":
                    synthesis[key] = [t.strip() for t in value.split("|") if t.strip()]
                else:
                    synthesis[key] = value
                found_any = True
                break

    if not found_any:
        # Fallback: treat entire response as description
        synthesis["description"] = response.strip()

    logger.info(
        "Synthesis: description=%d chars, headline=%r, themes=%d, arc=%d chars",
        len(synthesis["description"]),
        synthesis["headline"][:50] if synthesis["headline"] else "",
        len(synthesis["themes"]),
        len(synthesis["narrative_arc"]),
    )
    return synthesis


def generate_description_tiers(model: str, chunk_summaries: list[str], description: str) -> dict[str, str]:
    """Generate 4 description tiers from chunk summaries.

    Uses a single LLM call with structured output format:
    - headline: ~120 chars, punchy one-liner for listings/cards
    - short: ~500 chars, 2-3 sentences for search results
    - medium: ~2000 chars, full narrative (reuses existing description if good)
    - educational: ~1500 chars, pedagogical framing for learning contexts

    Returns dict with keys: headline, short, medium, educational.
    """
    joined = "\n".join(f"- {s}" for s in chunk_summaries)
    if len(joined) > 25000:
        joined = joined[:25000]

    prompt = (
        "Below are section summaries of a documentary episode.\n"
        "Write 4 descriptions at different detail levels.\n\n"
        "FORMAT — use these exact labels, one per line:\n"
        "HEADLINE: <one punchy sentence, max 120 characters, for a listing card>\n"
        "SHORT: <2-3 sentences, max 500 characters, for search results>\n"
        "LONG: <detailed narrative, 600-900 words, cover the full story arc, key decisions, "
        "technical challenges, and resolution — write as if for a museum exhibit>\n"
        "EDUCATIONAL: <3-5 sentences, max 1500 characters, "
        "framed for learning — what will viewers learn, why it matters>\n\n"
        "Be specific — include names, places, and key details. "
        "Do NOT include preamble or labels beyond the ones above.\n\n"
        f"SECTION SUMMARIES:\n{joined}\n\n"
        "HEADLINE:"
    )
    response = run_ollama(model, prompt, timeout=180)
    response = _normalize_unicode(response)

    # Parse structured response
    tiers = _parse_description_tiers(response)

    # Medium tier = existing description (already high quality from generate_description)
    tiers["medium"] = description

    # Validate and truncate
    limits = {"headline": 150, "short": 600, "long": 6000, "medium": 2000, "educational": 1800}
    for tier, limit in limits.items():
        text = tiers.get(tier, "")
        if len(text) > limit:
            cut = text[:limit].rfind(".")
            if cut > limit // 3:
                tiers[tier] = text[: cut + 1]
            else:
                tiers[tier] = text[: limit - 3] + "..."

    logger.info(
        "Description tiers: headline=%d, short=%d, medium=%d, educational=%d",
        len(tiers.get("headline", "")),
        len(tiers.get("short", "")),
        len(tiers.get("medium", "")),
        len(tiers.get("educational", "")),
    )
    return tiers


def _parse_description_tiers(response: str) -> dict[str, str]:
    """Parse HEADLINE/SHORT/EDUCATIONAL labels from LLM response."""
    tiers = {"headline": "", "short": "", "long": "", "educational": ""}
    current_tier = None
    current_lines = []

    for line in response.strip().split("\n"):
        stripped = line.strip()
        upper = stripped.upper()

        matched = False
        for label in ("HEADLINE:", "SHORT:", "LONG:", "EDUCATIONAL:"):
            if upper.startswith(label):
                # Save previous tier
                if current_tier and current_lines:
                    tiers[current_tier] = " ".join(current_lines).strip()
                current_tier = label.rstrip(":").lower()
                rest = stripped[len(label) :].strip()
                current_lines = [rest] if rest else []
                matched = True
                break

        if not matched and current_tier:
            if stripped:
                current_lines.append(stripped)

    # Save last tier
    if current_tier and current_lines:
        tiers[current_tier] = " ".join(current_lines).strip()

    return tiers


def enrich_transcript(
    text: str,
    model: str = DEFAULT_MODEL,
    use_freeform: bool = None,
    gapfill_model: str = GAPFILL_MODEL,
    enable_gapfill: bool = True,
    enable_quotes: bool = True,
    episode_slug: str = None,
    enable_insight_feedback: bool = True,
    promote_to_insights: bool = True,
) -> dict:
    """Run the full enrichment pipeline on transcript text.

    Args:
        use_freeform: If True, use heading-based prompt instead of strict JSON.
                      If None (default), auto-detect based on model name.
                      Models in FREEFORM_MODELS default to freeform.
        gapfill_model: Secondary model for gap-fill on weak categories.
        enable_gapfill: If False, skip gap-fill pass (single model only).

    Returns a dict with chunk_summaries, extractions, summary, and stats.
    """
    if use_freeform is None:
        # Auto-detect: strip tag suffix for matching (e.g. "mistral-nemo:12b-q4" -> "mistral-nemo")
        model_base = model.split(":")[0].lower()
        use_freeform = model_base in FREEFORM_MODELS or model.lower() in FREEFORM_MODELS
        if use_freeform:
            logger.info("Auto-selected freeform prompt mode for model %s", model)
    start_time = time.time()

    # Step 0: Strip production credits + sponsor blocks + sanitize input
    text = strip_production_credits(text)
    text = strip_sponsor_blocks(text)
    text = sanitize_input(text)
    logger.info("Sanitized input: %d chars", len(text))

    # Step 1: Split (returns dicts with text + char offsets)
    chunk_dicts = split_transcript(text)
    chunks = [c["text"] for c in chunk_dicts]
    chunk_offsets = [{"char_start": c["char_start"], "char_end": c["char_end"]} for c in chunk_dicts]
    if episode_slug:
        for i, offset in enumerate(chunk_offsets):
            offset["segment_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{episode_slug}:segment:{i}"))
    logger.info("Split into %d chunks", len(chunks))

    # Step 1.5: NER pre-scan on each chunk (spaCy + GLiNER hint providers for LLM)
    chunk_ner_hints = []
    for chunk in chunks:
        hints: dict[str, list[str]] = {}

        # spaCy pass (fast, reliable for PERSON/ORG/LOC)
        if _SPACY_AVAILABLE:
            spacy_hints = spacy_ner_prescan(chunk)
            for k, v in spacy_hints.items():
                if k not in hints:
                    hints[k] = []
                for name in v:
                    if name not in hints[k]:
                        hints[k].append(name)

        # GLiNER pass (zero-shot, catches domain entities: aircraft, tech, events)
        if _GLINER_AVAILABLE:
            gliner_hints = gliner_ner_prescan(chunk)
            for k, v in gliner_hints.items():
                if k not in hints:
                    hints[k] = []
                for name in v:
                    if name not in hints[k]:
                        hints[k].append(name)

        chunk_ner_hints.append(hints)

    total_ner = sum(sum(len(v) for v in h.values()) for h in chunk_ner_hints)
    logger.info(
        "NER pre-scan (spaCy=%s, GLiNER=%s): %d total entity mentions across %d chunks",
        _SPACY_AVAILABLE,
        _GLINER_AVAILABLE,
        total_ner,
        len(chunks),
    )

    # Step 1.6: Query Insight Library for known entity hints (pre-seeds LLM)
    insight_hint_names: list[str] = []
    if enable_insight_feedback and _INSIGHT_FEEDBACK_AVAILABLE and query_insight_library is not None:
        try:
            _insight_matches = query_insight_library(text[:4000], min_similarity=0.80)
            insight_hint_names = [m["insight_name"] for m in _insight_matches.get("combined", [])]
            if insight_hint_names:
                logger.info(
                    "Insight Library pre-seed: %d known entities injected as hints",
                    len(insight_hint_names),
                )
        except Exception as _exc:
            logger.warning("Insight Library query failed (non-fatal): %s", _exc)

    # Step 2+3: Unified extraction — single LLM call per segment extracts
    # summary + title + all entity categories (replaces 9N+3 separate calls)
    logger.info("Unified extraction: %d segments x 1 call each...", len(chunks))
    unified_result = _extract_all_unified(
        model,
        chunks,
        chunk_ner_hints=chunk_ner_hints,
        use_freeform=use_freeform,
        insight_hints=insight_hint_names,
    )
    chunk_summaries = unified_result["chunk_summaries"]
    segment_titles = unified_result["segment_titles"]
    extractions = unified_result["extractions"]
    entity_chunk_map = unified_result["entity_chunk_map"]

    # Step 3.5: Post-process (cross-category dedup, remove people from orgs/locations, clean themes)
    extractions = _postprocess_extractions(extractions)
    logger.info("Post-processed: cross-category dedup + theme cleanup")

    # Step 3.55: Sanitize output (strip CJK hallucinations, template leakage)
    extractions = _sanitize_all_extractions(extractions)
    logger.info("Sanitized: CJK characters + template leakage removed")

    # Step 3.6: Validate extraction categories (dates≠measurements, locations≠aircraft, etc.)
    extractions = _validate_extractions(extractions)
    logger.info("Validated: category-specific semantic checks")

    # Step 3.6b: Regex augmentation — dates, stats, orgs, aircraft, events, science, locations, people
    extractions = _augment_dates_from_text(extractions, text)
    extractions = _augment_stats_from_text(extractions, text)
    extractions = _augment_orgs_from_text(extractions, text)
    extractions = _augment_aircraft_and_events_from_text(extractions, text)

    # Step 3.6c: Self-review pass for low-recall categories (events, themes)
    extractions = _self_review_low_recall_categories(model, extractions, text, chunks)

    # Step 3.6c2: Dedicated theme decomposition (cross-chunk synthesis)
    logger.info("Theme decomposition pass...")
    extractions["themes"] = _extract_themes_decomposed(model, chunks, existing_themes=extractions.get("themes", ""))

    # Step 3.6c3: Dedicated event narrative extraction (before/change/after)
    logger.info("Narrative event extraction pass...")
    extractions["events_and_milestones"] = _extract_events_narrative(
        model, chunks, existing_events=extractions.get("events_and_milestones", "")
    )

    # Step 3.6d: Gap-fill weak categories with secondary model
    if enable_gapfill and gapfill_model:
        logger.info("Gap-fill pass: %s on %s", gapfill_model, GAPFILL_CATEGORIES)
        extractions = _gapfill_weak_categories(extractions, chunks, gapfill_model=gapfill_model)

    # Step 3.6e: Adversarial recovery — find entities regex caught but LLM missed
    extractions = _adversarial_recovery(extractions, chunks, model=model)

    # Step 3.65: Entity deduplication (normalize + lemmatize + vector similarity)
    nlp = _get_spacy() if _SPACY_AVAILABLE else None
    if _deduplicate_entities is not None and nlp is not None:
        for cat in ENTITY_CATEGORIES:
            raw = extractions.get(cat, "")
            if not raw:
                continue
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            if len(lines) < 2:
                continue
            # Extract names, dedup, rebuild lines
            name_to_line = {}
            names = []
            for line in lines:
                name = _extract_name(line)
                names.append(name)
                if name not in name_to_line:
                    name_to_line[name] = line  # keep first (longest description)
            canonical_names = _deduplicate_entities(names, nlp)
            canonical_set = set(canonical_names)
            deduped_lines = [name_to_line[n] for n in names if n in canonical_set]
            # Remove duplicates while preserving order
            seen = set()
            unique_lines = []
            for line in deduped_lines:
                if line not in seen:
                    seen.add(line)
                    unique_lines.append(line)
            extractions[cat] = "\n".join(unique_lines)
        logger.info("Entity dedup pass complete")

    # Step 3.7: Hallucination filter — verify entities against source text
    hallucination_rate = 0.0
    extractions, hallucination_rate = filter_hallucinated_entities(extractions, text, nlp)

    # Step 4: Condensed description (<1000 chars)
    logger.info("Pass 3: Generating condensed description...")
    description = generate_description(model, chunk_summaries)

    # Step 4.5: Multi-tier descriptions (headline, short, medium, educational)
    logger.info("Pass 3b: Generating multi-tier descriptions...")
    description_tiers = generate_description_tiers(model, chunk_summaries, description)

    # Step 4.6: Episode synthesis — holistic summary from all segment summaries
    logger.info("Pass 4: Episode-level synthesis...")
    synthesis = synthesize_episode(model, chunk_summaries)

    # Step 4.7: Structurize entities (flat strings -> structured objects)
    structured_entities = _structurize_extractions(extractions, entity_chunk_map, episode_slug=episode_slug)
    logger.info(
        "Structurized: %d categories with %d total entities",
        len(structured_entities),
        sum(len(v) for v in structured_entities.values()),
    )

    # Step 4.8: Quote extraction — direct quotes + notable statements
    quotes_result = None
    if enable_quotes and _QUOTES_AVAILABLE and _run_quote_extraction is not None:
        logger.info("Pass 5: Extracting quotes...")
        try:
            quotes_result = _run_quote_extraction(text, model=model, chunks=chunks)
            logger.info(
                "Quotes: %d direct, %d notable",
                quotes_result["stats"]["direct_quotes"],
                quotes_result["stats"]["notable_statements"],
            )
        except Exception as _exc:
            logger.warning("Quote extraction failed (non-fatal): %s", _exc)

    # Step 5: Programmatic assembly
    summary = assemble_summary(description, chunk_summaries, extractions)

    duration = time.time() - start_time

    result = {
        "episode_slug": episode_slug,
        "description": description,
        "description_tiers": description_tiers,
        "chunk_count": len(chunks),
        "raw_chunks": chunks,
        "chunk_summaries": chunk_summaries,
        "segment_titles": segment_titles,
        "chunk_offsets": chunk_offsets,
        "extractions": extractions,
        "structured_entities": structured_entities,
        "entity_chunk_map": entity_chunk_map,
        "quotes": quotes_result,
        "segment_provenance": _build_segment_provenance(segment_titles, chunk_offsets, entity_chunk_map),
        "synthesis": synthesis,
        "summary": summary,
        "stats": {
            "input_chars": len(text),
            "output_chars": len(summary),
            "description_chars": len(description),
            "model": model,
            "gapfill_model": gapfill_model if enable_gapfill else None,
            "duration_seconds": round(duration, 1),
        },
    }

    # Step 6: Quality scoring
    result["quality"] = compute_quality_score(result, hallucination_rate)
    logger.info(
        "Quality: grade=%s, entities=%d, hallucination=%.1f%%",
        result["quality"]["grade"],
        result["quality"]["entity_count"],
        result["quality"]["hallucination_rate"] * 100,
    )

    # Step 7: Promote high-confidence entities to Insight Library draft queue
    result["insight_feedback"] = None
    if promote_to_insights and _INSIGHT_FEEDBACK_AVAILABLE and promote_entities_to_insights is not None:
        try:
            _promoted = promote_entities_to_insights(
                result,
                episode_slug=episode_slug or "unknown",
                min_entity_count=3,
                quality_threshold="B",
            )
            _cats = list({r["category"] for r in _promoted})
            result["insight_feedback"] = {
                "promoted_count": len(_promoted),
                "skipped_count": 0,
                "episode_slug": episode_slug,
                "categories_promoted": _cats,
            }
            if _promoted:
                logger.info(
                    "Insight promotion: %d draft insights queued for approval (categories: %s)",
                    len(_promoted),
                    ", ".join(_cats),
                )
        except Exception as _exc:
            logger.warning("Insight promotion failed (non-fatal): %s", _exc)

    return result


def assemble_summary(description: str, chunk_summaries: list[str], extractions: dict[str, str]) -> str:
    """Programmatic assembly of enriched summary — NO LLM combine step.

    The benchmark showed that LLM combine destroys entity recall.
    Programmatic concatenation preserves all extracted entities.
    The description is the only LLM-condensed piece (safe: compresses
    summaries, not raw entity lists).
    """
    parts = []

    # Condensed description first
    parts.append("=== DESCRIPTION ===\n")
    parts.append(description + "\n")

    # Narrative section: joined chunk summaries
    parts.append("\n=== NARRATIVE SUMMARY ===\n")
    for i, summary in enumerate(chunk_summaries):
        parts.append(f"[Section {i + 1}] {summary}\n")

    # Structured entity sections
    category_labels = {
        "people": "PEOPLE & ROLES",
        "organizations": "ORGANIZATIONS & INSTITUTIONS",
        "locations": "LOCATIONS",
        "dates_and_time_periods": "DATES & TIME PERIODS",
        "technology": "TECHNOLOGY & ENGINEERING",
        "scientific_concepts": "SCIENTIFIC CONCEPTS",
        "events_and_milestones": "EVENTS & MILESTONES",
        "statistics_and_measurements": "STATISTICS & MEASUREMENTS",
        "themes": "THEMES",
    }

    for category in ENTITY_CATEGORIES:
        if category in extractions and extractions[category].strip():
            label = category_labels.get(category, category.upper())
            parts.append(f"\n=== {label} ===\n{extractions[category]}\n")

    return "\n".join(parts)


def format_text_output(result: dict) -> str:
    """Format result as human-readable text."""
    lines = [result["summary"]]
    lines.append("\n--- Stats ---")
    lines.append(f"Chunks: {result['chunk_count']}")
    lines.append(f"Input: {result['stats']['input_chars']} chars")
    lines.append(f"Output: {result['stats']['output_chars']} chars")
    lines.append(f"Description: {result['stats']['description_chars']} chars")
    lines.append(f"Categories: {len(result['extractions'])}")
    lines.append(f"Model: {result['stats']['model']}")
    lines.append(f"Duration: {result['stats']['duration_seconds']}s")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcript Enricher — chunked multi-pass entity extraction via local LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --input transcript.txt\n"
            "  %(prog)s --input transcript.txt --model gemma2:9b\n"
            "  %(prog)s --input transcript.txt --format json --output enriched.json\n"
            "  cat transcript.txt | %(prog)s\n"
        ),
    )
    parser.add_argument(
        "--input",
        "-i",
        help="Input transcript file (reads from stdin if omitted)",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output file (writes to stdout if omitted)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--freeform",
        action="store_true",
        help="Use heading-based prompt instead of strict JSON",
    )
    parser.add_argument(
        "--gapfill-model",
        default=GAPFILL_MODEL,
        help=f"Gap-fill model for weak categories (default: {GAPFILL_MODEL})",
    )
    parser.add_argument(
        "--no-gapfill",
        action="store_true",
        help="Disable gap-fill pass (single model only)",
    )
    parser.add_argument(
        "--episode-slug",
        help="Episode identifier for deterministic entity IDs (derived from filename if omitted)",
    )
    parser.add_argument(
        "--no-quotes",
        action="store_true",
        help="Disable quote extraction pass",
    )
    parser.add_argument(
        "--metadata",
        help="Path to sidecar JSON with episode metadata (title, series, season, air_date, etc.)",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        level=level,
        stream=sys.stderr,  # Logs to stderr so stdout stays clean for output
    )

    # Read input
    if args.input:
        try:
            with open(args.input) as f:
                text = f.read()
        except FileNotFoundError:
            logger.error("File not found: %s", args.input)
            sys.exit(1)
        if not args.episode_slug:
            args.episode_slug = os.path.splitext(os.path.basename(args.input))[0]
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(1)

    if not text.strip():
        logger.error("Empty input — nothing to process.")
        sys.exit(1)

    logger.info("Input: %d chars, Model: %s", len(text), args.model)

    # Run enrichment
    try:
        freeform = args.freeform if args.freeform else None  # None = auto-detect
        result = enrich_transcript(
            text,
            model=args.model,
            use_freeform=freeform,
            gapfill_model=args.gapfill_model if not args.no_gapfill else None,
            enable_gapfill=not args.no_gapfill,
            enable_quotes=not args.no_quotes,
            episode_slug=args.episode_slug,
        )
    except RuntimeError as e:
        logger.error("%s", e)
        sys.exit(1)

    # Merge metadata sidecar if provided
    if args.metadata:
        with open(args.metadata) as _mf:
            _meta = json.load(_mf)
        result["metadata"] = _meta

    # Format output
    if args.format == "json":
        output = json.dumps(result, indent=2, ensure_ascii=False)
    else:
        output = format_text_output(result)

    # Write output
    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        logger.info("Written to %s", args.output)
        # Always write a JSON sidecar with full result dict
        if args.format != "json":
            json_path = args.output.rsplit(".", 1)[0] + ".json"
            with open(json_path, "w") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            logger.info("JSON sidecar written to %s", json_path)
    else:
        print(output)

    # Stats summary to stderr
    stats = result["stats"]
    logger.info(
        "Done: %d chunks, %d -> %d chars, %.1fs",
        result["chunk_count"],
        stats["input_chars"],
        stats["output_chars"],
        stats["duration_seconds"],
    )


if __name__ == "__main__":
    main()
