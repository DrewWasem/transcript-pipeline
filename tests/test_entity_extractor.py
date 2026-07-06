"""
Tests for pipeline/entity_extractor.py

Covers 21 pure functions — no DB, no LLM calls, no file I/O.
All tests are self-contained.
"""

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.entity_extractor import (
    GAPFILL_PROMPTS,
    _augment_dates_from_text,
    _build_segment_provenance,
    _classify_org_type,
    _classify_role_type,
    _clean_line,
    _clean_name,
    _cross_promote,
    _dedup_lines,
    _dedup_stats_lines,
    _extract_all_unified,
    _has_hedging,
    _is_noise,
    _normalize_name,
    _normalize_unicode,
    _parse_freeform_response,
    _parse_unified_response,
    _postprocess_extractions,
    _sanitize_output,
    _stable_id,
    _strip_summary_preamble,
    _validate_extractions,
    sanitize_input,
)

# ---------------------------------------------------------------------------
# sanitize_input
# ---------------------------------------------------------------------------


def test_sanitize_input_fixes_mojibake():
    # sanitize_input normalizes mojibake via _normalize_unicode
    result = sanitize_input("AndrÃ© flew the plane")
    assert "é" in result


def test_sanitize_input_collapses_whitespace():
    result = sanitize_input("foo   bar\t\tbaz")
    assert "  " not in result
    assert result == "foo bar baz"


# ---------------------------------------------------------------------------
# _normalize_unicode
# ---------------------------------------------------------------------------


def test_normalize_unicode_fixes_mojibake():
    # "Ã©" should map to "é"
    assert _normalize_unicode("AndrÃ©") == "André"


def test_normalize_unicode_passthrough_clean_text():
    text = "Clean ASCII text with no issues."
    assert _normalize_unicode(text) == text


# ---------------------------------------------------------------------------
# _normalize_name
# ---------------------------------------------------------------------------


def test_normalize_name_lowercases_and_strips_accents():
    result = _normalize_name("ALAN EUSTACE")
    assert result == "alan eustace"


def test_normalize_name_removes_parentheticals():
    result = _normalize_name("André Borschberg (Pilot)")
    assert "pilot" not in result
    assert "andre" in result


# ---------------------------------------------------------------------------
# _has_hedging
# ---------------------------------------------------------------------------


def test_has_hedging_detects_likely():
    assert _has_hedging("This is likely a government agency") is True


def test_has_hedging_clean_line_returns_false():
    assert _has_hedging("Lockheed Martin — aerospace company") is False


# ---------------------------------------------------------------------------
# _stable_id
# ---------------------------------------------------------------------------


def test_stable_id_is_deterministic():
    id1 = _stable_id("battle-x-planes", "people", "Tom Morgenfeld")
    id2 = _stable_id("battle-x-planes", "people", "Tom Morgenfeld")
    assert id1 == id2


def test_stable_id_differs_by_category():
    id_people = _stable_id("ep1", "people", "Alice")
    id_orgs = _stable_id("ep1", "organizations", "Alice")
    assert id_people != id_orgs


# ---------------------------------------------------------------------------
# _clean_line
# ---------------------------------------------------------------------------


def test_clean_line_strips_bullet():
    assert _clean_line("- Lockheed Martin") == "Lockheed Martin"


def test_clean_line_strips_numbering():
    assert _clean_line("1. Tom Morgenfeld — Test Pilot") == "Tom Morgenfeld — Test Pilot"


# ---------------------------------------------------------------------------
# _is_noise
# ---------------------------------------------------------------------------


def test_is_noise_detects_preamble():
    assert _is_noise("Here is a list of people mentioned") is True


def test_is_noise_real_entity_returns_false():
    assert _is_noise("Tom Morgenfeld — Test Pilot, Lockheed Martin") is False


# ---------------------------------------------------------------------------
# _classify_org_type
# ---------------------------------------------------------------------------


def test_classify_org_type_military():
    assert _classify_org_type("US Air Force — military branch") == "military"


def test_classify_org_type_fallback():
    assert _classify_org_type("some unknown entity") == "organization"


# ---------------------------------------------------------------------------
# _classify_role_type
# ---------------------------------------------------------------------------


def test_classify_role_type_crew():
    assert _classify_role_type("test pilot") == "crew"


def test_classify_role_type_empty_returns_mentioned():
    assert _classify_role_type("") == "mentioned"


# ---------------------------------------------------------------------------
# _clean_name
# ---------------------------------------------------------------------------


def test_clean_name_removes_role_parenthetical():
    name, aliases = _clean_name("Bill Sweetman (Aerospace Writer)")
    assert name == "Bill Sweetman"
    # Parenthetical content is short and capitalized, so added as alias
    assert isinstance(aliases, list)


def test_clean_name_no_parens():
    name, aliases = _clean_name("Lockheed Martin")
    assert name == "Lockheed Martin"
    assert aliases == []


# ---------------------------------------------------------------------------
# _dedup_lines
# ---------------------------------------------------------------------------


def test_dedup_lines_removes_duplicates():
    lines = [
        "Tom Morgenfeld — Test Pilot",
        "tom morgenfeld — pilot",
    ]
    result = _dedup_lines(lines)
    # Should collapse to one entry
    assert len(result) == 1


def test_dedup_lines_filters_noise():
    lines = [
        "Here is a list of people",
        "Lockheed Martin — aerospace company",
    ]
    result = _dedup_lines(lines)
    assert all("Lockheed" in r for r in result)
    assert len(result) == 1


# ---------------------------------------------------------------------------
# _dedup_stats_lines
# ---------------------------------------------------------------------------


def test_dedup_stats_lines_deduplicates_exact():
    lines = [
        "17,000 engineers — Boeing workforce",
        "17,000 engineers — Boeing workforce",
    ]
    result = _dedup_stats_lines(lines)
    assert len(result) == 1


def test_dedup_stats_lines_keeps_distinct_entries():
    lines = [
        "17,000 engineers — Boeing workforce",
        "$200 billion — JSF contract value",
    ]
    result = _dedup_stats_lines(lines)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# _validate_extractions
# ---------------------------------------------------------------------------


def test_validate_extractions_returns_dict():
    extractions = {
        "dates_and_time_periods": "1997 — Boeing acquires McDonnell Douglas",
        "locations": "Edwards Air Force Base — testing site",
    }
    result = _validate_extractions(extractions)
    assert isinstance(result, dict)
    assert "dates_and_time_periods" in result


def test_validate_extractions_removes_measurements_from_dates():
    extractions = {
        "dates_and_time_periods": "500 feet — altitude during test",
    }
    result = _validate_extractions(extractions)
    # The measurement line should be removed from dates
    assert "500 feet" not in result.get("dates_and_time_periods", "")


# ---------------------------------------------------------------------------
# _postprocess_extractions
# ---------------------------------------------------------------------------


def test_postprocess_extractions_returns_dict():
    extractions = {
        "people": "Tom Morgenfeld — Test Pilot",
        "organizations": "Lockheed Martin — aerospace company",
        "themes": "**Corporate Competition** — rivalry between Boeing and Lockheed",
    }
    result = _postprocess_extractions(extractions)
    assert isinstance(result, dict)


def test_postprocess_extractions_strips_bold_from_themes():
    extractions = {
        "themes": "**Corporate Competition** — rivalry between Boeing and Lockheed",
    }
    result = _postprocess_extractions(extractions)
    assert "**" not in result.get("themes", "")


# ---------------------------------------------------------------------------
# _sanitize_output
# ---------------------------------------------------------------------------


def test_sanitize_output_removes_cjk():
    text = "Lockheed Martin\u4e2d\u6587 — aerospace company"
    result = _sanitize_output(text)
    assert "\u4e2d\u6587" not in result
    assert "Lockheed Martin" in result


def test_sanitize_output_removes_template_leakage():
    text = "Some Entity — (not explicitly mentioned)"
    result = _sanitize_output(text)
    assert "(not explicitly mentioned)" not in result


# ---------------------------------------------------------------------------
# _augment_dates_from_text
# ---------------------------------------------------------------------------


def test_augment_dates_from_text_adds_missing_year():
    extractions = {"dates_and_time_periods": ""}
    source = "In 1997, Boeing acquired McDonnell Douglas."
    result = _augment_dates_from_text(extractions, source)
    assert "1997" in result["dates_and_time_periods"]


def test_augment_dates_from_text_skips_already_present():
    extractions = {"dates_and_time_periods": "1997 — Boeing acquires McDonnell Douglas"}
    source = "In 1997, Boeing acquired McDonnell Douglas."
    result = _augment_dates_from_text(extractions, source)
    # Should not duplicate 1997
    assert result["dates_and_time_periods"].count("1997") == 1


# ---------------------------------------------------------------------------
# _cross_promote
# ---------------------------------------------------------------------------


def test_cross_promote_stovl_to_technology():
    extractions = {
        "scientific_concepts": "STOVL — short takeoff and vertical landing",
        "technology": "",
    }
    _cross_promote(extractions)
    assert "stovl" in extractions.get("technology", "").lower()


def test_cross_promote_does_not_duplicate():
    extractions = {
        "scientific_concepts": "STOVL — short takeoff and vertical landing",
        "technology": "STOVL — propulsion mode",
    }
    before_count = extractions["technology"].lower().count("stovl")
    _cross_promote(extractions)
    after_count = extractions["technology"].lower().count("stovl")
    assert after_count == before_count


# ---------------------------------------------------------------------------
# _parse_unified_response
# ---------------------------------------------------------------------------


def test_parse_unified_response_valid_json():
    response = '{"people": ["Tom Morgenfeld — Test Pilot"], "title": "X-Planes"}'
    result = _parse_unified_response(response)
    assert result["title"] == "X-Planes"
    assert "Tom Morgenfeld — Test Pilot" in result["people"]


def test_parse_unified_response_strips_markdown_fence():
    response = '```json\n{"title": "Battle"}\n```'
    result = _parse_unified_response(response)
    assert result.get("title") == "Battle"


# ---------------------------------------------------------------------------
# _parse_freeform_response
# ---------------------------------------------------------------------------


def test_parse_freeform_response_extracts_people():
    response = "PEOPLE:\n- Tom Morgenfeld — Test Pilot\n- Alice Johnson — Engineer\n"
    result = _parse_freeform_response(response)
    assert "people" in result
    assert any("Tom Morgenfeld" in p for p in result["people"])


def test_parse_freeform_response_handles_none_section():
    response = "PEOPLE:\n(none)\nORGANIZATIONS:\n- Lockheed Martin — aerospace\n"
    result = _parse_freeform_response(response)
    # (none) should not produce list items
    assert result.get("people", []) == []
    assert any("Lockheed" in o for o in result.get("organizations", []))


# ---------------------------------------------------------------------------
# _strip_summary_preamble
# ---------------------------------------------------------------------------


def test_strip_summary_preamble_removes_here_is():
    text = "Here is a summary of the section:\nActual content follows."
    result = _strip_summary_preamble(text)
    assert result == "Actual content follows."


def test_strip_summary_preamble_leaves_clean_text_unchanged():
    text = "The engineers faced a critical challenge in 1997."
    result = _strip_summary_preamble(text)
    assert result == text


# ---------------------------------------------------------------------------
# _build_segment_provenance
# ---------------------------------------------------------------------------


def test_build_segment_provenance_returns_one_entry_per_segment():
    titles = ["Segment A", "Segment B"]
    offsets = [{"char_start": 0, "char_end": 100}, {"char_start": 100, "char_end": 200}]
    entity_map = {}
    result = _build_segment_provenance(titles, offsets, entity_map)
    assert len(result) == 2
    assert result[0]["title"] == "Segment A"
    assert result[1]["segment_index"] == 1


def test_build_segment_provenance_counts_entities_per_segment():
    titles = ["Seg 0", "Seg 1"]
    offsets = [{"char_start": 0, "char_end": 50}, {"char_start": 50, "char_end": 100}]
    entity_map = {
        "people": {
            "tom morgenfeld": [0, 1],
            "alice johnson": [1],
        }
    }
    result = _build_segment_provenance(titles, offsets, entity_map)
    # Segment 0 has 1 person (tom); segment 1 has 2 people (tom + alice)
    assert result[0]["entities_extracted"].get("people") == 1
    assert result[1]["entities_extracted"].get("people") == 2


# ---------------------------------------------------------------------------
# Dead code removal (regression)
# ---------------------------------------------------------------------------


def test_legacy_entity_prompt_and_chunked_extraction_removed():
    """Regression: _entity_prompt and extract_entities_chunked were dead code —
    zero callers repo-wide, and the only caller of _entity_prompt was
    extract_entities_chunked itself. Both were deleted."""
    import pipeline.entity_extractor as entity_extractor_module

    assert not hasattr(entity_extractor_module, "_entity_prompt")
    assert not hasattr(entity_extractor_module, "extract_entities_chunked")


# ---------------------------------------------------------------------------
# GAPFILL_PROMPTS (domain-neutral regression)
# ---------------------------------------------------------------------------


def test_gapfill_prompts_are_domain_neutral():
    """Regression: GAPFILL_PROMPTS runs on every episode via the gap-fill pass.
    It previously hardcoded aerospace examples (X-32/X-35/F-16/F-35/F-22/AV-8,
    Pelikan tail), echo-contaminating non-aerospace episodes. Must stay
    domain-neutral."""
    leak_pattern = re.compile(r"\bX-3[25]\b|\bF-16\b|\bF-35\b|\bF-22\b|\bAV-8\b|Pelikan")
    for category, prompt_text in GAPFILL_PROMPTS.items():
        assert not leak_pattern.search(prompt_text), f"Aerospace leakage in GAPFILL_PROMPTS[{category!r}]"


# ---------------------------------------------------------------------------
# _extract_all_unified — malformed JSON retry
# ---------------------------------------------------------------------------


def test_extract_all_unified_retries_once_on_malformed_json(monkeypatch):
    """A non-empty response that fails to parse as JSON triggers exactly one
    retry with a stricter trailing instruction. If the retry succeeds, the
    segment is recovered instead of being silently dropped."""
    responses = iter(
        [
            "this is not json at all",
            '{"title": "Recovered Segment", "summary": "ok", "people": ["Jane Doe — Engineer"]}',
        ]
    )
    calls = []

    def fake_run_ollama(model, prompt, timeout=240):
        calls.append(prompt)
        return next(responses)

    monkeypatch.setattr("pipeline.entity_extractor.run_ollama", fake_run_ollama)

    result = _extract_all_unified("test-model", ["Some chunk of transcript text."])

    assert len(calls) == 2
    assert result["segment_titles"][0] == "Recovered Segment"
    assert "Jane Doe" in result["extractions"]["people"]


# ---------------------------------------------------------------------------
# transcript_enricher preprocessing seam — sponsor stripping wiring
# ---------------------------------------------------------------------------


def test_sponsor_blocks_stripped_before_chunking(monkeypatch):
    """Regression: enrich_transcript's Step 0 must strip sponsor/underwriting
    blocks (not just production credits) before the transcript is split into
    chunks — otherwise sponsor names leak into every downstream LLM prompt
    built from those chunks. Exercises the exact preprocessing composition
    (strip_production_credits -> strip_sponsor_blocks -> split_transcript)
    used by enrich_transcript. The sentence embedder is swapped for the
    deterministic narrator-keyword fallback so the test stays fast and offline.
    """
    import pipeline.text_preprocessor as text_preprocessor_module
    from pipeline.ner_guided import strip_sponsor_blocks
    from pipeline.text_preprocessor import split_transcript, strip_production_credits

    monkeypatch.setattr(text_preprocessor_module, "_get_sentence_embedder", lambda: None)

    transcript = (
        "NARRATOR: In 1997, engineers began work on a bold new prototype.\n"
        "Major funding for NOVA is provided by ExxonMobil and the David H. Koch Fund.\n"
    )

    text = strip_production_credits(transcript)
    text = strip_sponsor_blocks(text)
    chunk_dicts = split_transcript(text)
    combined = "\n".join(c["text"] for c in chunk_dicts)

    assert "ExxonMobil" not in combined
    assert "David H. Koch" not in combined
    assert "engineers began work" in combined
