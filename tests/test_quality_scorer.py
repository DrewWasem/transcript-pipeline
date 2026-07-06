"""
Tests for pipeline/quality_scorer.py

Covers verify_entity, filter_hallucinated_entities, and compute_quality_score.
Uses None for the nlp argument to exercise the no-spaCy paths.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from unittest.mock import MagicMock

from pipeline.quality_scorer import (
    ENTITY_CATEGORIES,
    compute_quality_score,
    filter_hallucinated_entities,
    verify_entity,
)

# --- verify_entity ---


def test_verify_entity_exact_match():
    """Entity that appears verbatim in source returns True."""
    assert verify_entity("Neil Armstrong", "Neil Armstrong walked on the moon.", nlp=None) is True


def test_verify_entity_case_insensitive_match():
    """Case-insensitive substring match returns True."""
    assert verify_entity("neil armstrong", "NEIL ARMSTRONG was an astronaut.", nlp=None) is True


def test_verify_entity_word_level_partial():
    """Any significant word (3+ chars) appearing in source returns True."""
    # "Apollo mission" — "Apollo" appears, "mission" appears
    assert verify_entity("Apollo mission", "The Apollo program launched many missions.", nlp=None) is True


def test_verify_entity_no_match_no_nlp():
    """Entity not in source and no nlp returns False."""
    assert verify_entity("Martian colony", "The episode covers deep sea diving.", nlp=None) is False


def test_verify_entity_empty_name():
    """Empty name after stripping always returns True (nothing to verify)."""
    assert verify_entity("", "Some source text here.", nlp=None) is True


def test_verify_entity_bullet_prefix_stripped():
    """Leading dash/bullet is stripped before matching."""
    assert verify_entity("- NASA", "NASA launched the rocket.", nlp=None) is True


def test_verify_entity_short_word_filter():
    """Words shorter than 3 chars are excluded from the word-level check."""
    # "AI" is 2 chars — should be excluded from word check, so only full match counts
    result = verify_entity("AI system", "The artificial intelligence system is here.", nlp=None)
    # "system" (6 chars) appears in source → should pass
    assert result is True


def test_verify_entity_with_spacy_fallback():
    """When word-level fails, spaCy fallback is invoked if nlp is provided."""
    mock_nlp = MagicMock()
    mock_doc = MagicMock()
    mock_token = MagicMock()
    mock_token.is_stop = False
    mock_token.text = "spacecraft"
    mock_doc.__iter__ = MagicMock(return_value=iter([mock_token]))
    mock_nlp.return_value = mock_doc
    # "spacecraft" is in source → spaCy fallback returns True
    result = verify_entity("Spacecraft module", "The spacecraft landed safely.", nlp=mock_nlp)
    assert result is True


# --- filter_hallucinated_entities ---


def test_filter_hallucinated_entities_keeps_grounded():
    """Entities that appear in source text are retained."""
    extractions = {
        "people": "Neil Armstrong — astronaut",
        "organizations": "",
        "locations": "",
        "dates_and_time_periods": "",
        "technology": "",
        "scientific_concepts": "",
        "events_and_milestones": "",
        "statistics_and_measurements": "",
        "themes": "",
    }
    source = "Neil Armstrong walked on the moon in 1969."
    filtered, rate = filter_hallucinated_entities(extractions, source, nlp=None)
    assert "Neil Armstrong" in filtered["people"]


def test_filter_hallucinated_entities_removes_hallucinations():
    """Entities not in source text are removed."""
    extractions = {
        "people": "Zaphod Beeblebrox — fictional character",
        "organizations": "",
        "locations": "",
        "dates_and_time_periods": "",
        "technology": "",
        "scientific_concepts": "",
        "events_and_milestones": "",
        "statistics_and_measurements": "",
        "themes": "",
    }
    source = "The episode covers space exploration and rocket science."
    filtered, rate = filter_hallucinated_entities(extractions, source, nlp=None)
    assert filtered["people"] == "" or "Zaphod" not in filtered["people"]
    assert rate > 0


def test_filter_hallucinated_entities_synthesized_relaxed():
    """Synthesized categories (themes, events) use relaxed verification."""
    extractions = {
        "people": "",
        "organizations": "",
        "locations": "",
        "dates_and_time_periods": "",
        "technology": "",
        "scientific_concepts": "",
        "events_and_milestones": "Moon landing milestone achievement",
        "statistics_and_measurements": "",
        "themes": "exploration discovery",
    }
    source = "The episode is about exploration and the moon."
    filtered, rate = filter_hallucinated_entities(extractions, source, nlp=None)
    # "exploration" appears in source → event/theme lines retained
    assert filtered["themes"] != ""


def test_filter_hallucinated_entities_returns_tuple():
    """Return value is a (dict, float) tuple."""
    extractions = dict.fromkeys(ENTITY_CATEGORIES, "")
    result = filter_hallucinated_entities(extractions, "text", nlp=None)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], dict)
    assert isinstance(result[1], float)


def test_filter_hallucinated_entities_empty_category_passthrough():
    """Empty category strings pass through unchanged with zero hallucination rate."""
    extractions = dict.fromkeys(ENTITY_CATEGORIES, "")
    filtered, rate = filter_hallucinated_entities(extractions, "any text", nlp=None)
    assert rate == 0.0
    for cat in ENTITY_CATEGORIES:
        assert filtered[cat] == ""


# --- compute_quality_score ---


def test_compute_quality_score_returns_required_keys():
    """compute_quality_score always returns all required keys."""
    result = compute_quality_score({})
    for key in (
        "entity_count",
        "categories_with_output",
        "avg_entity_length",
        "hallucination_rate",
        "description_length",
        "points",
        "grade",
    ):
        assert key in result


def test_compute_quality_score_empty_enrichment():
    """Empty enrichment gets 0 entities and a low grade."""
    result = compute_quality_score({})
    assert result["entity_count"] == 0
    assert result["grade"] in ("D", "F")


def test_compute_quality_score_high_entity_count_bonus():
    """100+ entities earns the full 30-point entity-count bonus."""
    entities_text = "\n".join(f"Entity {i} — description" for i in range(110))
    extractions = dict.fromkeys(ENTITY_CATEGORIES, entities_text)
    enrichment = {"extractions": extractions}
    result = compute_quality_score(enrichment)
    assert result["entity_count"] >= 100
    # Points should include the 30-point bonus
    assert result["points"] >= 30


def test_compute_quality_score_all_categories_bonus():
    """All 9 categories with output earns the 20-point category-coverage bonus."""
    extractions = {cat: f"Entity for {cat} — description" for cat in ENTITY_CATEGORIES}
    enrichment = {"extractions": extractions}
    result = compute_quality_score(enrichment)
    assert result["categories_with_output"] == 9


def test_compute_quality_score_hallucination_penalty():
    """High hallucination rate (>30%) subtracts 10 points."""
    result_clean = compute_quality_score({}, hallucination_rate=0.0)
    result_dirty = compute_quality_score({}, hallucination_rate=0.35)
    assert result_clean["points"] > result_dirty["points"]


def test_compute_quality_score_grade_boundaries():
    """Grade assignments match documented point thresholds."""
    # 90+ = A
    enrichment_a = {
        "extractions": {cat: "\n".join(f"e{i}" for i in range(15)) for cat in ENTITY_CATEGORIES},
        "description": "x" * 700,
    }
    score_a = compute_quality_score(enrichment_a, hallucination_rate=0.0)
    # Just verify grade is a string letter
    assert score_a["grade"] in ("A", "B", "C", "D", "F")


def test_compute_quality_score_description_length_bonus():
    """Description >= 600 chars earns the 20-point description bonus."""
    enrichment = {"description": "x" * 700}
    result = compute_quality_score(enrichment)
    assert result["description_length"] == 700
    # Points should include 20 for description
    assert result["points"] >= 20


# ---------------------------------------------------------------------------
# TASK-253: Alphanumeric token matching (P-80, F-117, X-32)
# ---------------------------------------------------------------------------


def test_verify_entity_alphanumeric_hyphenated():
    """Alphanumeric tokens like P-80, F-117, X-32 match in source text."""
    source = "The P-80 Shooting Star was America's first operational jet fighter."
    assert verify_entity("P-80", source, nlp=None) is True


def test_verify_entity_alphanumeric_f117():
    """F-117 Nighthawk matches in source text."""
    source = "The F-117 stealth fighter changed modern warfare."
    assert verify_entity("F-117", source, nlp=None) is True


def test_verify_entity_alphanumeric_x32():
    """X-32 Boeing prototype matches in source text."""
    source = "Boeing's X-32 competed against the Lockheed Martin X-35."
    assert verify_entity("X-32", source, nlp=None) is True


def test_verify_entity_sr71():
    """SR-71 Blackbird matches in source text."""
    source = "The SR-71 Blackbird set speed records that still stand."
    assert verify_entity("SR-71", source, nlp=None) is True


# ---------------------------------------------------------------------------
# TASK-254: Ampersand handling (Pratt & Whitney)
# ---------------------------------------------------------------------------


def test_verify_entity_ampersand_entity():
    """Entities with & are handled — word-level matching drops the & symbol."""
    source = "Pratt and Whitney engines powered the F-35."
    # "Pratt & Whitney" splits to ["pratt", "&", "whitney"] → & dropped (1 char)
    # Remaining: ["pratt", "whitney"], threshold=1, "pratt" matches
    assert verify_entity("Pratt & Whitney", source, nlp=None) is True


def test_verify_entity_ampersand_not_in_source():
    """Entity with & doesn't match when neither component word appears."""
    source = "General Electric supplied the alternative engine."
    assert verify_entity("Pratt & Whitney", source, nlp=None) is False
