"""
Tests for pipeline/episode_profiler.py

Covers slug_to_title, extract_fine_tags, and build_episode_profile.
All tests are pure — no DB, no file I/O, no mocks needed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.episode_profiler import (
    build_episode_profile,
    extract_fine_tags,
    slug_to_title,
)

# ---------------------------------------------------------------------------
# slug_to_title
# ---------------------------------------------------------------------------


def test_slug_to_title_basic():
    """Hyphens become spaces and words are title-cased.

    The function replaces ALL hyphens with spaces before splitting, so
    'x-planes' becomes two words 'X' and 'Planes', not a hyphenated term.
    """
    assert slug_to_title("battle-of-the-x-planes") == "Battle of the X Planes"


def test_slug_to_title_first_word_always_capitalised():
    """The very first word is capitalised even if it is a small word."""
    assert slug_to_title("the-dark-universe") == "The Dark Universe"


def test_slug_to_title_small_words_lowercase():
    """Small connector words in non-leading position stay lowercase."""
    result = slug_to_title("life-on-mars-and-beyond")
    assert result.startswith("Life")
    # 'on', 'and' are small words
    assert " on " in result
    assert " and " in result


def test_slug_to_title_single_word():
    """Single-word slug is capitalised correctly."""
    assert slug_to_title("cosmos") == "Cosmos"


def test_slug_to_title_no_hyphens():
    """Slug without hyphens returns the word capitalised."""
    assert slug_to_title("nova") == "Nova"


# ---------------------------------------------------------------------------
# extract_fine_tags
# ---------------------------------------------------------------------------


def test_extract_fine_tags_returns_sorted_list():
    """Result is a sorted list."""
    enrichment = {"extractions": {"themes": "Climate Change\nBiodiversity"}}
    tags = extract_fine_tags(enrichment)
    assert tags == sorted(tags)


def test_extract_fine_tags_slugifies():
    """Tag text is lowercased and spaces become hyphens."""
    enrichment = {"extractions": {"themes": "Climate Change"}}
    tags = extract_fine_tags(enrichment)
    assert "climate-change" in tags


def test_extract_fine_tags_strips_description_suffix():
    """Text after ' -- ' is dropped before slugifying."""
    enrichment = {"extractions": {"themes": "Dark Matter -- Mysterious substance"}}
    tags = extract_fine_tags(enrichment)
    assert "dark-matter" in tags
    assert not any("mysterious" in t for t in tags)


def test_extract_fine_tags_reads_all_three_categories():
    """Tags from themes, technology, and scientific_concepts are all collected."""
    enrichment = {
        "extractions": {
            "themes": "Evolution",
            "technology": "CRISPR",
            "scientific_concepts": "Quantum Entanglement",
        }
    }
    tags = extract_fine_tags(enrichment)
    assert "evolution" in tags
    assert "crispr" in tags
    assert "quantum-entanglement" in tags


def test_extract_fine_tags_empty_enrichment():
    """Empty enrichment returns an empty list."""
    assert extract_fine_tags({}) == []


def test_extract_fine_tags_short_names_excluded():
    """Names shorter than 3 chars are filtered out."""
    enrichment = {"extractions": {"themes": "AI\nArtificial Intelligence"}}
    tags = extract_fine_tags(enrichment)
    assert "ai" not in tags
    assert "artificial-intelligence" in tags


def test_extract_fine_tags_cap_at_30():
    """Result is capped at 30 tags."""
    # Generate 40 unique theme lines
    lines = "\n".join(f"Theme Number {i:02d}" for i in range(40))
    enrichment = {"extractions": {"themes": lines}}
    tags = extract_fine_tags(enrichment)
    assert len(tags) <= 30


# ---------------------------------------------------------------------------
# build_episode_profile
# ---------------------------------------------------------------------------


def _minimal_enrichment(**kwargs):
    """Return a minimal enrichment dict, optionally overriding keys."""
    base = {}
    base.update(kwargs)
    return base


def _minimal_match_data(**kwargs):
    """Return a minimal match_data dict."""
    base = {
        "hierarchy": {"L1": {"key": "L1:1", "name": "Physical Sciences"}},
        "related_episodes": [],
        "low_confidence": False,
    }
    base.update(kwargs)
    return base


def test_build_episode_profile_returns_dict():
    """build_episode_profile always returns a dict."""
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert isinstance(result, dict)


def test_build_episode_profile_all_expected_keys():
    """Profile contains all required top-level keys."""
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    expected_keys = {
        "episode_name",
        "title",
        "series",
        "season",
        "episode_number",
        "ai_description",
        "enrichment",
        "enrichment_model",
        "hierarchy",
        "low_confidence",
        "l7_tags",
        "fine_tags",
        "multi_label_clusters",
        "related_episodes",
        "show_grouping",
        "pipeline_run_id",
        "entity_count",
        "quality_grade",
        "duration_secs",
        "match_data",
    }
    assert expected_keys.issubset(result.keys())


def test_build_episode_profile_title_defaults_to_slug():
    """Title is derived from the slug when enrichment has no _title."""
    result = build_episode_profile(
        episode_name="battle-of-the-x-planes",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["title"] == slug_to_title("battle-of-the-x-planes")


def test_build_episode_profile_title_uses_enrichment_title():
    """_title from enrichment overrides the slug-derived title."""
    result = build_episode_profile(
        episode_name="battle-of-the-x-planes",
        enrichment={"_title": "Battle of the X-Planes (Custom)"},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["title"] == "Battle of the X-Planes (Custom)"


def test_build_episode_profile_hierarchy_from_match_data():
    """Hierarchy is taken directly from match_data."""
    hierarchy = {"L1": {"key": "L1:2", "name": "Life Sciences"}}
    result = build_episode_profile(
        episode_name="ocean-animal-super-powers",
        enrichment={},
        match_data=_minimal_match_data(hierarchy=hierarchy),
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["hierarchy"] == hierarchy


def test_build_episode_profile_related_episodes_extracted():
    """Related episodes from match_data are included with title derived from slug."""
    match_data = _minimal_match_data(
        related_episodes=[
            {"episode": "black-holes", "score": 0.92, "method": "faiss"},
        ]
    )
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=match_data,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert len(result["related_episodes"]) == 1
    rel = result["related_episodes"][0]
    assert rel["episode"] == "black-holes"
    assert rel["score"] == 0.92
    assert rel["title"] == slug_to_title("black-holes")


def test_build_episode_profile_match_data_passes_through_matched_insights():
    """matched_insights in match_data are passed through to profile match_data."""
    match_data = _minimal_match_data(
        matched_insights=[
            {"name": "Space Exploration", "score": 0.95},
        ],
        best_score=0.95,
    )
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=match_data,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["match_data"] is not None
    assert "matched_insights" in result["match_data"]
    assert result["match_data"]["matched_insights"][0]["name"] == "Space Exploration"


def test_build_episode_profile_insight_library_matches_from_enrichment():
    """insight_library_matches in enrichment become matched_insights when match_data has none."""
    enrichment = {
        "insight_library_matches": [
            {"name": "Climate Science", "score": 0.87},
            {"name": "Ocean Currents", "score": 0.81},
        ]
    }
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment=enrichment,
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["match_data"] is not None
    names = [m["name"] for m in result["match_data"]["matched_insights"]]
    assert "Climate Science" in names
    assert "Ocean Currents" in names


def test_build_episode_profile_match_data_matched_insights_takes_priority():
    """matched_insights from match_data wins over insight_library_matches from enrichment."""
    enrichment = {
        "insight_library_matches": [
            {"name": "Fallback Insight", "score": 0.80},
        ]
    }
    match_data = _minimal_match_data(
        matched_insights=[{"name": "Primary Insight", "score": 0.95}],
        best_score=0.95,
    )
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment=enrichment,
        match_data=match_data,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    names = [m["name"] for m in result["match_data"]["matched_insights"]]
    assert "Primary Insight" in names
    assert "Fallback Insight" not in names


def test_build_episode_profile_entity_count_from_list():
    """entity_count sums entities stored as lists per category."""
    enrichment = {
        "structured_entities": {
            "people": ["Alice", "Bob"],
            "organizations": ["NASA", "ESA", "JPL"],
        }
    }
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment=enrichment,
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["entity_count"] == 5


def test_build_episode_profile_entity_count_from_string():
    """entity_count counts non-empty lines when entities are stored as strings."""
    enrichment = {
        "structured_entities": {
            "people": "Alice\nBob\nCharlie",
        }
    }
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment=enrichment,
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["entity_count"] == 3


def test_build_episode_profile_quality_grade_extracted():
    """quality_grade is pulled from enrichment.quality.grade."""
    enrichment = {"quality": {"grade": "A"}}
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment=enrichment,
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["quality_grade"] == "A"


def test_build_episode_profile_none_match_data_no_crash():
    """Passing match_data=None does not raise and produces empty hierarchy."""
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["hierarchy"] == {}
    assert result["related_episodes"] == []
    assert result["low_confidence"] is False


def test_build_episode_profile_empty_enrichment_no_crash():
    """Empty enrichment dict produces a valid profile without raising."""
    result = build_episode_profile(
        episode_name="empty-enrichment",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["episode_name"] == "empty-enrichment"
    assert result["series"] == "Unknown"
    assert result["entity_count"] == 0
    assert result["quality_grade"] is None
    assert result["fine_tags"] == []


def test_build_episode_profile_l7_tags_passed_through():
    """l7_tags argument is stored verbatim in the profile."""
    tags = ["space-exploration", "black-holes"]
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=tags,
        pipeline_run_id="run-001",
    )
    assert result["l7_tags"] == tags


def test_build_episode_profile_pipeline_run_id_stored():
    """pipeline_run_id is stored in the profile."""
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-xyz-42",
    )
    assert result["pipeline_run_id"] == "run-xyz-42"


def test_build_episode_profile_no_match_data_produces_none_match_data_field():
    """When there is no match_data and no enrichment insight matches, match_data field is None."""
    result = build_episode_profile(
        episode_name="test-episode",
        enrichment={},
        match_data=None,
        show_grouping=None,
        l7_tags=[],
        pipeline_run_id="run-001",
    )
    assert result["match_data"] is None
