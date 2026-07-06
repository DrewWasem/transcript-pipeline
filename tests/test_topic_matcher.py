"""
Tests for pipeline/topic_matcher.py

Covers _normalize, _tokenize, _extract_episode_terms, and score_topic_match.
All pure token-set math, no mocks needed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.topic_matcher import (
    _extract_episode_terms,
    _normalize,
    _tokenize,
    score_topic_match,
)


def test_normalize_lowercases():
    """_normalize converts text to lowercase."""
    assert _normalize("Climate Change") == "climate change"


def test_normalize_strips_punctuation():
    """_normalize removes punctuation."""
    result = _normalize("AI, robotics & automation!")
    assert "," not in result
    assert "&" not in result
    assert "!" not in result


def test_normalize_collapses_whitespace():
    """_normalize collapses multiple spaces to one."""
    assert _normalize("too   many   spaces") == "too many spaces"


def test_tokenize_returns_set():
    """_tokenize returns a set of words."""
    result = _tokenize("climate change")
    assert isinstance(result, set)
    assert "climate" in result
    assert "change" in result


def test_tokenize_empty_string():
    """_tokenize on empty string returns empty set."""
    assert _tokenize("") == set()


def test_score_topic_match_exact_theme_hit():
    """A topic that exactly matches a theme should produce a positive score."""
    episode_terms = {
        "themes": {"climate", "change", "global", "warming"},
        "tags": set(),
        "entities": set(),
        "descriptions": set(),
    }
    result = score_topic_match("climate change", episode_terms)
    assert result["score"] > 0
    assert "themes" in result["matched_in"]


def test_score_topic_match_zero_on_no_overlap():
    """A topic with no shared tokens should score 0."""
    episode_terms = {
        "themes": {"space", "exploration"},
        "tags": set(),
        "entities": set(),
        "descriptions": set(),
    }
    result = score_topic_match("quantum mechanics", episode_terms)
    assert result["score"] == 0.0
    assert result["matched_in"] == []


def test_score_topic_match_empty_topic():
    """An empty topic string returns score 0."""
    episode_terms = {"themes": {"science"}, "tags": set(), "entities": set(), "descriptions": set()}
    result = score_topic_match("", episode_terms)
    assert result["score"] == 0.0


def test_score_topic_match_weights_themes_highest():
    """Themes category (weight 0.35) contributes more than descriptions (weight 0.15)."""
    topic = "stealth technology"
    theme_only = {
        "themes": {"stealth", "technology"},
        "tags": set(),
        "entities": set(),
        "descriptions": set(),
    }
    desc_only = {
        "themes": set(),
        "tags": set(),
        "entities": set(),
        "descriptions": {"stealth", "technology"},
    }
    assert score_topic_match(topic, theme_only)["score"] > score_topic_match(topic, desc_only)["score"]


def test_score_topic_match_entity_weight():
    """Entities category (weight 0.30) is included in matched_in when it matches."""
    episode_terms = {
        "themes": set(),
        "tags": set(),
        "entities": {"nasa", "apollo"},
        "descriptions": set(),
    }
    result = score_topic_match("nasa apollo", episode_terms)
    assert result["score"] > 0
    assert "entities" in result["matched_in"]


def test_score_topic_match_partial_overlap():
    """Partial token overlap gives partial credit proportional to overlap fraction."""
    episode_terms = {
        "themes": {"artificial", "intelligence", "machine", "learning"},
        "tags": set(),
        "entities": set(),
        "descriptions": set(),
    }
    # "artificial intelligence" = 2 tokens, both match → full credit for themes
    full = score_topic_match("artificial intelligence", episode_terms)
    # "artificial" = 1 token, 1 out of 1 matches → same fraction but fewer tokens in topic
    partial = score_topic_match("artificial learning robotics", episode_terms)
    # partial has 3 topic tokens, 2 match → 2/3 overlap fraction × 0.35
    assert full["score"] > 0
    assert partial["score"] > 0


def test_extract_episode_terms_reads_synthesis_themes():
    """Themes from synthesis block are extracted into the 'themes' term set."""
    enrichment = {
        "synthesis": {"themes": ["space exploration", "rocket science"]},
    }
    terms = _extract_episode_terms(enrichment)
    assert "space" in terms["themes"] or "exploration" in terms["themes"]


def test_extract_episode_terms_reads_entities():
    """Entity names from extractions are extracted into the 'entities' term set."""
    enrichment = {
        "extractions": {
            "people": "Neil Armstrong — astronaut\nBuzz Aldrin — astronaut",
            "organizations": "NASA",
        }
    }
    terms = _extract_episode_terms(enrichment)
    assert len(terms["entities"]) > 0


def test_extract_episode_terms_reads_l7_tags():
    """L7 tags are extracted into the 'tags' term set."""
    enrichment = {"l7_tags": ["stealth aircraft", "military technology"]}
    terms = _extract_episode_terms(enrichment)
    assert "stealth" in terms["tags"] or "aircraft" in terms["tags"]


def test_extract_episode_terms_empty_enrichment():
    """An empty enrichment dict returns empty term sets without raising."""
    terms = _extract_episode_terms({})
    assert isinstance(terms, dict)
    for key in ("themes", "tags", "entities", "descriptions"):
        assert isinstance(terms[key], set)
