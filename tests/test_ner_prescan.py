"""Tests for pipeline/ner_prescan.py — pure and mocked NER functions."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.ner_prescan import (
    _format_ner_hints,
    gliner_ner_prescan,
    regex_entity_candidates,
    spacy_ner_prescan,
)

# ---------------------------------------------------------------------------
# regex_entity_candidates — pure function, no mocking needed
# ---------------------------------------------------------------------------


def test_regex_entity_candidates_military_designations():
    """Military aircraft designations (F-16, SR-71) are captured by the regex."""
    text = "The F-16 Fighting Falcon and the SR-71 Blackbird were compared during the Cold War."
    candidates = regex_entity_candidates(text)
    assert isinstance(candidates, list)
    # At minimum the designations themselves must appear
    found = " ".join(candidates)
    assert "F-16" in found or any("F-16" in c for c in candidates)
    assert "SR-71" in found or any("SR-71" in c for c in candidates)


def test_regex_entity_candidates_proper_nouns():
    """Multi-word proper nouns are captured."""
    text = "Skunk Works engineers designed the Lockheed Martin airframe at Edwards Air Force Base."
    candidates = regex_entity_candidates(text)
    assert isinstance(candidates, list)
    assert len(candidates) > 0
    joined = " ".join(candidates)
    # At least one of these recognisable proper nouns must surface
    assert any(
        term in joined for term in ("Skunk Works", "Lockheed Martin", "Edwards Air Force Base", "Air Force Base")
    )


def test_regex_entity_candidates_returns_list_of_strings():
    """Return type is always list[str], even on sparse input."""
    candidates = regex_entity_candidates("plain sentence with no entities at all.")
    assert isinstance(candidates, list)
    for item in candidates:
        assert isinstance(item, str)


def test_regex_entity_candidates_caps_at_fifty():
    """Result is capped at 50 candidates regardless of input density."""
    # Repeat a rich sentence many times to exceed the cap
    dense_text = "The F-16 Fighting Falcon flew over Edwards Air Force Base. " * 40
    candidates = regex_entity_candidates(dense_text)
    assert len(candidates) <= 50


# ---------------------------------------------------------------------------
# _format_ner_hints — pure function
# ---------------------------------------------------------------------------


def test_format_ner_hints_known_category_returns_hint_line():
    """A known category with matching spaCy types returns a formatted hint line."""
    ner_entities = {"PERSON": ["Neil Armstrong", "Buzz Aldrin"], "ORG": ["NASA"]}
    result = _format_ner_hints(ner_entities, "people")
    assert "Neil Armstrong" in result
    assert "Buzz Aldrin" in result
    # Hint line must include the standard preamble
    assert "spaCy detected" in result


def test_format_ner_hints_unknown_category_returns_empty():
    """An unknown category has no mapped spaCy types → empty string."""
    ner_entities = {"PERSON": ["Someone"], "ORG": ["SomeOrg"]}
    result = _format_ner_hints(ner_entities, "totally_unknown_category")
    assert result == ""


def test_format_ner_hints_empty_dict_returns_empty():
    """Empty ner_entities dict always returns empty string."""
    result = _format_ner_hints({}, "people")
    assert result == ""


def test_format_ner_hints_category_with_no_spacy_types_returns_empty():
    """Categories mapped to empty list (e.g. scientific_concepts) return empty string."""
    ner_entities = {"SCIENTIFIC": ["Quantum Entanglement"]}
    result = _format_ner_hints(ner_entities, "scientific_concepts")
    assert result == ""


# ---------------------------------------------------------------------------
# spacy_ner_prescan — mocked: _get_spacy returns None → graceful empty dict
# ---------------------------------------------------------------------------


def test_spacy_ner_prescan_returns_empty_when_model_unavailable():
    """When _get_spacy() returns None (model not installed), return empty dict."""
    with patch("pipeline.ner_prescan._get_spacy", return_value=None):
        result = spacy_ner_prescan("The F-16 flew over Washington D.C.")
    assert result == {}


# ---------------------------------------------------------------------------
# gliner_ner_prescan — mocked: _get_gliner returns None → graceful empty dict
# ---------------------------------------------------------------------------


def test_gliner_ner_prescan_returns_empty_when_model_unavailable():
    """When _get_gliner() returns None (model not installed), return empty dict."""
    with patch("pipeline.ner_prescan._get_gliner", return_value=None):
        result = gliner_ner_prescan("Lockheed built the SR-71 at Skunk Works.")
    assert result == {}
