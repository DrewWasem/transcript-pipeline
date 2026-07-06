"""Unit tests for pipeline.extraction_pipeline — merge_ner_v9 only.
No external services (Ollama, spaCy, DB) are required.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipeline.extraction_pipeline import merge_ner_v9


def test_merge_basic_union():
    """Items from both sources appear in output."""
    result = merge_ner_v9(
        {"people": ["Alice", "Bob"]},
        {"people": "Charlie"},
    )
    assert set(result["people"]) == {"Alice", "Bob", "Charlie"}


def test_merge_deduplication_case_insensitive():
    """Same entity in both sources appears once (case-insensitive)."""
    result = merge_ner_v9(
        {"people": ["Alice"]},
        {"people": "alice\nBob"},
    )
    people_lower = [p.lower() for p in result["people"]]
    assert people_lower.count("alice") == 1
    assert "bob" in people_lower


def test_merge_empty_ner():
    """Works when NER result is empty."""
    result = merge_ner_v9({}, {"aircraft": "F-16\nF-22"})
    assert "aircraft" in result
    assert "F-16" in result["aircraft"]


def test_merge_empty_v9():
    """Works when V9 result is empty."""
    result = merge_ner_v9({"dates": ["1969-07-20"]}, {})
    assert result["dates"] == ["1969-07-20"]


def test_merge_both_empty():
    """Returns empty dict when both inputs are empty."""
    result = merge_ner_v9({}, {})
    assert result == {}


def test_merge_multiline_v9():
    """Newline-joined V9 strings are split into individual items."""
    result = merge_ner_v9({}, {"orgs": "NASA\nAir Force\nBoeing"})
    assert len(result["orgs"]) == 3


def test_merge_preserves_order_ner_first():
    """NER items appear before V9-only items (insertion order)."""
    result = merge_ner_v9(
        {"people": ["Alice"]},
        {"people": "Bob"},
    )
    assert result["people"][0] == "Alice"
    assert result["people"][1] == "Bob"
