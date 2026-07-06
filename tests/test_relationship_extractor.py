"""
Tests for pipeline/relationship_extractor.py

Covers deduplicate_triples (pure function) and extract_spacy_triples
with a mocked spaCy nlp object.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from unittest.mock import MagicMock

from pipeline.relationship_extractor import (
    deduplicate_triples,
    extract_spacy_triples,
)

# --- deduplicate_triples (pure) ---


def test_deduplicate_triples_empty_list():
    """Empty input returns empty list."""
    assert deduplicate_triples([]) == []


def test_deduplicate_triples_no_duplicates():
    """List with all unique triples is unchanged (same length)."""
    triples = [
        {"subject": "NASA", "predicate": "launch", "object": "rocket", "source": "spacy_dep"},
        {"subject": "SpaceX", "predicate": "develop", "object": "capsule", "source": "spacy_dep"},
    ]
    result = deduplicate_triples(triples)
    assert len(result) == 2


def test_deduplicate_triples_removes_exact_duplicates():
    """Identical (subject, predicate, object) triples collapse to one."""
    triples = [
        {"subject": "NASA", "predicate": "launch", "object": "rocket", "source": "spacy_dep"},
        {"subject": "NASA", "predicate": "launch", "object": "rocket", "source": "llm"},
    ]
    result = deduplicate_triples(triples)
    assert len(result) == 1


def test_deduplicate_triples_case_insensitive():
    """Dedup key is case-insensitive — 'NASA' and 'nasa' are the same triple."""
    triples = [
        {"subject": "NASA", "predicate": "launch", "object": "rocket", "source": "spacy_dep"},
        {"subject": "nasa", "predicate": "launch", "object": "rocket", "source": "llm"},
    ]
    result = deduplicate_triples(triples)
    assert len(result) == 1


def test_deduplicate_triples_preserves_first_occurrence():
    """The first occurrence is kept, not the duplicate."""
    triples = [
        {"subject": "A", "predicate": "b", "object": "c", "source": "spacy_dep", "segment": 0},
        {"subject": "A", "predicate": "b", "object": "c", "source": "llm", "segment": 1},
    ]
    result = deduplicate_triples(triples)
    assert result[0]["source"] == "spacy_dep"


def test_deduplicate_triples_different_predicate_kept():
    """Same subject and object but different predicate are both kept."""
    triples = [
        {"subject": "NASA", "predicate": "launch", "object": "rocket"},
        {"subject": "NASA", "predicate": "develop", "object": "rocket"},
    ]
    result = deduplicate_triples(triples)
    assert len(result) == 2


def test_deduplicate_triples_returns_list():
    """Return type is always a list."""
    assert isinstance(deduplicate_triples([]), list)


# --- extract_spacy_triples (mocked spaCy) ---


def _make_mock_token(text, pos, dep, children=None, subtree_texts=None):
    """Build a minimal mock spaCy Token."""
    token = MagicMock()
    token.text = text
    token.pos_ = pos
    token.dep_ = dep
    token.lemma_ = text.lower()

    # Subtree: list of mock tokens whose .text we use
    subtree_items = []
    for st in subtree_texts or [text]:
        st_tok = MagicMock()
        st_tok.text = st
        subtree_items.append(st_tok)
    token.subtree = subtree_items

    token.children = children or []
    return token


def test_extract_spacy_triples_returns_list():
    """extract_spacy_triples always returns a list."""
    nlp = MagicMock()
    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([]))
    nlp.return_value = mock_doc
    result = extract_spacy_triples(["Some text"], nlp)
    assert isinstance(result, list)


def test_extract_spacy_triples_empty_summaries():
    """Empty summaries list returns empty list without calling nlp."""
    nlp = MagicMock()
    result = extract_spacy_triples([], nlp)
    assert result == []
    nlp.assert_not_called()


def test_extract_spacy_triples_skips_empty_strings():
    """Fully empty string summaries do not trigger nlp processing."""
    nlp = MagicMock()
    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([]))
    nlp.return_value = mock_doc
    result = extract_spacy_triples(["", ""], nlp)
    assert result == []
    # Purely empty strings are skipped (falsy), nlp should not be called
    nlp.assert_not_called()


def test_extract_spacy_triples_extracts_svo():
    """A VERB token with nsubj and dobj children produces a triple."""
    # Build mock subject token
    subj = _make_mock_token("NASA", "PROPN", "nsubj", subtree_texts=["NASA"])
    # Build mock object token
    obj = _make_mock_token("rocket", "NOUN", "dobj", subtree_texts=["rocket"])
    # Build mock verb token with subject and object as children
    verb = _make_mock_token("launched", "VERB", "ROOT", children=[subj, obj])

    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([verb]))

    nlp = MagicMock(return_value=mock_doc)

    triples = extract_spacy_triples(["NASA launched rocket"], nlp)
    assert len(triples) == 1
    assert triples[0]["subject"] == "NASA"
    assert triples[0]["predicate"] == "launched"
    assert triples[0]["object"] == "rocket"
    assert triples[0]["source"] == "spacy_dep"


def test_extract_spacy_triples_skips_short_spans():
    """Subject or object spans shorter than 2 chars are skipped."""
    subj = _make_mock_token("I", "PRON", "nsubj", subtree_texts=["I"])
    obj = _make_mock_token("it", "PRON", "dobj", subtree_texts=["it"])
    verb = _make_mock_token("see", "VERB", "ROOT", children=[subj, obj])

    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([verb]))
    nlp = MagicMock(return_value=mock_doc)

    triples = extract_spacy_triples(["I see it"], nlp)
    assert triples == []


def test_extract_spacy_triples_includes_segment_index():
    """Each triple records the segment index it came from."""
    subj = _make_mock_token("SpaceX", "PROPN", "nsubj", subtree_texts=["SpaceX"])
    obj = _make_mock_token("capsule", "NOUN", "dobj", subtree_texts=["capsule"])
    verb = _make_mock_token("launched", "VERB", "ROOT", children=[subj, obj])

    empty_doc = MagicMock()
    empty_doc.__iter__ = MagicMock(return_value=iter([]))

    verb_doc = MagicMock()
    verb_doc.__iter__ = MagicMock(return_value=iter([verb]))

    # Return empty doc for first summary, verb doc for second
    nlp = MagicMock(side_effect=[empty_doc, verb_doc])

    triples = extract_spacy_triples(["first summary only text here", "SpaceX launched capsule"], nlp)
    # Triples should come from the second summary (segment index 1)
    assert len(triples) > 0
    assert triples[0]["segment"] == 1
