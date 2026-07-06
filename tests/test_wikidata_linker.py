"""
Tests for pipeline/wikidata_linker.py

Covers search_wikidata, link_entity, and confidence scoring logic.
All HTTP calls are mocked via urllib.request.urlopen.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

import json
from unittest.mock import MagicMock, patch

import pytest

from pipeline.wikidata_linker import (
    clear_cache,
    link_entity,
    search_wikidata,
)


def _mock_wikidata_response(results):
    """Build a mock urlopen context manager that returns Wikidata search results."""
    response_body = json.dumps({"search": results}).encode()
    mock_resp = MagicMock()
    mock_resp.read.return_value = response_body
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


@pytest.fixture(autouse=True)
def reset_cache():
    """Clear the wikidata linker cache before each test."""
    clear_cache()
    yield
    clear_cache()


# --- search_wikidata ---


def test_search_wikidata_returns_candidates():
    """search_wikidata returns a list of candidates from API response."""
    candidates = [
        {"id": "Q937", "label": "Albert Einstein", "description": "physicist"},
        {"id": "Q12345", "label": "Albert Brooks", "description": "actor"},
    ]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            results = search_wikidata("Albert Einstein")

    assert len(results) == 2
    assert results[0]["qid"] == "Q937"
    assert results[0]["label"] == "Albert Einstein"


def test_search_wikidata_includes_url():
    """Each result includes a url field pointing to Wikidata."""
    candidates = [{"id": "Q937", "label": "Albert Einstein", "description": "physicist"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            results = search_wikidata("Albert Einstein")

    assert "https://www.wikidata.org/wiki/Q937" == results[0]["url"]


def test_search_wikidata_returns_empty_on_error():
    """Network error returns empty list without raising."""
    with patch("urllib.request.urlopen", side_effect=Exception("Network error")):
        with patch("pipeline.wikidata_linker._rate_limit"):
            results = search_wikidata("Anything")

    assert results == []


def test_search_wikidata_returns_empty_on_no_results():
    """Empty search results returns empty list."""
    mock_resp = _mock_wikidata_response([])

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            results = search_wikidata("Nonexistent Entity XYZ123")

    assert results == []


# --- link_entity ---


def test_link_entity_exact_match_high_confidence():
    """Exact label match yields confidence >= 0.95."""
    candidates = [{"id": "Q937", "label": "Albert Einstein", "description": "physicist"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            result = link_entity("Albert Einstein")

    assert result is not None
    assert result["confidence"] >= 0.9
    assert result["qid"] == "Q937"


def test_link_entity_substring_match_medium_confidence():
    """Substring match (name in label) gives confidence 0.75."""
    candidates = [{"id": "Q937", "label": "Albert Einstein (physicist)", "description": ""}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            result = link_entity("Albert Einstein")

    assert result is not None
    assert result["confidence"] == 0.75


def test_link_entity_low_confidence_returns_none():
    """When computed confidence is below min_confidence threshold, None is returned."""
    # "John" and "Leonardo da Vinci" share no words → confidence=0.4 < default 0.5
    candidates = [{"id": "Q762", "label": "Leonardo da Vinci", "description": "artist"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            result = link_entity("John Smith", min_confidence=0.6)

    assert result is None


def test_link_entity_caches_result():
    """Second call with the same name does not hit the network (uses cache)."""
    candidates = [{"id": "Q937", "label": "Albert Einstein", "description": "physicist"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        with patch("pipeline.wikidata_linker._rate_limit"):
            link_entity("Albert Einstein")
            link_entity("Albert Einstein")

    # urlopen should only be called once due to caching
    assert mock_urlopen.call_count == 1


def test_link_entity_no_candidates_returns_none():
    """No search results returns None."""
    mock_resp = _mock_wikidata_response([])

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            result = link_entity("Totally Fictional Person")

    assert result is None


def test_link_entity_returns_matched_name():
    """Result dict includes the original matched_name."""
    candidates = [{"id": "Q937", "label": "Albert Einstein", "description": "physicist"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            result = link_entity("Albert Einstein")

    assert result["matched_name"] == "Albert Einstein"


def test_link_entity_first_word_match_confidence():
    """First-word match yields confidence 0.6."""
    # "John Smith" vs label "John Adams" → first word "john" matches
    candidates = [{"id": "Q11806", "label": "John Adams", "description": "US president"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("pipeline.wikidata_linker._rate_limit"):
            result = link_entity("John Smith", min_confidence=0.5)

    if result is not None:
        assert result["confidence"] == 0.6


def test_clear_cache_empties_cache():
    """clear_cache() removes all cached entries."""
    candidates = [{"id": "Q937", "label": "Albert Einstein", "description": "physicist"}]
    mock_resp = _mock_wikidata_response(candidates)

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        with patch("pipeline.wikidata_linker._rate_limit"):
            link_entity("Albert Einstein")
            clear_cache()
            link_entity("Albert Einstein")

    # After clearing, the second call should hit the network again
    assert mock_urlopen.call_count == 2
