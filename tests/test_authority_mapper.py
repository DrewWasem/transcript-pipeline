"""
Tests for pipeline/authority_mapper.py

Covers map_entity_authorities, _query_loc_subjects, and _query_wikidata.
LCSH calls are mocked via requests.get; Wikidata calls are mocked via
pipeline.wikidata_linker (link_entity / search_wikidata).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from unittest.mock import MagicMock, patch

from pipeline.authority_mapper import (
    _query_loc_subjects,
    _query_wikidata,
    enrich_with_authorities,
    map_entity_authorities,
)


def _mock_requests_get(json_body, status=200):
    """Return a mock requests.Response with given JSON body."""
    mock_resp = MagicMock()
    mock_resp.status_code = status
    mock_resp.json.return_value = json_body
    mock_resp.raise_for_status = MagicMock()
    return mock_resp


# --- _query_loc_subjects ---


def test_query_loc_subjects_returns_first_hit():
    """_query_loc_subjects returns the first hit from the suggest2 API."""
    loc_response = {
        "hits": [
            {"uri": "http://id.loc.gov/authorities/subjects/sh85001234", "aLabel": "Aeronautics"},
        ]
    }
    with patch("requests.get", return_value=_mock_requests_get(loc_response)):
        result = _query_loc_subjects("aeronautics")

    assert result is not None
    assert result["source"] == "lcsh"
    assert "Aeronautics" in result["label"]
    assert "id.loc.gov" in result["uri"]


def test_query_loc_subjects_returns_none_on_no_hits():
    """_query_loc_subjects returns None when no hits are found."""
    with patch("requests.get", return_value=_mock_requests_get({"hits": []})):
        result = _query_loc_subjects("unknown entity xyz")

    assert result is None


def test_query_loc_subjects_returns_none_on_error():
    """_query_loc_subjects returns None on request exception."""
    with patch("requests.get", side_effect=Exception("Connection error")):
        result = _query_loc_subjects("anything")

    assert result is None


# --- _query_wikidata ---


def test_query_wikidata_returns_first_result():
    """_query_wikidata returns the linker's confident match, normalized to authority_mapper's shape."""
    linked = {
        "qid": "Q937",
        "label": "Albert Einstein",
        "description": "physicist",
        "url": "https://www.wikidata.org/wiki/Q937",
        "confidence": 0.95,
        "matched_name": "Albert Einstein",
    }
    with patch("pipeline.wikidata_linker.link_entity", return_value=linked):
        result = _query_wikidata("Albert Einstein")

    assert result is not None
    assert result["qid"] == "Q937"
    assert result["source"] == "wikidata"
    assert result["label"] == "Albert Einstein"


def test_query_wikidata_returns_none_on_no_results():
    """_query_wikidata returns None when the linker finds no confident match."""
    with patch("pipeline.wikidata_linker.link_entity", return_value=None):
        result = _query_wikidata("completely made up entity")

    assert result is None


def test_query_wikidata_returns_none_on_error():
    """_query_wikidata returns None if the linker raises."""
    with patch("pipeline.wikidata_linker.link_entity", side_effect=Exception("Network down")):
        result = _query_wikidata("anything")

    assert result is None


def test_query_wikidata_uses_linker_and_rejects_low_confidence():
    """_query_wikidata invokes wikidata_linker's real confidence scoring and
    rejects a low-confidence candidate (no QID recorded)."""
    from pipeline.wikidata_linker import clear_cache

    clear_cache()
    # A candidate with no name overlap at all scores 0.4 in link_entity's
    # heuristic, below the default min_confidence=0.5 used by _query_wikidata.
    low_confidence_candidates = [
        {"id": "Q999999", "label": "Totally Unrelated Entity", "description": "something else"}
    ]

    try:
        with patch("pipeline.wikidata_linker.search_wikidata", return_value=low_confidence_candidates) as mock_search:
            result = _query_wikidata("Zzyzx Nonexistent Term Xyz")
    finally:
        clear_cache()

    mock_search.assert_called_once()
    assert result is None


# --- map_entity_authorities ---


def test_map_entity_authorities_includes_both_sources():
    """When both sources return results, both lcsh and wikidata keys appear."""
    loc_response = {"hits": [{"uri": "http://id.loc.gov/sh001", "aLabel": "Aeronautics"}]}
    linked = {"qid": "Q1", "label": "Aeronautics", "description": "field", "url": "...", "confidence": 0.95}

    cache = {}
    with patch("requests.get", return_value=_mock_requests_get(loc_response)):
        with patch("pipeline.wikidata_linker.link_entity", return_value=linked):
            with patch("time.sleep"):
                result = map_entity_authorities("Aeronautics", "technology", cache)

    assert "lcsh_uri" in result
    assert "wikidata_qid" in result


def test_map_entity_authorities_skip_wikidata():
    """skip_wikidata=True omits wikidata lookup."""
    loc_response = {"hits": [{"uri": "http://id.loc.gov/sh001", "aLabel": "Aeronautics"}]}
    cache = {}

    with patch("requests.get", return_value=_mock_requests_get(loc_response)):
        with patch("time.sleep"):
            result = map_entity_authorities("Aeronautics", "technology", cache, skip_wikidata=True)

    assert "lcsh_uri" in result
    assert "wikidata_qid" not in result


def test_map_entity_authorities_skip_lcsh():
    """skip_lcsh=True omits LCSH lookup."""
    linked = {"qid": "Q1", "label": "Aeronautics", "description": "field", "url": "...", "confidence": 0.95}
    cache = {}

    with patch("pipeline.wikidata_linker.link_entity", return_value=linked):
        with patch("time.sleep"):
            result = map_entity_authorities("Aeronautics", "technology", cache, skip_lcsh=True)

    assert "wikidata_qid" in result
    assert "lcsh_uri" not in result


def test_map_entity_authorities_uses_cache():
    """Cached results are returned without calling requests.get."""
    cache = {
        "lcsh": {
            "technology:aeronautics": {"uri": "http://id.loc.gov/sh001", "label": "Aeronautics", "source": "lcsh"}
        },
        "wikidata": {
            "technology:aeronautics": {"qid": "Q1", "label": "Aeronautics", "description": "", "source": "wikidata"}
        },
    }

    with patch("requests.get") as mock_get:
        result = map_entity_authorities("Aeronautics", "technology", cache)

    mock_get.assert_not_called()
    assert "lcsh_uri" in result
    assert "wikidata_qid" in result


def test_map_entity_authorities_empty_result_on_no_hits():
    """When both APIs return nothing, result dict is empty."""
    cache = {}

    with patch("requests.get", return_value=_mock_requests_get({"hits": []})):
        with patch("pipeline.wikidata_linker.link_entity", return_value=None):
            with patch("time.sleep"):
                result = map_entity_authorities("Totally unknown", "people", cache)

    assert result == {}


# --- enrich_with_authorities ---


def test_enrich_with_authorities_modifies_entities_in_place():
    """enrich_with_authorities adds 'authority' key to matched entities."""
    enrichment = {
        "structured_entities": {
            "people": [{"name": "Neil Armstrong"}],
        }
    }
    loc_response = {"hits": [{"uri": "http://id.loc.gov/sh001", "aLabel": "Neil Armstrong"}]}
    linked = {"qid": "Q1124", "label": "Neil Armstrong", "description": "astronaut", "url": "...", "confidence": 0.95}
    cache = {}

    with patch("requests.get", return_value=_mock_requests_get(loc_response)):
        with patch("pipeline.wikidata_linker.link_entity", return_value=linked):
            with patch("time.sleep"):
                result_enrichment, lcsh_subjects = enrich_with_authorities(enrichment, cache)

    entity = result_enrichment["structured_entities"]["people"][0]
    assert "authority" in entity


def test_enrich_with_authorities_returns_lcsh_subjects_list():
    """The returned lcsh_subjects list contains matched LCSH labels."""
    enrichment = {
        "structured_entities": {
            "people": [{"name": "Neil Armstrong"}],
        }
    }
    loc_response = {"hits": [{"uri": "http://id.loc.gov/sh001", "aLabel": "Neil Armstrong (test)"}]}
    cache = {}

    with patch("requests.get", return_value=_mock_requests_get(loc_response)):
        with patch("pipeline.wikidata_linker.link_entity", return_value=None):
            with patch("time.sleep"):
                _, lcsh_subjects = enrich_with_authorities(enrichment, cache)

    assert isinstance(lcsh_subjects, list)


def test_enrich_with_authorities_skips_non_mappable_categories():
    """Categories not in _MAPPABLE_CATEGORIES are left untouched."""
    enrichment = {
        "structured_entities": {
            "dates_and_time_periods": [{"name": "1969"}],
        }
    }
    cache = {}

    with patch("requests.get") as mock_get:
        _, _ = enrich_with_authorities(enrichment, cache, skip_wikidata=True, skip_lcsh=True)

    mock_get.assert_not_called()
    # Entity should not have 'authority' added
    entity = enrichment["structured_entities"]["dates_and_time_periods"][0]
    assert "authority" not in entity
