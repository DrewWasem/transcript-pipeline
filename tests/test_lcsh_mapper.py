"""
Tests for pipeline/lcsh_mapper.py

Covers _fuzzy_match_key, get_lcsh_for_cluster, and enrich_profile_with_lcsh.
All pure dict-lookup logic, no file I/O or mocks needed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.lcsh_mapper import (
    _fuzzy_match_key,
    enrich_profile_with_lcsh,
    get_lcsh_for_cluster,
)

# Reusable sample mappings dict matching the expected file format
SAMPLE_MAPPINGS = {
    "l1_mappings": {
        "Physical Sciences": ["Physical sciences", "Physics"],
        "Life Sciences": ["Life sciences", "Biology"],
    },
    "l3_mappings": {
        "Quantum Mechanics": ["Quantum theory", "Wave mechanics"],
        "Space Exploration": ["Astronautics", "Space flight"],
        "Genetics": ["Genetics", "Heredity"],
    },
}


def test_fuzzy_match_exact():
    """Exact key match returns the correct values."""
    mapping = {"Quantum Mechanics": ["Quantum theory"]}
    result = _fuzzy_match_key("Quantum Mechanics", mapping)
    assert result == ["Quantum theory"]


def test_fuzzy_match_case_insensitive():
    """Case-insensitive match is found when exact case differs."""
    mapping = {"Quantum Mechanics": ["Quantum theory"]}
    result = _fuzzy_match_key("quantum mechanics", mapping)
    assert result == ["Quantum theory"]


def test_fuzzy_match_substring():
    """Substring match finds the value when the name is contained in a key."""
    mapping = {"Advanced Quantum Mechanics": ["Quantum theory"]}
    result = _fuzzy_match_key("Quantum Mechanics", mapping)
    assert result == ["Quantum theory"]


def test_fuzzy_match_no_match():
    """No match returns an empty list."""
    mapping = {"Space Exploration": ["Astronautics"]}
    result = _fuzzy_match_key("Culinary Arts", mapping)
    assert result == []


def test_fuzzy_match_empty_name():
    """Empty name always returns empty list."""
    mapping = {"Space Exploration": ["Astronautics"]}
    result = _fuzzy_match_key("", mapping)
    assert result == []


def test_get_lcsh_for_cluster_l1_hit():
    """get_lcsh_for_cluster returns terms for L1 clusters using l1_mappings."""
    terms = get_lcsh_for_cluster("Physical Sciences", "L1", SAMPLE_MAPPINGS)
    assert "Physics" in terms or "Physical sciences" in terms


def test_get_lcsh_for_cluster_l3_hit():
    """get_lcsh_for_cluster returns terms for L3 clusters using l3_mappings."""
    terms = get_lcsh_for_cluster("Quantum Mechanics", "L3", SAMPLE_MAPPINGS)
    assert "Quantum theory" in terms


def test_get_lcsh_for_cluster_no_mapping():
    """Unknown cluster name returns empty list."""
    terms = get_lcsh_for_cluster("Unknown Topic", "L3", SAMPLE_MAPPINGS)
    assert terms == []


def test_get_lcsh_for_cluster_case_insensitive_level():
    """Level parameter is case-normalised (L3 and l3 both work)."""
    # The function calls mappings.get(f"{level.lower()}_mappings", {})
    terms_upper = get_lcsh_for_cluster("Quantum Mechanics", "L3", SAMPLE_MAPPINGS)
    terms_lower = get_lcsh_for_cluster("Quantum Mechanics", "l3", SAMPLE_MAPPINGS)
    assert terms_upper == terms_lower


def test_enrich_profile_adds_lcsh_subjects_key():
    """enrich_profile_with_lcsh adds 'lcsh_subjects' key to the profile."""
    profile = {
        "hierarchy": {
            "L1": {"name": "Physical Sciences"},
            "L3": {"name": "Quantum Mechanics"},
        }
    }
    result = enrich_profile_with_lcsh(profile, SAMPLE_MAPPINGS)
    assert "lcsh_subjects" in result


def test_enrich_profile_collects_l1_and_l3_terms():
    """Both L1 and L3 mappings are included in lcsh_subjects."""
    profile = {
        "hierarchy": {
            "L1": {"name": "Physical Sciences"},
            "L3": {"name": "Quantum Mechanics"},
        }
    }
    result = enrich_profile_with_lcsh(profile, SAMPLE_MAPPINGS)
    subjects = result["lcsh_subjects"]
    # L1 terms
    assert any(t in subjects for t in ["Physical sciences", "Physics"])
    # L3 terms
    assert any(t in subjects for t in ["Quantum theory", "Wave mechanics"])


def test_enrich_profile_deduplicates():
    """Duplicate LCSH terms across L1, L3, and multi-label are deduplicated."""
    # Give L1 and L3 mappings that return the same term
    mappings = {
        "l1_mappings": {"Science": ["Science -- General"]},
        "l3_mappings": {"General Science": ["Science -- General"]},
    }
    profile = {
        "hierarchy": {
            "L1": {"name": "Science"},
            "L3": {"name": "General Science"},
        },
    }
    result = enrich_profile_with_lcsh(profile, mappings)
    assert result["lcsh_subjects"].count("Science -- General") == 1


def test_enrich_profile_includes_multi_label_terms():
    """Multi-label cluster matches are also included in lcsh_subjects."""
    profile = {
        "hierarchy": {
            "L1": {"name": ""},
            "L3": {"name": ""},
        },
        "multi_label_clusters": [
            {"name": "Space Exploration"},
            {"name": "Genetics"},
        ],
    }
    result = enrich_profile_with_lcsh(profile, SAMPLE_MAPPINGS)
    subjects = result["lcsh_subjects"]
    assert any(t in subjects for t in ["Astronautics", "Space flight"])
    assert any(t in subjects for t in ["Genetics", "Heredity"])


def test_enrich_profile_empty_hierarchy():
    """Profile with empty hierarchy still runs without error, returning empty list."""
    profile = {"hierarchy": {}}
    result = enrich_profile_with_lcsh(profile, SAMPLE_MAPPINGS)
    assert "lcsh_subjects" in result
    assert isinstance(result["lcsh_subjects"], list)
