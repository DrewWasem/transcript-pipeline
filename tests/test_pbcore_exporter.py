"""
Tests for pipeline/pbcore_exporter.py

Covers _dedup_extraction_lines, _strip_description, and profile_to_pbcore
(pure XML generation from dict input). No file I/O needed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.pbcore_exporter import (
    _dedup_extraction_lines,
    _strip_description,
    profile_to_pbcore,
)

# --- _strip_description ---


def test_strip_description_double_dash():
    """Description after ' -- ' separator is removed."""
    assert _strip_description("Afghanistan -- Country in Asia") == "Afghanistan"


def test_strip_description_em_dash():
    """Description after ' — ' (em dash) is removed."""
    assert _strip_description("Neil Armstrong — Astronaut") == "Neil Armstrong"


def test_strip_description_en_dash():
    """Description after ' – ' (en dash) is removed."""
    assert _strip_description("NASA – Space agency") == "NASA"


def test_strip_description_leading_dash():
    """Leading dash prefix is stripped."""
    assert _strip_description("- Gulf War") == "Gulf War"


def test_strip_description_no_separator():
    """Names without separators are returned as-is."""
    assert _strip_description("Edwards Air Force Base") == "Edwards Air Force Base"


def test_strip_description_single_dash_name_preserved():
    """Hyphenated names like SR-71 are not split on the internal dash."""
    # " - " (with spaces) is only split when right side >= 5 chars
    result = _strip_description("SR-71")
    assert "SR-71" in result


# --- _dedup_extraction_lines ---


def test_dedup_extraction_lines_deduplicates():
    """Duplicate lines (case-insensitive) appear only once."""
    raw = "NASA\nNASA\nNASA"
    result = _dedup_extraction_lines(raw)
    assert result.count("NASA") == 1


def test_dedup_extraction_lines_strips_descriptions():
    """Description suffixes are stripped from each line."""
    raw = "Afghanistan — Country\nNASA — Space agency"
    result = _dedup_extraction_lines(raw)
    assert "Afghanistan" in result
    assert "NASA" in result
    # Descriptions should be stripped
    assert "Country" not in result


def test_dedup_extraction_lines_skips_short():
    """Lines that are < 3 chars after cleaning are excluded."""
    raw = "AB\nNASA"
    result = _dedup_extraction_lines(raw)
    assert "AB" not in result
    assert "NASA" in result


def test_dedup_extraction_lines_skips_llm_artifacts():
    """Lines starting with LLM artifact prefixes are dropped."""
    raw = "Here are the extracted items:\nNASA\n**Bold header**"
    result = _dedup_extraction_lines(raw)
    assert not any(r.startswith("Here are") for r in result)
    assert not any(r.startswith("**") for r in result)
    assert "NASA" in result


def test_dedup_extraction_lines_skips_bare_numbers():
    """Bare numeric values are filtered out."""
    raw = "1234\n42.5\nNASA"
    result = _dedup_extraction_lines(raw)
    assert "1234" not in result
    assert "NASA" in result


def test_dedup_extraction_lines_empty_input():
    """Empty string returns empty list."""
    assert _dedup_extraction_lines("") == []


def test_dedup_extraction_lines_strips_numbered_list():
    """'1. Item' numbered list prefixes are removed."""
    raw = "1. Neil Armstrong\n2. Buzz Aldrin"
    result = _dedup_extraction_lines(raw)
    assert "Neil Armstrong" in result
    assert not any(r.startswith("1.") for r in result)


# --- profile_to_pbcore ---


def _minimal_profile(**kwargs):
    """Minimal valid episode profile dict."""
    base = {
        "episode_name": "test-episode",
        "title": "Test Episode",
        "series": "NOVA",
        "hierarchy": {},
        "enrichment": {"extractions": {}},
    }
    base.update(kwargs)
    return base


def test_profile_to_pbcore_returns_element():
    """profile_to_pbcore returns an XML Element."""
    from xml.etree.ElementTree import Element

    root = profile_to_pbcore(_minimal_profile())
    assert isinstance(root, Element)


def test_profile_to_pbcore_root_tag():
    """Root element tag is pbcoreDescriptionDocument."""
    root = profile_to_pbcore(_minimal_profile())
    assert root.tag == "pbcoreDescriptionDocument"


def test_profile_to_pbcore_asset_type_episode():
    """pbcoreAssetType element has text 'Episode'."""
    root = profile_to_pbcore(_minimal_profile())
    asset_type = root.find("pbcoreAssetType")
    assert asset_type is not None
    assert asset_type.text == "Episode"


def test_profile_to_pbcore_identifier():
    """pbcoreIdentifier element uses episode_name."""
    root = profile_to_pbcore(_minimal_profile(episode_name="battle-of-the-x-planes"))
    identifier = root.find("pbcoreIdentifier")
    assert identifier is not None
    assert "battle-of-the-x-planes" in identifier.text


def test_profile_to_pbcore_identifier_with_season_episode():
    """Identifier uses NOVA-SxEy format when season and episode_number provided."""
    root = profile_to_pbcore(_minimal_profile(season="52", episode_number="01"))
    identifier = root.find("pbcoreIdentifier")
    assert "S52E01" in identifier.text


def test_profile_to_pbcore_series_title():
    """pbcoreTitle with titleType=Series has correct series name."""
    root = profile_to_pbcore(_minimal_profile(series="NOVA"))
    titles = root.findall("pbcoreTitle")
    series_titles = [t for t in titles if t.get("titleType") == "Series"]
    assert any(t.text == "NOVA" for t in series_titles)


def test_profile_to_pbcore_episode_title():
    """pbcoreTitle with titleType=Episode has correct episode title."""
    root = profile_to_pbcore(_minimal_profile(title="Black Holes Explained"))
    titles = root.findall("pbcoreTitle")
    ep_titles = [t for t in titles if t.get("titleType") == "Episode"]
    assert any(t.text == "Black Holes Explained" for t in ep_titles)


def test_profile_to_pbcore_hierarchy_subjects():
    """L1/L3 hierarchy names appear as pbcoreSubject elements."""
    profile = _minimal_profile(
        hierarchy={
            "L1": {"key": "L1:0", "name": "Physical Sciences"},
            "L3": {"key": "L3:5", "name": "Quantum Mechanics"},
        }
    )
    root = profile_to_pbcore(profile)
    subjects = root.findall("pbcoreSubject")
    subject_texts = [s.text for s in subjects]
    assert "Physical Sciences" in subject_texts
    assert "Quantum Mechanics" in subject_texts


def test_profile_to_pbcore_publisher_wgbh():
    """Publisher is always WGBH Educational Foundation."""
    root = profile_to_pbcore(_minimal_profile())
    publisher = root.find("pbcorePublisher")
    assert publisher is not None
    pub_name = publisher.find("publisher")
    assert pub_name is not None
    assert "WGBH" in pub_name.text


def test_profile_to_pbcore_air_date():
    """Air date is included when present."""
    root = profile_to_pbcore(_minimal_profile(air_date="2024-01-15"))
    date_el = root.find("pbcoreAssetDate")
    assert date_el is not None
    assert "2024-01-15" in date_el.text


# --- Coverage element tests ---


def _get_spatial_coverage_texts(root):
    """Helper: return list of coverage element texts where coverageType=Spatial."""
    results = []
    for cov in root.findall("pbcoreCoverage"):
        cov_type = cov.find("coverageType")
        if cov_type is not None and cov_type.text == "Spatial":
            val = cov.find("coverage")
            if val is not None:
                results.append(val.text)
    return results


def _get_temporal_coverage_texts(root):
    """Helper: return list of coverage element texts where coverageType=Temporal."""
    results = []
    for cov in root.findall("pbcoreCoverage"):
        cov_type = cov.find("coverageType")
        if cov_type is not None and cov_type.text == "Temporal":
            val = cov.find("coverage")
            if val is not None:
                results.append(val.text)
    return results


def _get_contributor_role_texts(root, role):
    """Return contributor element texts matching a given contributorRole."""
    results = []
    for contrib in root.findall("pbcoreContributor"):
        r = contrib.find("contributorRole")
        if r is not None and r.text == role:
            name_el = contrib.find("contributor")
            if name_el is not None:
                results.append(name_el.text)
    return results


def _get_subject_annotation_texts(root, annotation):
    """Return pbcoreSubject texts with a specific annotation attribute."""
    return [s.text for s in root.findall("pbcoreSubject") if s.get("annotation") == annotation]


def _get_technology_subject_texts(root):
    return [s.text for s in root.findall("pbcoreSubject") if s.get("annotation") == "technology"]


# Phase 1: Non-geographic spatial coverage


def test_boeing_not_in_spatial_coverage():
    """'Boeing' (a company) must not appear as a Spatial coverage element."""
    profile = _minimal_profile(enrichment={"extractions": {"locations": "Boeing\nEdwards Air Force Base"}})
    root = profile_to_pbcore(profile)
    texts = _get_spatial_coverage_texts(root)
    assert "Boeing" not in texts
    assert "Edwards Air Force Base" in texts


def test_pbs_org_not_in_spatial_coverage():
    """'PBS.org' must not appear as a Spatial coverage element."""
    profile = _minimal_profile(enrichment={"extractions": {"locations": "PBS.org\nFort Worth"}})
    root = profile_to_pbcore(profile)
    texts = _get_spatial_coverage_texts(root)
    assert "PBS.org" not in texts


def test_navy_destroyer_not_in_spatial_coverage():
    """'Navy Destroyer' must not appear as Spatial coverage."""
    profile = _minimal_profile(enrichment={"extractions": {"locations": "Navy Destroyer\nPalmdale"}})
    root = profile_to_pbcore(profile)
    texts = _get_spatial_coverage_texts(root)
    assert "Navy Destroyer" not in texts


def test_description_phrases_not_in_spatial_coverage():
    """Long description phrases containing 'facility' or 'miles away' are filtered."""
    profile = _minimal_profile(
        enrichment={
            "extractions": {
                "locations": ("Boeing facility with simulator\nControl room miles away\nEdwards Air Force Base")
            }
        }
    )
    root = profile_to_pbcore(profile)
    texts = _get_spatial_coverage_texts(root)
    assert "Boeing facility with simulator" not in texts
    assert "Control room miles away" not in texts
    assert "Edwards Air Force Base" in texts


# Phase 2: Organizations → pbcoreSubject


def test_organizations_not_in_contributor_elements():
    """Organizations must NOT appear as pbcoreContributor elements."""
    profile = _minimal_profile(enrichment={"extractions": {"organizations": "CPB\nFlight International\nCIA"}})
    root = profile_to_pbcore(profile)
    org_contributors = _get_contributor_role_texts(root, "Organization")
    assert "CPB" not in org_contributors
    assert "Flight International" not in org_contributors
    assert "CIA" not in org_contributors


def test_organizations_appear_as_subjects():
    """Organizations must appear as pbcoreSubject elements with annotation='organization'."""
    profile = _minimal_profile(enrichment={"extractions": {"organizations": "CPB\nFlight International"}})
    root = profile_to_pbcore(profile)
    org_subjects = _get_subject_annotation_texts(root, "organization")
    assert "CPB" in org_subjects
    assert "Flight International" in org_subjects


# Phase 3: Name normalization + location subsumption


def test_all_caps_person_name_title_cased():
    """ALL CAPS person names from transcript speaker labels are converted to title case."""
    profile = _minimal_profile(
        enrichment={
            "structured_entities": {
                "people": [
                    {"name": "ALDRIDGE", "role": "Test Pilot"},
                ]
            },
            "extractions": {},
        }
    )
    root = profile_to_pbcore(profile)
    contrib_names = [
        c.find("contributor").text for c in root.findall("pbcoreContributor") if c.find("contributor") is not None
    ]
    assert "ALDRIDGE" not in contrib_names
    assert "Aldridge" in contrib_names


def test_mixed_case_person_name_unchanged():
    """Names that are already title-cased are not modified."""
    profile = _minimal_profile(
        enrichment={
            "structured_entities": {
                "people": [
                    {"name": "Sweetman", "role": "Journalist"},
                ]
            },
            "extractions": {},
        }
    )
    root = profile_to_pbcore(profile)
    contrib_names = [
        c.find("contributor").text for c in root.findall("pbcoreContributor") if c.find("contributor") is not None
    ]
    assert "Sweetman" in contrib_names


def test_location_subsumption_dedup():
    """'Palmdale' is suppressed when 'Palmdale, California' is also present."""
    profile = _minimal_profile(
        enrichment={"extractions": {"locations": "Palmdale\nPalmdale, California\nEdwards Air Force Base"}}
    )
    root = profile_to_pbcore(profile)
    texts = _get_spatial_coverage_texts(root)
    assert "Palmdale, California" in texts
    assert "Palmdale" not in texts
    assert "Edwards Air Force Base" in texts


# Phase 4: Temporal coverage description filter


def test_description_string_not_in_temporal_coverage():
    """Long description phrases without a year number are not written as Temporal coverage."""
    profile = _minimal_profile(
        enrichment={
            "extractions": {
                "dates_and_time_periods": (
                    "the year the contract was initially awarded to the winning team\nearly 1997\nthe early 1990s"
                )
            }
        }
    )
    root = profile_to_pbcore(profile)
    texts = _get_temporal_coverage_texts(root)
    assert not any("contract was initially awarded" in t for t in texts)
    assert "early 1997" in texts


def test_valid_date_range_in_temporal_coverage():
    """Date ranges with year patterns pass through correctly."""
    profile = _minimal_profile(
        enrichment={"extractions": {"dates_and_time_periods": "1995-2001\nthe early 1990s\nlate 1990s"}}
    )
    root = profile_to_pbcore(profile)
    texts = _get_temporal_coverage_texts(root)
    assert "1995-2001" in texts


# Phase 6: Technology cross-category bleed


def test_person_name_not_in_technology_subjects():
    """A person name in the technology list must be filtered out."""
    profile = _minimal_profile(
        enrichment={
            "extractions": {
                "technology": ("Test Pilot Dennis O'Donoghue\nF-35 Joint Strike Fighter\nSTOVL propulsion system")
            }
        }
    )
    root = profile_to_pbcore(profile)
    tech_texts = _get_technology_subject_texts(root)
    assert "Test Pilot Dennis O'Donoghue" not in tech_texts
    assert "F-35 Joint Strike Fighter" in tech_texts


def test_statistic_string_not_in_technology_subjects():
    """A measurement string in the technology list must be filtered out."""
    profile = _minimal_profile(enrichment={"extractions": {"technology": "700-pound wing skin\nLIFT fan system"}})
    root = profile_to_pbcore(profile)
    tech_texts = _get_technology_subject_texts(root)
    assert "700-pound wing skin" not in tech_texts
    assert "LIFT fan system" in tech_texts


def test_event_string_not_in_technology_subjects():
    """An event phrase starting with a past-tense verb is filtered from technology."""
    profile = _minimal_profile(
        enrichment={"extractions": {"technology": "First flight of the X-35\nRolls-Royce LiftSystem"}}
    )
    root = profile_to_pbcore(profile)
    tech_texts = _get_technology_subject_texts(root)
    assert "First flight of the X-35" not in tech_texts
    assert "Rolls-Royce LiftSystem" in tech_texts


# --- Gold Standard Regression (skipped if fixture absent) ---
import pytest as _pytest

_GOLD_FIXTURE = os.path.join(
    os.path.dirname(__file__),
    "../../nova_testing/fixtures/battle-of-the-x-planes-gold.json",
)


@_pytest.mark.skipif(
    not os.path.exists(_GOLD_FIXTURE),
    reason="Gold-standard fixture not present (nova_testing/fixtures/battle-of-the-x-planes-gold.json)",
)
def test_gold_standard_pbcore_accuracy():
    """Generated PBCore XML must match known-good assertions for Battle of the X-Planes.

    Add nova_testing/fixtures/battle-of-the-x-planes-gold.json to enable this test.
    The fixture is the verbatim enricher output from a verified run.
    """
    import json

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../nova_testing"))
    from enricher_to_pbcore import enricher_to_profile

    with open(_GOLD_FIXTURE) as f:
        gold_data = json.load(f)

    profile = enricher_to_profile(gold_data, "battle-of-the-x-planes")
    root = profile_to_pbcore(profile)

    # People: must include the 6 previously-missing names
    contrib_texts = [
        c.find("contributor").text for c in root.findall("pbcoreContributor") if c.find("contributor") is not None
    ]
    # These 4 were previously dropped by the 30-person cap; now captured with cap=50
    required_people = [
        "Simon Hargreaves",
        "George Bible",
        "Barb Gleich",
        "Sam Wilson",
    ]
    for person in required_people:
        assert any(person.lower() in ct.lower() for ct in contrib_texts), (
            f"Missing required person in contributors: {person}"
        )

    # Organizations: must be subjects, not contributors
    org_contributors = _get_contributor_role_texts(root, "Organization")
    assert len(org_contributors) == 0, f"Organizations must not appear as pbcoreContributor: {org_contributors}"

    # Spatial coverage: Boeing must not be present
    spatial_texts = _get_spatial_coverage_texts(root)
    assert "Boeing" not in spatial_texts

    # Technology: no person names in tech subjects
    tech_texts = _get_technology_subject_texts(root)
    for person in required_people:
        assert not any(person.lower() in t.lower() for t in tech_texts), (
            f"Person name found in technology subjects: {person}"
        )


# --- Insight Library match subjects ---


def test_insight_matches_as_pbcore_subjects():
    """Matched insights appear as pbcoreSubject with authority=Transcript Pipeline Editorial Topics."""
    profile = _minimal_profile(
        match_data={
            "best_score": 0.92,
            "matched_insights": [
                {"name": "Space Exploration", "score": 0.95},
                {"name": "Military Aviation", "score": 0.88},
            ],
        }
    )
    root = profile_to_pbcore(profile)
    insight_subjects = [
        s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
    ]
    assert len(insight_subjects) == 2
    names = [s.text for s in insight_subjects]
    assert "Space Exploration" in names
    assert "Military Aviation" in names
    # Check score ref attribute
    for s in insight_subjects:
        assert s.get("annotation") == "insight-match"
        assert s.get("ref", "").startswith("score:")


def test_insight_match_score_in_annotations():
    """Insight match count and avg score appear as annotations."""
    profile = _minimal_profile(
        match_data={
            "matched_insights": [
                {"name": "Pattern A", "score": 0.90},
                {"name": "Pattern B", "score": 0.80},
            ],
        }
    )
    root = profile_to_pbcore(profile)
    annotations = {a.get("annotationType"): a.text for a in root.findall("pbcoreAnnotation")}
    assert annotations.get("insight_match_count") == "2"
    assert annotations.get("insight_avg_score") == "0.850"


def test_no_match_data_backwards_compatible():
    """Profile without match_data produces valid PBCore with no insight subjects."""
    profile = _minimal_profile()
    root = profile_to_pbcore(profile)
    insight_subjects = [
        s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
    ]
    assert len(insight_subjects) == 0
    annotations = {a.get("annotationType"): a.text for a in root.findall("pbcoreAnnotation")}
    assert "insight_match_count" not in annotations


def test_empty_match_data_backwards_compatible():
    """Profile with empty match_data dict produces no insight subjects."""
    profile = _minimal_profile(match_data={})
    root = profile_to_pbcore(profile)
    insight_subjects = [
        s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
    ]
    assert len(insight_subjects) == 0


def test_string_insight_names_handled():
    """Match data with plain string insight names (not dicts) still works."""
    profile = _minimal_profile(
        match_data={
            "matched_insights": ["Climate Science", "Ocean Currents"],
        }
    )
    root = profile_to_pbcore(profile)
    insight_subjects = [
        s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
    ]
    assert len(insight_subjects) == 2
    names = [s.text for s in insight_subjects]
    assert "Climate Science" in names
