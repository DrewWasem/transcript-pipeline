"""
Three-Output Pipeline — End-to-End Tests
==============================================
Validates the full three-output pipeline flow without requiring Ollama or a live DB.
LLM and DB calls are mocked; real pipeline logic (build_episode_profile, profile_to_pbcore)
is exercised.

Three outputs under test:
  1. Discovery Report  — enrichment dict → episode profile
  2. Match Report      — insight_library_matches augmentation → profile match_data
  3. PBCore Export     — profile (with/without match_data) → PBCore 2.1 XML
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from xml.etree.ElementTree import Element, tostring

import pytest

from pipeline.episode_profiler import build_episode_profile
from pipeline.pbcore_exporter import profile_to_pbcore

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_EPISODE_NAME = "black-hole-apocalypse"
_PIPELINE_RUN_ID = "run_e2e_test_001"


def _realistic_enrichment(**overrides) -> dict:
    """Return a realistic enrichment dict that mirrors real pipeline output."""
    base = {
        "_title": "Black Hole Apocalypse",
        "_season": "45",
        "_episode_number": "02",
        "_model": "qwen2.5:7b",
        "_duration_seconds": 3540,
        "description": (
            "This episode explores the science of black holes — from stellar-mass "
            "objects to the supermassive giants lurking at galactic centers — and "
            "the astronomers racing to image them for the first time."
        ),
        "extractions": {
            "themes": "gravity and spacetime\ncosmic evolution\nlight and darkness",
            "technology": "Event Horizon Telescope\nVLBI array\nradio interferometry",
            "scientific_concepts": "general relativity\nsingularity\nHawking radiation\nevent horizon",
            "people": "Janna Levin\nShep Doeleman\nKatie Bouman",
            "organizations": "MIT Haystack Observatory\nEvent Horizon Telescope Collaboration",
            "locations": "Chile\nHawaii\nSouth Pole Station",
            "dates_and_time_periods": "April 2019\n1915\nearly 20th century",
            "events_and_milestones": "First image of M87 black hole released\nEHT observations completed",
            "statistics_and_measurements": "6.5 billion solar masses\n55 million light-years",
        },
        "structured_entities": {
            "people": [
                {"name": "Janna Levin", "role": "Physicist", "affiliation": "Barnard College"},
                {"name": "Shep Doeleman", "role": "Astronomer", "affiliation": "MIT"},
                {"name": "Katie Bouman", "role": "Computer Scientist", "affiliation": "MIT"},
            ]
        },
        "description_tiers": {
            "headline": "Inside the most extreme objects in the universe.",
            "short": "NOVA travels to the front lines of black hole science.",
            "long": (
                "Janna Levin takes viewers on a journey to understand black holes — "
                "how they form, grow, and reshape the cosmos around them."
            ),
        },
        "quality": {"grade": "A", "score": 0.91, "issues": []},
        "stats": {"air_date": "2018-01-10", "chunk_count": 12, "entity_count": 18},
        "summary": "Documentary on black hole science and the Event Horizon Telescope project.",
    }
    base.update(overrides)
    return base


def _minimal_profile(**overrides) -> dict:
    """Minimal valid episode profile (mirrors test_nova_pbcore_exporter pattern)."""
    base = {
        "episode_name": _EPISODE_NAME,
        "title": "Black Hole Apocalypse",
        "series": "NOVA",
        "hierarchy": {},
        "enrichment": {"extractions": {}},
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Output 1 — Discovery Report tests
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestDiscoveryReport:
    """Output 1: enrichment dict → build_episode_profile() → discovery profile."""

    def test_profile_has_required_keys(self):
        """Profile returned by build_episode_profile contains all required top-level keys."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        required = {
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
            "pipeline_run_id",
            "entity_count",
            "quality_grade",
            "duration_secs",
            "match_data",
        }
        assert required.issubset(profile.keys())

    def test_title_propagated(self):
        """Title from enrichment _title field is used as profile title."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["title"] == "Black Hole Apocalypse"

    def test_entity_count_from_structured_entities(self):
        """entity_count reflects all structured entity lists."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        # 3 people in structured_entities
        assert profile["entity_count"] == 3

    def test_quality_grade_extracted(self):
        """quality_grade is pulled from the enrichment quality dict."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["quality_grade"] == "A"

    def test_description_tiers_stored_in_enrichment(self):
        """Description tiers are preserved inside the profile enrichment block."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        tiers = profile["enrichment"]["description_tiers"]
        assert "headline" in tiers
        assert "short" in tiers
        assert "long" in tiers

    def test_fine_tags_extracted_from_extractions(self):
        """Fine tags are derived from themes, technology, and scientific_concepts fields."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=["black-holes", "relativity"],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        # Fine tags must be a list (may be empty if all items fail slug filter)
        assert isinstance(profile["fine_tags"], list)
        # L7 tags passed in must be present
        assert profile["l7_tags"] == ["black-holes", "relativity"]

    def test_slug_to_title_fallback(self):
        """When _title is absent, episode slug is converted to a title."""
        enrichment = _realistic_enrichment()
        del enrichment["_title"]
        profile = build_episode_profile(
            episode_name="battle-of-the-x-planes",
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["title"] == "Battle of the X Planes"

    def test_duration_secs_propagated(self):
        """_duration_seconds from enrichment appears as duration_secs in profile."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["duration_secs"] == 3540


# ---------------------------------------------------------------------------
# Output 2 — Match Report tests
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestMatchReport:
    """Output 2: insight_library_matches augmentation → profile contains match data."""

    def _make_mock_matches(self) -> list[dict]:
        return [
            {"name": "Black Hole Physics", "score": 0.94, "category": "science"},
            {"name": "Space Telescope Imaging", "score": 0.87, "category": "technology"},
            {"name": "Gravitational Waves", "score": 0.82, "category": "science"},
        ]

    def test_insight_library_matches_in_enrichment_reach_profile(self):
        """insight_library_matches on the enrichment dict is surfaced in profile match_data."""
        mock_matches = self._make_mock_matches()
        enrichment = _realistic_enrichment(insight_library_matches=mock_matches)
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["match_data"] is not None
        matched = profile["match_data"]["matched_insights"]
        assert len(matched) == 3
        names = [m["name"] for m in matched]
        assert "Black Hole Physics" in names

    def test_match_scores_preserved(self):
        """Scores from insight_library_matches are preserved in profile match_data."""
        mock_matches = self._make_mock_matches()
        enrichment = _realistic_enrichment(insight_library_matches=mock_matches)
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        scores = {m["name"]: m["score"] for m in profile["match_data"]["matched_insights"]}
        assert scores["Black Hole Physics"] == pytest.approx(0.94)
        assert scores["Gravitational Waves"] == pytest.approx(0.82)

    def test_match_data_from_entity_matching_takes_precedence(self):
        """When match_data already has matched_insights (from entity matching),
        enrichment insight_library_matches do NOT overwrite it."""
        entity_matches = {
            "matched_insights": [{"name": "From Entity Matcher", "score": 0.99}],
            "best_score": 0.99,
        }
        enrichment = _realistic_enrichment(insight_library_matches=[{"name": "From Enrichment", "score": 0.80}])
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=entity_matches,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        names = [m["name"] for m in profile["match_data"]["matched_insights"]]
        assert "From Entity Matcher" in names
        assert "From Enrichment" not in names

    def test_no_matches_produces_none_match_data(self):
        """Profile with no match sources produces match_data=None."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["match_data"] is None


# ---------------------------------------------------------------------------
# Output 3 — PBCore Export tests
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestPBCoreExport:
    """Output 3: profile (with/without match_data) → profile_to_pbcore() → PBCore XML."""

    def _profile_with_matches(self) -> dict:
        return _minimal_profile(
            episode_name=_EPISODE_NAME,
            title="Black Hole Apocalypse",
            series="NOVA",
            season="45",
            episode_number="02",
            hierarchy={
                "L1": {"name": "Science & Nature"},
                "L2": {"name": "Astronomy & Cosmology"},
            },
            enrichment={
                "extractions": {
                    "themes": "gravity and spacetime\ncosmic evolution",
                    "scientific_concepts": "general relativity\nsingularity",
                    "organizations": "MIT Haystack Observatory",
                    "locations": "Chile\nHawaii",
                    "dates_and_time_periods": "April 2019\n1915",
                },
                "structured_entities": {
                    "people": [
                        {"name": "Janna Levin", "role": "Physicist", "affiliation": "Barnard College"},
                    ]
                },
                "description_tiers": {
                    "headline": "Inside the most extreme objects in the universe.",
                    "long": "A journey through black hole science.",
                },
                "stats": {},
            },
            match_data={
                "best_score": 0.94,
                "matched_insights": [
                    {"name": "Black Hole Physics", "score": 0.94},
                    {"name": "Space Telescope Imaging", "score": 0.87},
                    {"name": "Gravitational Waves", "score": 0.82},
                ],
            },
        )

    def test_pbcore_insight_subjects_present(self):
        """pbcoreSubject elements with subjectAuthorityUsed='Transcript Pipeline Editorial Topics' are present."""
        root = profile_to_pbcore(self._profile_with_matches())
        insight_subjects = [
            s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
        ]
        assert len(insight_subjects) == 3

    def test_pbcore_insight_subject_names(self):
        """Each matched insight name appears as the text of a pbcoreSubject element."""
        root = profile_to_pbcore(self._profile_with_matches())
        insight_names = [
            s.text for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
        ]
        assert "Black Hole Physics" in insight_names
        assert "Space Telescope Imaging" in insight_names
        assert "Gravitational Waves" in insight_names

    def test_pbcore_insight_annotation_attribute(self):
        """All insight subjects carry annotation='insight-match'."""
        root = profile_to_pbcore(self._profile_with_matches())
        for s in root.findall("pbcoreSubject"):
            if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics":
                assert s.get("annotation") == "insight-match"

    def test_pbcore_insight_score_ref_attribute(self):
        """Each insight subject has a ref='score:X.XXX' attribute."""
        root = profile_to_pbcore(self._profile_with_matches())
        for s in root.findall("pbcoreSubject"):
            if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics":
                ref = s.get("ref", "")
                assert ref.startswith("score:"), f"Expected score: ref, got {ref!r}"

    def test_pbcore_match_count_annotation(self):
        """insight_match_count annotation equals number of matched insights."""
        root = profile_to_pbcore(self._profile_with_matches())
        annotations = {a.get("annotationType"): a.text for a in root.findall("pbcoreAnnotation")}
        assert annotations.get("insight_match_count") == "3"

    def test_pbcore_avg_score_annotation(self):
        """insight_avg_score annotation is the mean of match scores formatted to 3 dp."""
        root = profile_to_pbcore(self._profile_with_matches())
        annotations = {a.get("annotationType"): a.text for a in root.findall("pbcoreAnnotation")}
        avg = float(annotations.get("insight_avg_score", "0"))
        expected = (0.94 + 0.87 + 0.82) / 3
        assert avg == pytest.approx(expected, abs=0.001)

    def test_pbcore_standard_elements_still_present(self):
        """Standard PBCore elements (title, series, identifier) are still emitted alongside insight subjects."""
        root = profile_to_pbcore(self._profile_with_matches())
        # Series title
        titles = root.findall("pbcoreTitle")
        series_titles = [t for t in titles if t.get("titleType") == "Series"]
        assert any(t.text == "NOVA" for t in series_titles)
        # Episode title
        ep_titles = [t for t in titles if t.get("titleType") == "Episode"]
        assert any(t.text == "Black Hole Apocalypse" for t in ep_titles)
        # Identifier
        identifier = root.find("pbcoreIdentifier")
        assert identifier is not None
        assert "S45E02" in identifier.text
        # Publisher
        publisher = root.find("pbcorePublisher")
        assert publisher is not None


# ---------------------------------------------------------------------------
# Full pipeline flow — chain all three outputs
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestFullPipelineChain:
    """Chain discovery → match augmentation → PBCore export in one flow."""

    def test_full_pipeline_all_outputs_populated(self):
        """Start with raw enrichment, add match data, generate PBCore.
        All three outputs must be non-empty and internally consistent."""
        # Step 1: Discovery — build profile from enrichment
        enrichment = _realistic_enrichment(
            insight_library_matches=[
                {"name": "Black Hole Physics", "score": 0.94},
                {"name": "Event Horizon Telescope", "score": 0.90},
            ]
        )
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=["black-holes", "cosmology"],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )

        # Step 2: Match Report — match_data is populated from enrichment augmentation
        assert profile["match_data"] is not None
        assert len(profile["match_data"]["matched_insights"]) == 2

        # Step 3: PBCore Export — generate XML from profile
        root = profile_to_pbcore(profile)
        assert isinstance(root, Element)

        # Insight subjects appear in PBCore
        insight_subjects = [
            s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
        ]
        assert len(insight_subjects) == 2

        # Annotations reference the correct pipeline run
        annotations = {a.get("annotationType"): a.text for a in root.findall("pbcoreAnnotation")}
        assert annotations.get("pipeline_run_id") == _PIPELINE_RUN_ID
        assert annotations.get("insight_match_count") == "2"

        # XML is serialisable (no encoding errors)
        xml_str = tostring(root, encoding="unicode")
        assert "pbcoreDescriptionDocument" in xml_str
        assert "Black Hole Physics" in xml_str

    def test_full_pipeline_quality_grade_consistent(self):
        """quality_grade in the profile matches the enrichment quality.grade."""
        enrichment = _realistic_enrichment()
        profile = build_episode_profile(
            episode_name=_EPISODE_NAME,
            enrichment=enrichment,
            match_data=None,
            show_grouping=None,
            l7_tags=[],
            pipeline_run_id=_PIPELINE_RUN_ID,
        )
        assert profile["quality_grade"] == enrichment["quality"]["grade"]


# ---------------------------------------------------------------------------
# Backwards compatibility — no match_data
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestBackwardsCompatibility:
    """Profiles without match_data must still produce valid PBCore."""

    def test_no_match_data_produces_valid_pbcore(self):
        """Profile without match_data produces a valid PBCore XML element."""
        profile = _minimal_profile()
        root = profile_to_pbcore(profile)
        assert isinstance(root, Element)
        assert root.tag == "pbcoreDescriptionDocument"

    def test_no_insight_subjects_when_no_match_data(self):
        """No pbcoreSubject with Transcript Pipeline Editorial Topics authority when match_data is absent."""
        profile = _minimal_profile()
        root = profile_to_pbcore(profile)
        insight_subjects = [
            s for s in root.findall("pbcoreSubject") if s.get("subjectAuthorityUsed") == "Transcript Pipeline Editorial Topics"
        ]
        assert len(insight_subjects) == 0

    def test_no_insight_annotations_when_no_match_data(self):
        """insight_match_count and insight_avg_score annotations absent when no matches."""
        profile = _minimal_profile()
        root = profile_to_pbcore(profile)
        annotations = {a.get("annotationType"): a.text for a in root.findall("pbcoreAnnotation")}
        assert "insight_match_count" not in annotations
        assert "insight_avg_score" not in annotations

    def test_publisher_always_present(self):
        """WGBH publisher is always emitted regardless of match_data."""
        profile = _minimal_profile()
        root = profile_to_pbcore(profile)
        publisher = root.find("pbcorePublisher")
        assert publisher is not None
        pub_name = publisher.find("publisher")
        assert "WGBH" in pub_name.text
