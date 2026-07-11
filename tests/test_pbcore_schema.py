"""PBCore 2.1 schema-compliance tests — the export must validate, not just parse.

Regression origin: the exporter originally emitted a `subjectAuthorityUsed`
attribute on pbcoreSubject (a PBCore 1.x-ism); the official 2.1 XSD only
allows `source`/`ref` there. These tests validate real generated documents
against the vendored official schema.
"""

from pathlib import Path
from xml.etree.ElementTree import tostring

import pytest

pytest.importorskip("lxml", reason="lxml required for XSD validation")

from pipeline.pbcore_exporter import profile_to_pbcore
from pipeline.pbcore_validator import validate_pbcore

ROOT = Path(__file__).resolve().parent.parent


def _xml_bytes(profile: dict) -> bytes:
    return tostring(profile_to_pbcore(profile), encoding="utf-8")


def test_entity_rich_profile_validates():
    """A profile with subjects/entities (the case that used to fail) must validate."""
    profile = {
        "episode_name": "schema-check",
        "title": "Schema Check Episode",
        "series": "Unknown",
        "ai_description": "A profile dense enough to exercise subject elements.",
        "enrichment": {
            "structured_entities": {
                "people": [{"name": "Dr. Ada Example", "role_type": "expert"}],
                "organizations": [{"name": "Example Institute", "org_type": "research"}],
                "locations": [{"name": "Southern Ocean"}],
                "technology": [{"name": "Autonomous Glider"}],
                "scientific_concepts": [{"name": "Thermohaline Circulation"}],
                "themes": [{"name": "Climate Feedback Loops"}],
            }
        },
        "l7_tags": ["ocean-currents"],
        "fine_tags": ["deep water formation"],
        "hierarchy": {},
        "quality_grade": "A",
        "entity_count": 6,
    }
    ok, errors = validate_pbcore(_xml_bytes(profile))
    assert ok is True, f"schema errors: {errors}"


def test_minimal_profile_validates():
    ok, errors = validate_pbcore(_xml_bytes({"episode_name": "min", "title": "Minimal", "series": "Unknown"}))
    assert ok is True, f"schema errors: {errors}"


@pytest.mark.parametrize("variant", ["no-llm", "enriched"])
def test_published_examples_validate(variant):
    xml_path = ROOT / "docs" / "examples" / "house-hearing-astrobiology-2016" / variant / "pbcore.xml"
    if not xml_path.exists():
        pytest.skip(f"published example {variant} not present")
    ok, errors = validate_pbcore(xml_path.read_bytes())
    assert ok is True, f"{variant}: {errors}"


def test_validator_reports_invalid_xml():
    ok, errors = validate_pbcore(b"<pbcoreDescriptionDocument><bogus/></pbcoreDescriptionDocument>")
    assert ok is False
    assert errors
