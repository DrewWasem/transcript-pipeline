"""Real-content regression tests using the bundled public-domain sample.

The sample is an official U.S. House Science Committee hearing transcript
("Astronomy, Astrophysics, and Astrobiology", July 12, 2016, CHRG-114hhrg20916)
— a U.S. Government work, public domain under 17 U.S.C. § 105.

These tests exercise the deterministic pipeline stages against a full-length
(~119K chars) real document rather than synthetic fixtures: preprocessing
survival, segmentation, quote extraction, profile assembly, and PBCore export.
No LLM and no network are required.
"""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pipeline.episode_profiler import build_episode_profile
from pipeline.ner_guided import strip_sponsor_blocks
from pipeline.pbcore_exporter import profile_to_pbcore
from pipeline.quote_extractor import extract_notable_statements, extract_quotes
from pipeline.text_preprocessor import split_transcript, strip_production_credits

SAMPLE = Path(__file__).resolve().parent.parent / "docs" / "samples" / "house-hearing-astrobiology-2016.txt"

pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="public hearing sample not present")


@pytest.fixture(scope="module")
def hearing_text() -> str:
    return SAMPLE.read_text()


def test_sample_provenance_header_intact(hearing_text):
    """The file must remain the verbatim GPO text (guards accidental replacement)."""
    first_lines = hearing_text.lstrip().splitlines()[:2]
    assert "House Hearing, 114 Congress" in first_lines[0]
    assert "U.S. Government Publishing Office" in first_lines[1]
    assert len(hearing_text) > 100_000


def test_preprocessing_preserves_content(hearing_text):
    """Credit/sponsor stripping must not destroy a document that has no sponsor blocks."""
    cleaned = strip_sponsor_blocks(strip_production_credits(hearing_text))
    assert len(cleaned) > 0.9 * len(hearing_text)
    assert "ASTROBIOLOGY" in cleaned.upper()


def test_segmentation_fallback_path(hearing_text, monkeypatch):
    """Keyword/length fallback segmentation handles the full document offline."""
    import pipeline.text_preprocessor as tp

    monkeypatch.setattr(tp, "_get_sentence_embedder", lambda: None)
    segments = split_transcript(hearing_text)
    assert len(segments) >= 8
    assert all(seg["text"].strip() for seg in segments)


def test_segmentation_embedding_path(hearing_text):
    """Embedding-based segmentation on the real document (skips if model unavailable)."""
    import pipeline.text_preprocessor as tp

    if os.environ.get("CI"):
        pytest.skip("embedding model download skipped in CI")
    if tp._get_sentence_embedder() is None:
        pytest.skip("sentence embedder not available in this environment")
    segments = split_transcript(hearing_text)
    # Observed 39 on first run; band is generous so model drift doesn't flake.
    assert 8 <= len(segments) <= 60


def test_quote_extraction_runs_on_real_text(hearing_text):
    quotes = extract_quotes(hearing_text)
    notable = extract_notable_statements(hearing_text)
    assert isinstance(quotes, list)
    assert isinstance(notable, list)
    for q in quotes:
        assert q.get("text")


def test_profile_and_pbcore_from_real_document(hearing_text):
    """Deterministic enrichment shell -> profile -> well-formed PBCore XML."""
    enrichment = {
        "_title": "Astronomy, Astrophysics, and Astrobiology",
        "description": "Joint House Science Committee hearing, July 12, 2016.",
        "chunk_count": 39,
        "structured_entities": {},
        "stats": {"input_chars": len(hearing_text)},
    }
    profile = build_episode_profile("house-hearing-astrobiology-2016", enrichment, None, None, [], "test-run")
    assert profile["title"] == "Astronomy, Astrophysics, and Astrobiology"
    assert profile["series"] == "Unknown"  # no _series metadata -> neutral default

    root = profile_to_pbcore(profile)
    xml_bytes = ET.tostring(root, encoding="utf-8")
    reparsed = ET.fromstring(xml_bytes)  # round-trip proves well-formedness
    assert reparsed.tag.endswith("pbcoreDescriptionDocument")
    titles = [t.text for t in reparsed.iter() if t.tag.endswith("pbcoreTitle")]
    assert "Astronomy, Astrophysics, and Astrobiology" in titles


def test_published_example_outputs_match_schema():
    """The committed no-llm example outputs stay parseable and structurally sane."""
    example = SAMPLE.parent.parent / "examples" / "house-hearing-astrobiology-2016" / "no-llm"
    if not example.exists():
        pytest.skip("published example outputs not present")
    enriched = json.loads((example / "enriched.json").read_text())
    assert enriched["chunk_count"] >= 8
    root = ET.parse(example / "pbcore.xml").getroot()
    assert root.tag.endswith("pbcoreDescriptionDocument")
