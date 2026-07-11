"""Tests for the gold-standard comparison harness CLI (eval/gold_compare_full.py)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("gold_compare_full", ROOT / "eval" / "gold_compare_full.py")
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)


def _write(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data))
    return path


def _gold(tmp_path):
    return _write(
        tmp_path / "gold.json",
        {
            "episode": "test",
            "entities": {
                "people": [
                    {"name": "Dr. Ines Calvo", "aliases": ["Ines Calvo"]},
                    {"name": "Marcus Oyelaran"},
                ],
                "organizations": [
                    {"name": "Thalassa Institute"},
                    {"name": "Meridian Science Foundation", "role": "Program Sponsor"},
                ],
                "technology": [{"name": "Benthic Array"}],
            },
        },
    )


def _enriched(tmp_path):
    return _write(
        tmp_path / "enriched.json",
        {
            "structured_entities": {
                "people": [{"name": "Ines Calvo"}, {"name": "Dr. Marcus Oyelaran"}],
                "organizations": [{"name": "the Thalassa Institute"}],
                "technology": [{"name": "Benthic Array — seafloor sensor lattice"}],
            }
        },
    )


def test_cli_end_to_end(tmp_path, capsys):
    rc = gc.main(["--gold", str(_gold(tmp_path)), "--enriched", str(_enriched(tmp_path))])
    out = capsys.readouterr().out
    assert rc == 0
    assert "OVERALL" in out
    assert "100.0%" in out  # all scorable gold items matched on this fixture


def test_alias_and_fuzzy_matching(tmp_path):
    gold = gc.load_gold(_gold(tmp_path))
    output = gc.load_enriched(_enriched(tmp_path))
    matched, text = gc.match_gold_item(gold["people"][0], output["people"])
    assert matched and "Calvo" in text
    # " — description" suffixes are stripped by the loader
    assert output["technology"] == ["Benthic Array"]


def test_sponsor_items_excluded_from_scoring(tmp_path, capsys):
    gc.main(["--gold", str(_gold(tmp_path)), "--enriched", str(_enriched(tmp_path))])
    out = capsys.readouterr().out
    assert "1 sponsor items excluded" in out


def test_missing_files_exit_code(tmp_path):
    rc = gc.main(["--gold", str(tmp_path / "nope.json"), "--enriched", str(tmp_path / "also-nope.json")])
    assert rc == 2
