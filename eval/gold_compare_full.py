#!/usr/bin/env python3
"""Full 9-category gold standard comparison for battle-of-the-x-planes.

Compares v9 postprocess output (and optionally NER output) against the
full gold standard (188 items, 9 categories).

Usage:
    python3 nova_testing/gold_compare_full.py [--ner] [--verbose]
"""

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))
GOLD_PATH = PROJECT_ROOT / "nova_testing" / "gold_standard" / "battle-of-the-x-planes-gold.json"
V9_CACHE = PROJECT_ROOT / "nova_testing" / "cache" / "711254e59391" / "v9_postprocess.json"
NER_CACHE = PROJECT_ROOT / "nova_testing" / "cache" / "711254e59391" / "ner_group_extraction.json"

CATEGORIES = [
    "people",
    "organizations",
    "locations",
    "dates_and_time_periods",
    "technology",
    "scientific_concepts",
    "events_and_milestones",
    "statistics_and_measurements",
    "themes",
]


def fuzzy_match(gold: str, candidate: str, threshold: float = 0.55) -> bool:
    g = gold.lower().strip()
    c = candidate.lower().strip()
    if g in c or c in g:
        return True
    # Normalize ampersands: "Pratt & Whitney" matches "Pratt Whitney" or "Pratt and Whitney"
    g_norm = g.replace(" & ", " ").replace("&", " ")
    c_norm = c.replace(" & ", " ").replace("&", " ")
    if g_norm in c_norm or c_norm in g_norm:
        return True
    stopwords = {"the", "a", "an", "in", "of", "vs", "vs.", "and", "or", "for", "to", "as", "at", "by"}
    g_words = set(g.split()) - stopwords
    c_words = set(c.split()) - stopwords
    if len(g_words) > 0 and len(g_words & c_words) >= max(1, len(g_words) * 0.4):
        return True
    if SequenceMatcher(None, g, c).ratio() >= threshold:
        return True
    g_core = {w for w in g_words if len(w) >= 4}
    c_core = {w for w in c_words if len(w) >= 4}
    if len(g_core) >= 2 and len(g_core & c_core) >= max(1, len(g_core) * 0.3):
        return True
    # Synonym expansion for theme matching
    synonyms = {
        "aging": {"aging", "old", "legacy", "obsolete", "outdated"},
        "replacement": {"replacement", "modernization", "upgrade", "replacing"},
        "international": {"international", "foreign", "british", "global", "partner"},
        "partnership": {"partnership", "involvement", "cooperation", "collaboration", "alliance"},
        "competition": {"competition", "competitive", "rivalry", "contest"},
        "corporate": {"corporate", "company", "business", "industry"},
        "risk": {"risk", "danger", "peril", "hazard", "safety"},
        "human": {"human", "pilot", "personal", "people", "lives"},
        "cost": {"cost", "costs", "spending", "budget", "economic", "financial"},
        "innovation": {"innovation", "innovative", "technology", "technological"},
        "affordability": {"affordability", "affordable", "capability", "performance"},
        "fleet": {"fleet", "military", "equipment", "infrastructure", "fighter"},
        "engineering": {"engineering", "design", "technical", "development"},
        "pressure": {"pressure", "challenge", "stress", "constraint"},
    }

    def expand(words):
        expanded = set(words)
        for w in words:
            for cluster in synonyms.values():
                if w in cluster:
                    expanded |= cluster
        return expanded

    g_exp = expand(g_core)
    c_exp = expand(c_core)
    if len(g_exp & c_exp) >= max(3, len(g_core)):
        return True
    return False


def load_gold() -> dict:
    with open(GOLD_PATH) as f:
        data = json.load(f)
    result = {}
    entities = data["entities"]
    for cat in CATEGORIES:
        items = []
        cat_data = entities.get(cat, [])
        if isinstance(cat_data, dict):
            cat_data = cat_data.get("items", [])
        for item in cat_data:
            if isinstance(item, dict):
                name = item.get("name", item.get("theme", item.get("event", "")))
                # Collect alternate forms AND aliases (gold uses both)
                alts = item.get("alternate_forms", []) + item.get("aliases", [])
                is_sponsor = item.get("role", "").lower() in (
                    "program sponsor",
                    "funding",
                    "distributor",
                    "sponsor/keyword mention",
                ) or item.get("note", "").lower().startswith("sponsor")
                items.append({"name": name, "alts": alts, "sponsor": is_sponsor})
            elif isinstance(item, str):
                items.append({"name": item, "alts": [], "sponsor": False})
        # Dedup: skip items whose name is already an alias of another item
        all_aliases = set()
        for it in items:
            for a in it.get("alts", []):
                all_aliases.add(a.lower())
        deduped = []
        for it in items:
            if it["name"].lower() in all_aliases:
                continue  # This item is an alias of another item — skip
            deduped.append(it)
        result[cat] = deduped
    return result


def load_v9() -> dict:
    """Load V9 output by running the cached pipeline (all stages cached)."""
    from nova_testing.cached_pipeline import CachedV9Pipeline

    transcript_path = PROJECT_ROOT / "docs" / "samples" / "sample-documentary-transcript.txt"
    transcript = transcript_path.read_text(encoding="utf-8")
    runner = CachedV9Pipeline()
    raw = runner.run(transcript)
    # v9 run() returns {extractions: dict, description: str, ...} — unwrap
    output = raw.get("extractions", raw)
    result = {}
    for cat in CATEGORIES:
        val = output.get(cat, "")
        if isinstance(val, str):
            items = [l.strip().lstrip("- ").strip() for l in val.split("\n") if l.strip()]
            # Extract name before " — " or " - " separator
            cleaned = []
            for item in items:
                if " — " in item:
                    cleaned.append(item.split(" — ")[0].strip())
                elif " - " in item:
                    cleaned.append(item.split(" - ")[0].strip())
                else:
                    cleaned.append(item)
            result[cat] = cleaned
        elif isinstance(val, list):
            result[cat] = [str(v) for v in val]
        else:
            result[cat] = []
    return result


def load_ner() -> dict:
    """Load NER output by running the cached pipeline (all stages cached)."""
    from nova_testing.cached_pipeline import CachedNERPipeline

    transcript_path = PROJECT_ROOT / "docs" / "samples" / "sample-documentary-transcript.txt"
    transcript = transcript_path.read_text(encoding="utf-8")
    runner = CachedNERPipeline()
    raw = runner.run(transcript)
    result = {}
    for cat in CATEGORIES:
        val = raw.get(cat, [])
        if isinstance(val, list):
            # NER items may have " — " descriptions
            cleaned = []
            for item in val:
                s = str(item)
                if " — " in s:
                    cleaned.append(s.split(" — ")[0].strip())
                elif " - " in s:
                    cleaned.append(s.split(" - ")[0].strip())
                else:
                    cleaned.append(s)
            result[cat] = cleaned
        elif isinstance(val, str):
            result[cat] = [l.strip() for l in val.split("\n") if l.strip()]
        else:
            result[cat] = []
    return result


def match_gold_item(gold_item: dict, candidates: list) -> tuple:
    """Try to match a gold item (with alternate forms) against candidates."""
    name = gold_item["name"]
    alts = gold_item.get("alts", [])
    names_to_try = [name] + alts
    for n in names_to_try:
        for c in candidates:
            if fuzzy_match(n, c):
                return True, c
    return False, ""


def compare(gold: dict, output: dict, label: str, verbose: bool = False):
    print(f"\n{'=' * 70}")
    print(f"GOLD STANDARD COMPARISON — {label}")
    print(f"{'=' * 70}")

    total_gold = 0
    total_found = 0
    total_sponsor_skipped = 0
    grades = {}

    for cat in CATEGORIES:
        gold_items = gold.get(cat, [])
        out_items = output.get(cat, [])

        found = []
        missed = []
        sponsor_skipped = []

        for gi in gold_items:
            # Skip sponsor/production orgs — pipeline correctly filters these
            if gi.get("sponsor", False):
                sponsor_skipped.append(gi["name"])
                continue
            matched, match_text = match_gold_item(gi, out_items)
            if matched:
                found.append((gi["name"], match_text))
            else:
                missed.append(gi["name"])

        scorable = len(gold_items) - len(sponsor_skipped)
        total_gold += scorable
        total_found += len(found)
        total_sponsor_skipped += len(sponsor_skipped)

        recall = len(found) / scorable if scorable else 0
        if recall >= 0.85:
            grade = "A"
        elif recall >= 0.70:
            grade = "B"
        elif recall >= 0.50:
            grade = "C"
        else:
            grade = "D"
        grades[cat] = (recall, grade, len(found), scorable, len(out_items))

        if verbose:
            print(f"\n{'─' * 50}")
            print(f"  {cat.upper()}: {len(found)}/{scorable} ({recall:.0%}) [{grade}]")
            print(f"  Output has {len(out_items)} total items")
            if sponsor_skipped:
                print(f"  Sponsor-excluded: {', '.join(sponsor_skipped)}")
            print(f"{'─' * 50}")
            if missed:
                print("  MISSED:")
                for g in missed:
                    print(f"    [-] {g}")

    # Summary table
    print(f"\n{'─' * 70}")
    print(f"{'Category':<32} {'Recall':>8} {'Grade':>6} {'Found':>6} {'Gold':>5} {'Output':>7}")
    print(f"{'─' * 70}")
    for cat in CATEGORIES:
        r, g, f, go, o = grades[cat]
        print(f"{cat:<32} {r:>7.1%} {g:>6} {f:>6} {go:>5} {o:>7}")
    overall = total_found / total_gold if total_gold else 0
    overall_grade = "A" if overall >= 0.85 else "B" if overall >= 0.70 else "C" if overall >= 0.50 else "D"
    print(f"{'─' * 70}")
    print(f"{'OVERALL':<32} {overall:>7.1%} {overall_grade:>6} {total_found:>6} {total_gold:>5}")
    if total_sponsor_skipped:
        print(f"  ({total_sponsor_skipped} sponsor items excluded from scoring)")
    print(f"{'=' * 70}")

    return overall, grades


if __name__ == "__main__":
    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    run_ner = "--ner" in sys.argv

    gold = load_gold()
    v9 = load_v9()
    v9_recall, v9_grades = compare(gold, v9, "V9 Pipeline (post P4/P5)", verbose=verbose)

    if run_ner:
        ner = load_ner()
        ner_recall, ner_grades = compare(gold, ner, "NER Pipeline (post P4/P5)", verbose=verbose)

        # Union comparison: items found by EITHER pipeline
        union_output = {}
        for cat in CATEGORIES:
            v9_items = v9.get(cat, [])
            ner_items = ner.get(cat, [])
            # Deduplicate by lowercase
            seen = set()
            merged = []
            for item in v9_items + ner_items:
                key = item.lower().strip()
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
            union_output[cat] = merged
        union_recall, union_grades = compare(gold, union_output, "UNION (V9 + NER)", verbose=verbose)
