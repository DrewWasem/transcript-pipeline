#!/usr/bin/env python3
"""Gold-standard comparison: score pipeline extraction output against labeled truth.

Compares an enriched.json produced by the pipeline against a hand-labeled gold
file (format documented in eval/README.md) and reports per-category recall,
precision, and F1 with fuzzy matching (substring, word-overlap, sequence
similarity, alias resolution).

Usage:
    python eval/gold_compare_full.py \\
        --gold eval/gold_standard/my-episode-gold.json \\
        --enriched output/my-episode-slug/enriched.json [--verbose]
"""

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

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

# Generic synonym clusters for theme-style matching (labels are paraphrases).
SYNONYMS = {
    "aging": {"aging", "old", "legacy", "obsolete", "outdated"},
    "replacement": {"replacement", "modernization", "upgrade", "replacing"},
    "international": {"international", "foreign", "global", "partner"},
    "partnership": {"partnership", "involvement", "cooperation", "collaboration", "alliance"},
    "competition": {"competition", "competitive", "rivalry", "contest"},
    "corporate": {"corporate", "company", "business", "industry"},
    "risk": {"risk", "danger", "peril", "hazard", "safety"},
    "human": {"human", "personal", "people", "lives"},
    "cost": {"cost", "costs", "spending", "budget", "economic", "financial"},
    "innovation": {"innovation", "innovative", "technology", "technological"},
    "engineering": {"engineering", "design", "technical", "development"},
    "pressure": {"pressure", "challenge", "stress", "constraint"},
}


def fuzzy_match(gold: str, candidate: str, threshold: float = 0.55) -> bool:
    g = gold.lower().strip()
    c = candidate.lower().strip()
    if not g or not c:
        return False
    if g in c or c in g:
        return True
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

    def expand(words):
        expanded = set(words)
        for w in words:
            for cluster in SYNONYMS.values():
                if w in cluster:
                    expanded |= cluster
        return expanded

    if len(expand(g_core) & expand(c_core)) >= max(3, len(g_core)):
        return True
    return False


def load_gold(path: Path) -> dict:
    """Load and normalize a gold file (see eval/README.md for the format)."""
    with open(path) as f:
        data = json.load(f)
    result = {}
    entities = data.get("entities", data)
    for cat in CATEGORIES:
        items = []
        cat_data = entities.get(cat, [])
        if isinstance(cat_data, dict):
            cat_data = cat_data.get("items", [])
        for item in cat_data:
            if isinstance(item, dict):
                name = item.get("name", item.get("theme", item.get("event", "")))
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
        all_aliases = {a.lower() for it in items for a in it.get("alts", [])}
        result[cat] = [it for it in items if it["name"].lower() not in all_aliases]
    return result


def _clean_item(s: str) -> str:
    s = s.strip().lstrip("- ").strip()
    for sep in (" — ", " - "):
        if sep in s:
            return s.split(sep)[0].strip()
    return s


def load_enriched(path: Path) -> dict:
    """Load pipeline output (enriched.json) into {category: [names]}."""
    with open(path) as f:
        data = json.load(f)
    entities = data.get("structured_entities") or {}
    result = {}
    for cat in CATEGORIES:
        val = entities.get(cat, [])
        names = []
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    name = item.get("name", "")
                    if name:
                        names.append(_clean_item(str(name)))
                elif item:
                    names.append(_clean_item(str(item)))
        elif isinstance(val, str):
            names = [_clean_item(line) for line in val.split("\n") if line.strip()]
        result[cat] = [n for n in names if n]
    return result


def match_gold_item(gold_item: dict, candidates: list) -> tuple:
    """Try to match a gold item (with alternate forms) against candidates."""
    for n in [gold_item["name"]] + gold_item.get("alts", []):
        for c in candidates:
            if fuzzy_match(n, c):
                return True, c
    return False, ""


def compare(gold: dict, output: dict, label: str, verbose: bool = False):
    """Score output against gold; returns (overall_recall, per_category dict)."""
    print(f"\n{'=' * 78}")
    print(f"GOLD STANDARD COMPARISON — {label}")
    print(f"{'=' * 78}")

    total_gold = 0
    total_found = 0
    total_out = 0
    total_out_matched = 0
    total_sponsor_skipped = 0
    per_cat = {}

    for cat in CATEGORIES:
        gold_items = gold.get(cat, [])
        out_items = output.get(cat, [])

        found, missed, sponsor_skipped = [], [], []
        for gi in gold_items:
            if gi.get("sponsor", False):
                sponsor_skipped.append(gi["name"])
                continue
            matched, match_text = match_gold_item(gi, out_items)
            (found if matched else missed).append((gi["name"], match_text) if matched else gi["name"])

        # Precision: fraction of output items that correspond to some gold item
        scorable_gold = [gi for gi in gold_items if not gi.get("sponsor", False)]
        out_matched = [
            c
            for c in out_items
            if any(fuzzy_match(n, c) for gi in scorable_gold for n in [gi["name"]] + gi.get("alts", []))
        ]

        scorable = len(scorable_gold)
        recall = len(found) / scorable if scorable else 0.0
        precision = len(out_matched) / len(out_items) if out_items else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        total_gold += scorable
        total_found += len(found)
        total_out += len(out_items)
        total_out_matched += len(out_matched)
        total_sponsor_skipped += len(sponsor_skipped)

        grade = "A" if recall >= 0.85 else "B" if recall >= 0.70 else "C" if recall >= 0.50 else "D"
        per_cat[cat] = {
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "grade": grade,
            "found": len(found),
            "gold": scorable,
            "output": len(out_items),
        }

        if verbose:
            print(f"\n{'─' * 54}")
            print(f"  {cat.upper()}: R {recall:.0%} / P {precision:.0%} / F1 {f1:.2f} [{grade}]")
            if sponsor_skipped:
                print(f"  Sponsor-excluded: {', '.join(sponsor_skipped)}")
            if missed:
                print("  MISSED:")
                for g in missed:
                    print(f"    [-] {g}")

    print(f"\n{'─' * 78}")
    print(f"{'Category':<30} {'Recall':>8} {'Prec':>7} {'F1':>6} {'Grade':>6} {'Found':>6} {'Gold':>5} {'Out':>5}")
    print(f"{'─' * 78}")
    for cat in CATEGORIES:
        s = per_cat[cat]
        print(
            f"{cat:<30} {s['recall']:>7.1%} {s['precision']:>6.1%} {s['f1']:>6.2f}"
            f" {s['grade']:>6} {s['found']:>6} {s['gold']:>5} {s['output']:>5}"
        )
    overall_recall = total_found / total_gold if total_gold else 0.0
    overall_precision = total_out_matched / total_out if total_out else 0.0
    overall_f1 = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if (overall_precision + overall_recall)
        else 0.0
    )
    overall_grade = (
        "A" if overall_recall >= 0.85 else "B" if overall_recall >= 0.70 else "C" if overall_recall >= 0.50 else "D"
    )
    print(f"{'─' * 78}")
    print(
        f"{'OVERALL':<30} {overall_recall:>7.1%} {overall_precision:>6.1%} {overall_f1:>6.2f}"
        f" {overall_grade:>6} {total_found:>6} {total_gold:>5} {total_out:>5}"
    )
    if total_sponsor_skipped:
        print(f"  ({total_sponsor_skipped} sponsor items excluded from scoring)")
    print(f"{'=' * 78}")

    return overall_recall, per_cat


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score pipeline extraction output against a labeled gold file")
    parser.add_argument("--gold", required=True, type=Path, help="Gold JSON (format: eval/README.md)")
    parser.add_argument("--enriched", required=True, type=Path, help="Pipeline enriched.json to score")
    parser.add_argument("-v", "--verbose", action="store_true", help="Per-category misses and details")
    args = parser.parse_args(argv)

    for p in (args.gold, args.enriched):
        if not p.exists():
            print(f"error: {p} not found", file=sys.stderr)
            return 2

    gold = load_gold(args.gold)
    output = load_enriched(args.enriched)
    compare(gold, output, label=f"{args.enriched} vs {args.gold.name}", verbose=args.verbose)
    return 0


if __name__ == "__main__":
    sys.exit(main())
