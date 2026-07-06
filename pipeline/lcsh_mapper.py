#!/usr/bin/env python3
"""
LCSH Mapper — map taxonomy clusters to Library of Congress Subject Headings.

Maps L1/L3 cluster names to LCSH terms for cross-catalog interoperability.
Uses a seed mapping file that archivists can extend.

Usage:
    python3 pipeline/lcsh_mapper.py \
        --profile outputs/profiles/episode_profile.json \
        --mappings data/lcsh_mappings.json
"""

import argparse
import json
import logging
import os

logger = logging.getLogger(__name__)


def load_lcsh_mappings(mappings_path: str) -> dict:
    """Load LCSH mapping file."""
    with open(mappings_path) as f:
        return json.load(f)


def _fuzzy_match_key(name: str, mapping_keys: dict) -> list[str]:
    """Fuzzy match a cluster name against mapping keys.

    Tries exact match first, then case-insensitive, then substring.
    """
    if not name:
        return []
    # Exact match
    if name in mapping_keys:
        return mapping_keys[name]
    # Case-insensitive match
    name_lower = name.lower()
    for key, values in mapping_keys.items():
        if key.lower() == name_lower:
            return values
    # Substring match (check if mapping key is contained in name or vice versa)
    for key, values in mapping_keys.items():
        key_lower = key.lower()
        if key_lower in name_lower or name_lower in key_lower:
            return values
    return []


def get_lcsh_for_cluster(cluster_name: str, level: str, mappings: dict) -> list[str]:
    """Get LCSH terms for a cluster name at a given level."""
    level_mappings = mappings.get(f"{level.lower()}_mappings", {})
    return _fuzzy_match_key(cluster_name, level_mappings)


def enrich_profile_with_lcsh(profile: dict, mappings: dict) -> dict:
    """Add 'lcsh_subjects' key to profile based on L1/L3 hierarchy names.

    Reads hierarchy from enrichment match data and maps to LCSH terms.
    """
    lcsh_subjects = []

    # From primary hierarchy
    hierarchy = profile.get("hierarchy", {})
    l1_name = hierarchy.get("L1", {}).get("name", "")
    l3_name = hierarchy.get("L3", {}).get("name", "")

    l1_terms = get_lcsh_for_cluster(l1_name, "l1", mappings)
    l3_terms = get_lcsh_for_cluster(l3_name, "l3", mappings)

    lcsh_subjects.extend(l1_terms)
    lcsh_subjects.extend(l3_terms)

    # From multi-label clusters
    for ml in profile.get("multi_label_clusters", []):
        ml_name = ml.get("name", "")
        ml_terms = get_lcsh_for_cluster(ml_name, "l3", mappings)
        lcsh_subjects.extend(ml_terms)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for term in lcsh_subjects:
        if term not in seen:
            seen.add(term)
            unique.append(term)

    profile["lcsh_subjects"] = unique
    return profile


def main():
    parser = argparse.ArgumentParser(description="LCSH Mapper")
    parser.add_argument("--profile", required=True, help="Path to episode profile JSON (or directory of profiles)")
    parser.add_argument("--mappings", default="data/lcsh_mappings.json", help="Path to LCSH mappings JSON")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    mappings = load_lcsh_mappings(args.mappings)
    logger.info(
        "Loaded LCSH mappings: %d L1, %d L3", len(mappings.get("l1_mappings", {})), len(mappings.get("l3_mappings", {}))
    )

    if os.path.isdir(args.profile):
        for fname in sorted(os.listdir(args.profile)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(args.profile, fname)
            with open(fpath) as f:
                profile = json.load(f)
            profile = enrich_profile_with_lcsh(profile, mappings)
            with open(fpath, "w") as f:
                json.dump(profile, f, indent=2)
            logger.info("%s: %d LCSH subjects", fname, len(profile.get("lcsh_subjects", [])))
    else:
        with open(args.profile) as f:
            profile = json.load(f)
        profile = enrich_profile_with_lcsh(profile, mappings)
        print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
