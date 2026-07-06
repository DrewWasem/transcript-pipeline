#!/usr/bin/env python3
"""
Authority Vocabulary Mapper — Map entities and tags to LOC Subject Headings and Wikidata QIDs.

Post-processing layer that enriches structured entities with authority identifiers
from external controlled vocabularies:
    - Library of Congress Subject Headings (LCSH) via id.loc.gov
    - Wikidata QIDs via wikidata.org API

Usage:
    python -m pipeline.authority_mapper --enrichment-dir ./enrichment/ --output-dir ./enrichment/
    python -m pipeline.authority_mapper --enrichment episode.json --output episode.json
    python -m pipeline.authority_mapper --enrichment-dir ./enrichment/ --skip-wikidata

The mapper reads enrichment JSON, queries external APIs for entity matches,
and writes back the enriched JSON with authority_id fields added.
It uses a local cache to avoid redundant API calls across episodes.
"""

import argparse
import json
import logging
import time
from pathlib import Path

logger = logging.getLogger("authority_mapper")

# Rate limiting: max requests per second to external APIs
_LOC_RATE_LIMIT = 2.0  # id.loc.gov is generous but be polite
_WIKIDATA_RATE_LIMIT = 5.0  # wikidata allows ~5 req/s for bots

# Cache file for API results (avoids re-querying across episodes)
_CACHE_FILENAME = "_authority_cache.json"

# Categories worth querying against external authorities
_MAPPABLE_CATEGORIES = {"people", "organizations", "locations", "technology", "scientific_concepts"}


def _load_cache(cache_path: Path) -> dict:
    """Load authority mapping cache from disk."""
    if cache_path.exists():
        try:
            with open(cache_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {"lcsh": {}, "wikidata": {}}


def _save_cache(cache: dict, cache_path: Path) -> None:
    """Persist authority mapping cache to disk."""
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def _query_loc_subjects(term: str) -> dict | None:
    """Query id.loc.gov for LCSH matches.

    Returns {"uri": "http://id.loc.gov/...", "label": "...", "source": "lcsh"}
    or None if no match found.
    """
    try:
        import requests
    except ImportError:
        logger.warning("requests not installed — skipping LOC queries")
        return None

    url = "https://id.loc.gov/authorities/subjects/suggest2"
    params = {"q": term, "count": 3}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # suggest2 returns {"hits": [{"uri": "...", "aLabel": "...", ...}]}
        hits = data.get("hits", [])
        if hits:
            best = hits[0]
            return {
                "uri": best.get("uri", ""),
                "label": best.get("aLabel", term),
                "source": "lcsh",
            }
    except Exception as e:
        logger.debug("LOC query failed for '%s': %s", term, e)
    return None


def _query_wikidata(term: str, entity_type: str = "item") -> dict | None:
    """Resolve a term to a Wikidata QID via the confidence-scored wikidata_linker.

    Delegates to pipeline.wikidata_linker.link_entity(), which disambiguates
    candidates by name-similarity confidence and rejects low-confidence
    matches (min_confidence=0.5) instead of blindly taking the first search hit.

    Returns {"qid": "Q12345", "label": "...", "description": "...", "source": "wikidata"}
    or None if no confident match found.
    """
    try:
        from pipeline.wikidata_linker import link_entity

        linked = link_entity(term, category=entity_type, min_confidence=0.5)
    except Exception as e:
        logger.debug("Wikidata query failed for '%s': %s", term, e)
        return None

    if not linked:
        return None

    return {
        "qid": linked.get("qid", ""),
        "label": linked.get("label", term),
        "description": linked.get("description", ""),
        "source": "wikidata",
    }


def map_entity_authorities(
    entity_name: str,
    category: str,
    cache: dict,
    skip_wikidata: bool = False,
    skip_lcsh: bool = False,
) -> dict:
    """Map a single entity name to authority IDs.

    Returns dict with optional keys: lcsh_uri, lcsh_label, wikidata_qid, wikidata_label.
    Uses and updates the cache dict in place.
    """
    result = {}
    cache_key = f"{category}:{entity_name.lower().strip()}"

    # LCSH lookup
    if not skip_lcsh:
        if cache_key in cache.get("lcsh", {}):
            lcsh = cache["lcsh"][cache_key]
        else:
            time.sleep(1.0 / _LOC_RATE_LIMIT)
            lcsh = _query_loc_subjects(entity_name)
            cache.setdefault("lcsh", {})[cache_key] = lcsh
        if lcsh:
            result["lcsh_uri"] = lcsh["uri"]
            result["lcsh_label"] = lcsh["label"]

    # Wikidata lookup
    if not skip_wikidata:
        if cache_key in cache.get("wikidata", {}):
            wd = cache["wikidata"][cache_key]
        else:
            time.sleep(1.0 / _WIKIDATA_RATE_LIMIT)
            wd = _query_wikidata(entity_name)
            cache.setdefault("wikidata", {})[cache_key] = wd
        if wd:
            result["wikidata_qid"] = wd["qid"]
            result["wikidata_label"] = wd["label"]

    return result


def enrich_with_authorities(
    enrichment: dict,
    cache: dict,
    skip_wikidata: bool = False,
    skip_lcsh: bool = False,
    max_entities_per_category: int = 20,
) -> tuple[dict, list[str]]:
    """Add authority IDs to structured entities in an enrichment dict.

    Modifies enrichment in place. Returns (enrichment, lcsh_subjects) where
    lcsh_subjects is a list of matched LCSH labels for PBCore export.
    """
    structured = enrichment.get("structured_entities", {})
    lcsh_subjects = []

    for category, entities in structured.items():
        if category not in _MAPPABLE_CATEGORIES:
            continue
        if not isinstance(entities, list):
            continue

        for i, entity in enumerate(entities[:max_entities_per_category]):
            name = entity.get("name", "")
            if not name or len(name) < 3:
                continue

            authority = map_entity_authorities(
                name,
                category,
                cache,
                skip_wikidata=skip_wikidata,
                skip_lcsh=skip_lcsh,
            )

            if authority:
                entity["authority"] = authority
                if "lcsh_label" in authority:
                    lcsh_subjects.append(authority["lcsh_label"])

    # Deduplicate LCSH subjects
    seen = set()
    unique_lcsh = []
    for s in lcsh_subjects:
        key = s.lower()
        if key not in seen:
            seen.add(key)
            unique_lcsh.append(s)

    return enrichment, unique_lcsh


def process_enrichment_file(
    ep_file: Path,
    output_path: Path,
    cache: dict,
    skip_wikidata: bool = False,
    skip_lcsh: bool = False,
) -> dict:
    """Process a single enrichment JSON file and write results."""
    with open(ep_file) as f:
        enrichment = json.load(f)

    enrichment, lcsh_subjects = enrich_with_authorities(
        enrichment,
        cache,
        skip_wikidata=skip_wikidata,
        skip_lcsh=skip_lcsh,
    )

    # Store LCSH subjects at top level for PBCore export
    if lcsh_subjects:
        enrichment["lcsh_subjects"] = lcsh_subjects

    with open(output_path, "w") as f:
        json.dump(enrichment, f, indent=2, ensure_ascii=False)

    return {
        "slug": ep_file.stem,
        "lcsh_count": len(lcsh_subjects),
        "entities_with_authority": sum(
            1
            for cat_entities in enrichment.get("structured_entities", {}).values()
            if isinstance(cat_entities, list)
            for e in cat_entities
            if "authority" in e
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Map extracted entities to LOC Subject Headings and Wikidata QIDs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--enrichment", help="Single enrichment JSON file")
    group.add_argument("--enrichment-dir", help="Directory of enrichment JSON files")
    parser.add_argument("--output-dir", help="Output directory (default: overwrite in place)")
    parser.add_argument("--skip-wikidata", action="store_true", help="Skip Wikidata lookups (LCSH only)")
    parser.add_argument("--skip-lcsh", action="store_true", help="Skip LOC lookups (Wikidata only)")
    parser.add_argument(
        "--max-per-category", type=int, default=20, help="Max entities per category to query (default: 20)"
    )
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.enrichment:
        ep_file = Path(args.enrichment)
        output_path = Path(args.output_dir) / ep_file.name if args.output_dir else ep_file
        cache_dir = ep_file.parent
        cache = _load_cache(cache_dir / _CACHE_FILENAME)

        result = process_enrichment_file(
            ep_file,
            output_path,
            cache,
            skip_wikidata=args.skip_wikidata,
            skip_lcsh=args.skip_lcsh,
        )
        _save_cache(cache, cache_dir / _CACHE_FILENAME)
        print(json.dumps(result, indent=2))

    else:
        enrichment_dir = Path(args.enrichment_dir)
        output_dir = Path(args.output_dir) if args.output_dir else enrichment_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        cache = _load_cache(enrichment_dir / _CACHE_FILENAME)
        episode_files = sorted(f for f in enrichment_dir.glob("*.json") if not f.name.startswith("_"))

        total_lcsh = 0
        total_authority = 0
        for ep_file in episode_files:
            logger.info("Processing %s ...", ep_file.stem)
            result = process_enrichment_file(
                ep_file,
                output_dir / ep_file.name,
                cache,
                skip_wikidata=args.skip_wikidata,
                skip_lcsh=args.skip_lcsh,
            )
            total_lcsh += result["lcsh_count"]
            total_authority += result["entities_with_authority"]
            logger.info(
                "  %s: %d LCSH subjects, %d entities with authority",
                result["slug"],
                result["lcsh_count"],
                result["entities_with_authority"],
            )

        _save_cache(cache, enrichment_dir / _CACHE_FILENAME)
        logger.info(
            "Done: %d episodes, %d total LCSH subjects, %d entities with authority IDs",
            len(episode_files),
            total_lcsh,
            total_authority,
        )


if __name__ == "__main__":
    main()
