#!/usr/bin/env python3
"""
Wikidata Authority Linker — Resolve entities to Wikidata QIDs.

Queries the Wikidata search API to find matching entities and returns
QIDs (e.g., Q937 for "Albert Einstein") for authority linking.

Usage:
    from pipeline.wikidata_linker import link_entities
    results = link_entities(["Albert Einstein", "NASA", "Edwards AFB"])

Design:
    - Uses wbsearchentities API (no auth required, rate-limited)
    - Caches results in-memory per session
    - Batch-friendly: processes lists of names
    - Graceful degradation: returns None for unresolved entities
"""

import logging
import time
from urllib.parse import quote

logger = logging.getLogger(__name__)

# Wikidata search endpoint (no auth needed)
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# Rate limit: max 1 request per 100ms to be respectful
_MIN_REQUEST_INTERVAL = 0.1
_last_request_time = 0.0

# In-memory cache (session-scoped)
_cache: dict[str, dict | None] = {}


def _rate_limit():
    """Enforce rate limiting between requests."""
    global _last_request_time
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < _MIN_REQUEST_INTERVAL:
        time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
    _last_request_time = time.time()


def search_wikidata(
    name: str,
    language: str = "en",
    entity_type: str = "item",
    limit: int = 3,
) -> list[dict]:
    """Search Wikidata for an entity by name.

    Returns list of candidate matches, each with:
    - qid: Wikidata QID (e.g., "Q937")
    - label: Matched label
    - description: Short description from Wikidata
    - url: Wikidata URL

    Returns empty list on error or no results.
    """
    try:
        import json
        import urllib.request

        _rate_limit()

        params = (
            f"?action=wbsearchentities"
            f"&search={quote(name)}"
            f"&language={language}"
            f"&type={entity_type}"
            f"&limit={limit}"
            f"&format=json"
        )
        url = WIKIDATA_API + params

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "transcript-pipeline/1.0 (research)"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())

        results = []
        for item in data.get("search", []):
            results.append(
                {
                    "qid": item.get("id"),
                    "label": item.get("label"),
                    "description": item.get("description", ""),
                    "url": f"https://www.wikidata.org/wiki/{item.get('id')}",
                }
            )

        return results

    except Exception as e:
        logger.debug("Wikidata search failed for %r: %s", name, e)
        return []


def link_entity(
    name: str,
    category: str = "item",
    min_confidence: float = 0.5,
) -> dict | None:
    """Resolve a single entity name to its best Wikidata match.

    Returns dict with qid, label, description, url, confidence.
    Returns None if no confident match found.
    """
    cache_key = f"{name}:{category}"
    if cache_key in _cache:
        return _cache[cache_key]

    candidates = search_wikidata(name)
    if not candidates:
        _cache[cache_key] = None
        return None

    # Score candidates by name similarity
    best = candidates[0]
    name_lower = name.lower().strip()
    label_lower = best["label"].lower().strip()

    # Exact match = high confidence
    if name_lower == label_lower:
        confidence = 0.95
    # Substring match
    elif name_lower in label_lower or label_lower in name_lower:
        confidence = 0.75
    # First word match (for "John Smith" matching "John Smith (physicist)")
    elif name_lower.split()[0] == label_lower.split()[0]:
        confidence = 0.6
    else:
        confidence = 0.4

    if confidence < min_confidence:
        _cache[cache_key] = None
        return None

    result = {
        **best,
        "confidence": round(confidence, 2),
        "matched_name": name,
    }
    _cache[cache_key] = result
    return result


# spaCy type -> description keywords for disambiguation
_TYPE_KEYWORDS = {
    "PERSON": {
        "engineer",
        "scientist",
        "physicist",
        "politician",
        "author",
        "pilot",
        "astronaut",
        "professor",
        "director",
        "general",
        "researcher",
        "inventor",
        "explorer",
        "admiral",
        "biologist",
    },
    "ORG": {
        "company",
        "organization",
        "agency",
        "corporation",
        "university",
        "institute",
        "foundation",
        "department",
        "laboratory",
        "firm",
    },
    "GPE": {
        "city",
        "country",
        "state",
        "province",
        "capital",
        "nation",
        "county",
        "district",
        "territory",
        "municipality",
    },
    "FAC": {
        "facility",
        "base",
        "center",
        "building",
        "airport",
        "station",
        "plant",
        "complex",
        "headquarters",
        "laboratory",
    },
    "LOC": {
        "location",
        "region",
        "area",
        "ocean",
        "mountain",
        "desert",
        "river",
        "lake",
        "island",
        "peninsula",
        "continent",
    },
}


def link_entity_with_type(
    name: str,
    spacy_type: str,
    min_confidence: float = 0.5,
) -> dict | None:
    """Resolve entity with spaCy type disambiguation.

    Uses description-keyword heuristics to prefer candidates matching
    the expected entity type (e.g., PERSON -> descriptions containing
    "engineer", "scientist", etc.).
    """
    cache_key = f"{name}:{spacy_type}"
    if cache_key in _cache:
        return _cache[cache_key]

    candidates = search_wikidata(name, limit=5)
    if not candidates:
        _cache[cache_key] = None
        return None

    type_keywords = _TYPE_KEYWORDS.get(spacy_type, set())
    name_lower = name.lower().strip()

    best = None
    best_score = 0

    for cand in candidates:
        label_lower = cand["label"].lower().strip()
        desc_lower = cand.get("description", "").lower()

        # Base name similarity
        if name_lower == label_lower:
            score = 0.95
        elif name_lower in label_lower or label_lower in name_lower:
            score = 0.75
        elif name_lower.split()[0] == label_lower.split()[0]:
            score = 0.6
        else:
            score = 0.4

        # Type bonus: boost if description matches expected type
        if type_keywords and any(kw in desc_lower for kw in type_keywords):
            score = min(score + 0.1, 1.0)

        if score > best_score:
            best_score = score
            best = cand

    if best_score < min_confidence:
        _cache[cache_key] = None
        return None

    result = {
        **best,
        "confidence": round(best_score, 2),
        "matched_name": name,
        "spacy_type": spacy_type,
    }
    _cache[cache_key] = result
    return result


def link_entities(
    names: list[str],
    category: str = "item",
    min_confidence: float = 0.5,
    max_entities: int = 50,
) -> dict[str, dict | None]:
    """Batch-resolve entity names to Wikidata QIDs.

    Args:
        names: List of entity names to resolve
        category: Wikidata entity type
        min_confidence: Minimum confidence threshold
        max_entities: Maximum entities to process (rate limiting)

    Returns dict mapping name -> Wikidata result (or None).
    """
    results = {}
    processed = 0

    for name in names[:max_entities]:
        name = name.strip()
        if not name or len(name) < 2:
            continue

        result = link_entity(name, category, min_confidence)
        results[name] = result
        processed += 1

        if result:
            logger.debug("Linked %r -> %s (%s)", name, result["qid"], result["label"])

    linked = sum(1 for v in results.values() if v is not None)
    logger.info("Wikidata linking: %d/%d entities resolved", linked, processed)

    return results


def link_structured_entities(
    structured_entities: dict[str, list[dict]],
    categories: tuple[str, ...] = ("people", "organizations", "locations"),
    min_confidence: float = 0.5,
) -> dict[str, list[dict]]:
    """Add Wikidata QIDs to structured entity objects in-place.

    Only processes specified categories. Adds 'wikidata' key to each entity
    that has a confident match.

    Returns the modified structured_entities dict.
    """
    for category in categories:
        entities = structured_entities.get(category, [])
        names = [e["name"] for e in entities if e.get("name")]

        if not names:
            continue

        links = link_entities(names, min_confidence=min_confidence)

        for entity in entities:
            name = entity.get("name", "")
            link = links.get(name)
            if link:
                entity["wikidata"] = {
                    "qid": link["qid"],
                    "label": link["label"],
                    "description": link["description"],
                    "url": link["url"],
                    "confidence": link["confidence"],
                }

    return structured_entities


def clear_cache():
    """Clear the in-memory cache."""
    _cache.clear()


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.DEBUG)

    names = sys.argv[1:] or ["Albert Einstein", "NASA", "Edwards Air Force Base"]
    results = link_entities(names)
    print(json.dumps(results, indent=2, default=str))
