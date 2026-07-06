#!/usr/bin/env python3
"""
Trending Topic Matcher — Match episode tags/entities to trending topics.

Compares episode-level tags, themes, and entities against a list of trending
topics (from an external feed or manual input) and scores relevance.

Usage:
    python -m pipeline.topic_matcher --enrichment-dir ./enrichment/ --topics "climate change,AI,space"
    python -m pipeline.topic_matcher --enrichment-dir ./enrichment/ --topics-file trending.txt
    python -m pipeline.topic_matcher --enrichment-dir ./enrichment/ --topics-file trending.txt --threshold 0.3

Input:
    - Enrichment JSON files (from transcript_enricher.py)
    - Trending topics: comma-separated string OR newline-delimited file

Output:
    JSON mapping episode slugs to matched topics with relevance scores.
"""

import argparse
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger("topic_matcher")

# Minimum score to include a topic match in results
DEFAULT_THRESHOLD = 0.2


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: str) -> set[str]:
    """Split normalized text into word tokens."""
    return set(_normalize(text).split())


def _extract_episode_terms(enrichment: dict) -> dict[str, set[str]]:
    """Extract all matchable terms from an enrichment JSON.

    Returns dict with keys: themes, tags, entities, descriptions —
    each mapping to a set of normalized word tokens.
    """
    terms = {}

    # Themes from synthesis
    synthesis = enrichment.get("synthesis", {})
    theme_text = " ".join(synthesis.get("themes", []))
    if synthesis.get("headline"):
        theme_text += " " + synthesis["headline"]
    terms["themes"] = _tokenize(theme_text)

    # L7 and fine tags (if present in enrichment — sometimes in profile)
    tag_text = ""
    for tag_key in ("l7_tags", "fine_tags"):
        tags = enrichment.get(tag_key, [])
        if isinstance(tags, list):
            tag_text += " " + " ".join(str(t) for t in tags)
    terms["tags"] = _tokenize(tag_text)

    # Entity names across all categories
    entity_text = ""
    extractions = enrichment.get("extractions", {})
    for category, text in extractions.items():
        if isinstance(text, str):
            # Strip descriptions after dashes, keep just names
            for line in text.split("\n"):
                name = line.split(" — ")[0].split(" – ")[0].split(" - ")[0]
                name = re.sub(r"^[-*•\d.)\s]+", "", name).strip()
                if name:
                    entity_text += " " + name
    terms["entities"] = _tokenize(entity_text)

    # Descriptions
    desc_tiers = enrichment.get("description_tiers", {})
    desc_text = " ".join(desc_tiers.get(k, "") for k in ("educational", "medium", "short", "headline"))
    terms["descriptions"] = _tokenize(desc_text)

    return terms


def score_topic_match(topic: str, episode_terms: dict[str, set[str]]) -> dict:
    """Score how well a trending topic matches an episode's terms.

    Uses weighted token overlap across term categories:
        themes:       0.35 weight (most relevant signal)
        entities:     0.30 weight (named entities are strong matches)
        tags:         0.20 weight (L7/fine tags)
        descriptions: 0.15 weight (broad but noisy)

    Returns dict with overall score and per-category breakdown.
    """
    topic_tokens = _tokenize(topic)
    if not topic_tokens:
        return {"score": 0.0, "matched_in": []}

    weights = {"themes": 0.35, "entities": 0.30, "tags": 0.20, "descriptions": 0.15}
    total_score = 0.0
    matched_in = []

    for category, weight in weights.items():
        cat_tokens = episode_terms.get(category, set())
        if not cat_tokens:
            continue
        # Jaccard-style overlap: fraction of topic words found in category
        overlap = topic_tokens & cat_tokens
        if overlap:
            cat_score = len(overlap) / len(topic_tokens)
            total_score += cat_score * weight
            matched_in.append(category)

    return {
        "score": round(total_score, 4),
        "matched_in": matched_in,
    }


def match_topics_to_episodes(
    enrichment_dir: Path,
    topics: list[str],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Match a list of trending topics against all enriched episodes.

    Returns dict mapping episode slugs to their matched topics:
    {
        "battle-of-the-x-planes": {
            "matches": [
                {"topic": "stealth technology", "score": 0.65, "matched_in": ["themes", "entities"]},
                ...
            ],
            "top_topic": "stealth technology",
            "top_score": 0.65,
        },
        ...
    }
    """
    episode_files = sorted(f for f in enrichment_dir.glob("*.json") if not f.name.startswith("_"))

    results = {}
    for ep_file in episode_files:
        slug = ep_file.stem
        try:
            with open(ep_file) as f:
                enrichment = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Skipping %s: %s", slug, e)
            continue

        episode_terms = _extract_episode_terms(enrichment)
        matches = []
        for topic in topics:
            result = score_topic_match(topic, episode_terms)
            if result["score"] >= threshold:
                matches.append(
                    {
                        "topic": topic,
                        "score": result["score"],
                        "matched_in": result["matched_in"],
                    }
                )

        matches.sort(key=lambda m: m["score"], reverse=True)

        if matches:
            results[slug] = {
                "matches": matches,
                "top_topic": matches[0]["topic"],
                "top_score": matches[0]["score"],
            }

    return results


def main():
    parser = argparse.ArgumentParser(description="Match trending topics to episode enrichments")
    parser.add_argument("--enrichment-dir", required=True, help="Directory containing enrichment JSON files")
    parser.add_argument("--topics", type=str, default=None, help="Comma-separated list of trending topics")
    parser.add_argument("--topics-file", type=str, default=None, help="File with one topic per line")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum score to include a match (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path (default: stdout)")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load topics from either --topics or --topics-file
    topics = []
    if args.topics:
        topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    elif args.topics_file:
        topics_path = Path(args.topics_file)
        if not topics_path.exists():
            logger.error("Topics file not found: %s", topics_path)
            return
        topics = [
            line.strip()
            for line in topics_path.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    if not topics:
        logger.error("No topics provided. Use --topics or --topics-file.")
        return

    logger.info("Matching %d topics against enrichments in %s", len(topics), args.enrichment_dir)
    results = match_topics_to_episodes(
        enrichment_dir=Path(args.enrichment_dir),
        topics=topics,
        threshold=args.threshold,
    )

    output_json = json.dumps(results, indent=2)

    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        logger.info("Wrote results to %s (%d episodes matched)", args.output, len(results))
    else:
        print(output_json)

    logger.info("Done: %d episodes matched at least one topic", len(results))


if __name__ == "__main__":
    main()
