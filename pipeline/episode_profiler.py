#!/usr/bin/env python3
"""
Episode Profiler — Assemble Final Episode Profiles
===================================================
Combines enrichment, hierarchy assignments, L7 tags, show groupings,
and related episodes into a unified episode profile.

Input:  enrichment dir + entity_matches.json + enhanced_clusters.json
        + L7 payloads (optional) + show_groupings.json (optional)
Output: episode_profiles.json + DB rows (optional)

Usage:
  python3 src/workers/episode_profiler.py \
    --enrichment-dir nova_testing/outputs/run_20260303_1419/enrichment \
    --matches nova_testing/outputs/run_20260303_1419/entity_matching/entity_matches.json \
    --cluster-context data/cluster_context/context_1.json \
    --output-dir nova_testing/outputs/run_20260303_1419/profiles \
    --pipeline-run-id run_20260303_1419
"""

import argparse
import json
import logging
import os
import re
import time

logger = logging.getLogger(__name__)


def load_enrichments(enrichment_dir: str) -> dict[str, dict]:
    """Load all enrichment JSONs keyed by filename stem."""
    enrichments = {}
    for fname in sorted(os.listdir(enrichment_dir)):
        if not fname.endswith(".json") or fname.startswith("_"):
            continue
        fpath = os.path.join(enrichment_dir, fname)
        try:
            with open(fpath) as f:
                data = json.load(f)
            enrichments[fname.replace(".json", "")] = data
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to load {fname}: {e}")
    return enrichments


def slug_to_title(slug: str) -> str:
    """Convert a URL slug to a rough title. e.g. 'battle-of-the-x-planes' -> 'Battle of the X-Planes'."""
    words = slug.replace("-", " ").split()
    small_words = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "but", "or", "nor"}
    result = []
    for i, w in enumerate(words):
        if i == 0 or w.lower() not in small_words:
            result.append(w.capitalize())
        else:
            result.append(w.lower())
    return " ".join(result)


def extract_fine_tags(enrichment: dict) -> list[str]:
    """Extract curated fine tags from enrichment themes, technology, and scientific concepts."""
    tags = set()
    for cat in ["themes", "technology", "scientific_concepts"]:
        raw = enrichment.get("extractions", {}).get(cat, "")
        if raw:
            for line in raw.strip().split("\n"):
                line = line.strip().lstrip("- ")
                name = line.split(" -- ")[0].strip() if " -- " in line else line.strip()
                if 3 <= len(name) <= 60:
                    # Slugify: lowercase, replace spaces with hyphens
                    tag = re.sub(r"[^a-z0-9\s-]", "", name.lower())
                    tag = re.sub(r"\s+", "-", tag.strip())
                    if tag:
                        tags.add(tag)
    return sorted(tags)[:30]  # Cap at 30


def load_l7_tag_names(l7_payloads_path: str | None) -> list[str]:
    """Load all L7 tag names from payloads file."""
    if not l7_payloads_path or not os.path.exists(l7_payloads_path):
        return []
    try:
        with open(l7_payloads_path) as f:
            payloads = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []

    tags = []
    for p in payloads:
        if p.get("metadata", {}).get("level") != "L7":
            continue
        name = p.get("name", "")
        if name:
            tags.append(name)
    return sorted(set(tags))


def filter_l7_tags_for_episode(
    all_l7_tags: list[str],
    episode_text: str,
) -> list[str]:
    """Filter L7 tags to only those whose n-gram appears in the episode text.

    L7 tags are dataset-level n-grams. We filter to per-episode relevance
    by checking if the tag words appear as whole words (word-boundary match)
    in the episode's combined text. This prevents false positives like
    "ring" matching "engineering" or "ill" matching "will".
    """
    if not all_l7_tags or not episode_text:
        return []

    text_lower = episode_text.lower()
    results = []
    for tag in all_l7_tags:
        tag_lower = tag.lower()
        # Extract base name (strip cluster scope suffix like " (ClusterName)")
        base = tag_lower.rsplit(" (", 1)[0] if " (" in tag_lower else tag_lower
        # Each word in the tag must appear as a whole word in the text
        words = base.split()
        if words and all(re.search(r"\b" + re.escape(w) + r"\b", text_lower) for w in words):
            results.append(tag)
    return results


def get_episode_text(enrichment: dict) -> str:
    """Build combined text from an enrichment for tag matching."""
    parts = []
    desc = enrichment.get("description", "")
    if desc:
        parts.append(desc)
    for cat in ["themes", "technology", "people", "organizations", "scientific_concepts", "locations"]:
        raw = enrichment.get("extractions", {}).get(cat, "")
        if raw:
            parts.append(raw)
    return " ".join(parts)


def build_episode_profile(
    episode_name: str,
    enrichment: dict,
    match_data: dict | None,
    show_grouping: dict | None,
    l7_tags: list[str],
    pipeline_run_id: str,
) -> dict:
    """Assemble a single episode profile."""
    title = enrichment.get("_title") or slug_to_title(episode_name)
    description = enrichment.get("description", "")

    # Parse season/episode from slug if possible
    season = enrichment.get("_season")
    episode_number = enrichment.get("_episode_number")

    # Hierarchy
    hierarchy = {}
    low_confidence = False
    if match_data:
        hierarchy = match_data.get("hierarchy", {})
        low_confidence = match_data.get("low_confidence", False)

    # Related episodes
    related_episodes = []
    if match_data:
        for rel in match_data.get("related_episodes", []):
            related_episodes.append(
                {
                    "episode": rel["episode"],
                    "title": slug_to_title(rel["episode"]),
                    "score": rel["score"],
                    "method": rel["method"],
                }
            )

    # Fine tags from enrichment
    fine_tags = extract_fine_tags(enrichment)

    # Enrichment data (store full extractions as JSONB)
    enrichment_data = {
        "extractions": enrichment.get("extractions", {}),
        "structured_entities": enrichment.get("structured_entities", {}),
        "chunk_summaries": enrichment.get("chunk_summaries", []),
        "description_tiers": enrichment.get("description_tiers", {}),
        "synthesis": enrichment.get("synthesis", {}),
        "segment_provenance": enrichment.get("segment_provenance", []),
        "summary": enrichment.get("summary", ""),
        "quality": enrichment.get("quality", {}),
        "stats": enrichment.get("stats", {}),
    }

    # Multi-label clusters from entity matching
    multi_label_clusters = []
    if match_data:
        multi_label_clusters = match_data.get("multi_label_clusters", [])

    # Compute entity count from structured entities
    entity_count = 0
    for cat_entities in enrichment.get("structured_entities", {}).values():
        if isinstance(cat_entities, list):
            entity_count += len(cat_entities)
        elif isinstance(cat_entities, str):
            entity_count += len([l for l in cat_entities.split("\n") if l.strip()])

    quality = enrichment.get("quality", {})
    quality_grade = quality.get("grade") if isinstance(quality, dict) else None

    # Match data — pass through insight matches for export pipelines
    profile_match_data = {}
    if match_data:
        if "best_score" in match_data:
            profile_match_data["best_score"] = match_data["best_score"]
        if "matched_insights" in match_data:
            profile_match_data["matched_insights"] = match_data["matched_insights"]

    # Insight library matches from enrichment augmentation (InsightFeedback node)
    insight_matches = enrichment.get("insight_library_matches", [])
    if insight_matches and "matched_insights" not in profile_match_data:
        profile_match_data["matched_insights"] = [
            {"name": m.get("name", ""), "score": m.get("score", 0)}
            for m in insight_matches
            if isinstance(m, dict) and m.get("name")
        ]

    profile = {
        "episode_name": episode_name,
        "title": title,
        "series": enrichment.get("_series") or "Unknown",
        "season": season,
        "episode_number": episode_number,
        "ai_description": description,
        "enrichment": enrichment_data,
        "enrichment_model": enrichment.get("_model", "qwen2.5:7b"),
        "hierarchy": hierarchy,
        "low_confidence": low_confidence,
        "l7_tags": l7_tags,
        "fine_tags": fine_tags,
        "multi_label_clusters": multi_label_clusters,
        "related_episodes": related_episodes,
        "show_grouping": show_grouping,
        "pipeline_run_id": pipeline_run_id,
        "entity_count": entity_count,
        "quality_grade": quality_grade,
        "duration_secs": enrichment.get("_duration_seconds"),
        "match_data": profile_match_data if profile_match_data else None,
    }

    return profile



def _load_pipeline_state(output_dir: str) -> dict:
    """Load pipeline state tracking file if it exists."""
    state_path = os.path.join(output_dir, "pipeline_state.json")
    if os.path.exists(state_path):
        with open(state_path) as f:
            return json.load(f)
    return {}


def _save_pipeline_state(state: dict, output_dir: str):
    """Save pipeline state tracking file."""
    state_path = os.path.join(output_dir, "pipeline_state.json")
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)


def run_episode_profiler(
    enrichment_dir: str,
    matches_path: str,
    cluster_context_path: str,
    output_dir: str,
    pipeline_run_id: str,
    l7_payloads_path: str | None = None,
    show_groupings_path: str | None = None,
    incremental: bool = False,
) -> dict:
    """Main entry point: assemble all episode profiles.

    Args:
        enrichment_dir: Directory with per-episode enrichment JSONs
        matches_path: Path to entity_matches.json
        cluster_context_path: Path to cluster_context.json
        output_dir: Where to save episode_profiles.json
        pipeline_run_id: ID for this pipeline run
        l7_payloads_path: Optional path to L7 payloads.json
        show_groupings_path: Optional path to show_groupings.json

    Returns:
        Summary dict
    """
    logger.info("=== Episode Profiler ===")
    t_start = time.time()

    # Load all data
    enrichments = load_enrichments(enrichment_dir)
    logger.info(f"Loaded {len(enrichments)} enrichment files")

    with open(matches_path) as f:
        matches = json.load(f)

    show_groupings = {}
    if show_groupings_path and os.path.exists(show_groupings_path):
        with open(show_groupings_path) as f:
            show_groupings = json.load(f)

    # Load L7 tag names once
    all_l7_tags = load_l7_tag_names(l7_payloads_path)
    logger.info(f"Loaded {len(all_l7_tags)} L7 tags for per-episode filtering")

    # Incremental: skip already-processed episodes
    pipeline_state = _load_pipeline_state(output_dir) if incremental else {}
    skipped = 0

    # Build profiles
    profiles = []
    for ep_name, ep_data in sorted(enrichments.items()):
        if incremental and ep_name in pipeline_state:
            skipped += 1
            continue
        match_data = matches.get(ep_name)

        show_grouping = show_groupings.get(ep_name)

        # Filter L7 tags to those relevant to this episode
        ep_text = get_episode_text(ep_data)
        ep_l7_tags = filter_l7_tags_for_episode(all_l7_tags, ep_text)

        profile = build_episode_profile(
            episode_name=ep_name,
            enrichment=ep_data,
            match_data=match_data,
            show_grouping=show_grouping,
            l7_tags=ep_l7_tags,
            pipeline_run_id=pipeline_run_id,
        )
        profiles.append(profile)

    if skipped:
        logger.info("Incremental: skipped %d already-processed episodes", skipped)

    # Save to JSON
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "episode_profiles.json")
    with open(output_path, "w") as f:
        json.dump(profiles, f, indent=2)

    # Update pipeline state
    from datetime import datetime

    for profile in profiles:
        pipeline_state[profile["episode_name"]] = {
            "profiled_at": datetime.now().isoformat(),
            "run_id": pipeline_run_id,
        }
    _save_pipeline_state(pipeline_state, output_dir)

    elapsed = round(time.time() - t_start, 1)

    summary = {
        "total_profiles": len(profiles),
        "with_hierarchy": sum(1 for p in profiles if p.get("hierarchy")),
        "low_confidence": sum(1 for p in profiles if p.get("low_confidence")),
        "with_related": sum(1 for p in profiles if p.get("related_episodes")),
        "with_show_grouping": sum(1 for p in profiles if p.get("show_grouping")),
        "l7_tag_count": len(all_l7_tags),
        "avg_fine_tags": round(sum(len(p.get("fine_tags", [])) for p in profiles) / max(len(profiles), 1), 1),
        "output_path": output_path,
        "elapsed_seconds": elapsed,
    }

    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"=== Profiler complete: {len(profiles)} profiles in {elapsed}s ===")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Episode Profiler — Assemble Final Profiles")
    parser.add_argument("--enrichment-dir", required=True, help="Directory with per-episode enrichment JSONs")
    parser.add_argument("--matches", required=True, help="Path to entity_matches.json")
    parser.add_argument("--cluster-context", required=True, help="Path to cluster_context.json")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--pipeline-run-id", default="unknown", help="Pipeline run identifier")
    parser.add_argument("--l7-payloads", default=None, help="Optional: path to L7 payloads.json")
    parser.add_argument("--show-groupings", default=None, help="Optional: path to show_groupings.json")
    parser.add_argument("--incremental", action="store_true", help="Skip episodes already in pipeline_state.json")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--output-json", default=None, help="Write result dict to this JSON file path")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    result = run_episode_profiler(
        enrichment_dir=args.enrichment_dir,
        matches_path=args.matches,
        cluster_context_path=args.cluster_context,
        output_dir=args.output_dir,
        pipeline_run_id=args.pipeline_run_id,
        l7_payloads_path=args.l7_payloads,
        show_groupings_path=args.show_groupings,
        incremental=args.incremental,
    )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Result written to {args.output_json}")
    else:
        print("\nEpisode profiler summary:")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
