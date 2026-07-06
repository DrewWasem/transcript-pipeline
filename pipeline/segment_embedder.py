#!/usr/bin/env python3
"""
Segment Embedder — generate per-segment embeddings for RAG retrieval.

Reads enrichment JSONs and produces 768-dim nomic embeddings for each
segment, enabling segment-level (not just episode-level) semantic search.

Usage:
    python3 src/workers/segment_embedder.py \
        --enrichment-dir outputs/enrichment \
        --output-dir outputs/segment_embeddings
"""

import argparse
import json
import logging
import os
import sys
import time

logger = logging.getLogger(__name__)


def load_enrichments(enrichment_dir: str) -> dict:
    """Load all enrichment JSONs from directory. Returns {episode_name: data}."""
    enrichments = {}
    for fname in sorted(os.listdir(enrichment_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(enrichment_dir, fname)
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Skipping %s: %s", fname, e)
            continue
        episode_name = os.path.splitext(fname)[0]
        enrichments[episode_name] = data
    logger.info("Loaded %d enrichments from %s", len(enrichments), enrichment_dir)
    return enrichments


def build_segment_texts(enrichment: dict) -> list[dict]:
    """Build embeddable text for each segment from enrichment data.

    Combines segment title + summary + key entity names for rich embeddings.
    """
    titles = enrichment.get("segment_titles", [])
    summaries = enrichment.get("chunk_summaries", [])
    offsets = enrichment.get("chunk_offsets", [])
    chunk_map = enrichment.get("entity_chunk_map", {})

    n_segments = max(len(titles), len(summaries))
    segments = []

    for i in range(n_segments):
        title = titles[i] if i < len(titles) else f"Segment {i + 1}"
        summary = summaries[i] if i < len(summaries) else ""

        # Collect entity names attributed to this segment
        seg_entities = []
        for cat, name_map in chunk_map.items():
            for name, chunk_indices in name_map.items():
                if i in chunk_indices:
                    seg_entities.append(name)

        entity_text = ", ".join(seg_entities[:20])  # cap for embedding length
        text = f"{title}. {summary}"
        if entity_text:
            text += f" Entities: {entity_text}"

        segments.append(
            {
                "segment_index": i,
                "title": title,
                "text": text,
                "char_start": offsets[i]["char_start"] if i < len(offsets) else 0,
                "char_end": offsets[i]["char_end"] if i < len(offsets) else 0,
            }
        )

    return segments


def embed_segments(segments: list[dict], embedder) -> list[dict]:
    """Embed segment texts using nomic model. Returns segments with embeddings."""
    texts = [f"search_document: {s['text']}" for s in segments]
    embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True, batch_size=32)

    for i, seg in enumerate(segments):
        seg["embedding"] = embeddings[i].tolist()

    return segments


def main():
    parser = argparse.ArgumentParser(description="Segment Embedder — per-segment embeddings for RAG")
    parser.add_argument("--enrichment-dir", required=True, help="Directory containing enrichment JSONs")
    parser.add_argument("--output-dir", required=True, help="Output directory for segment embeddings")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    os.makedirs(args.output_dir, exist_ok=True)

    # Load enrichments
    enrichments = load_enrichments(args.enrichment_dir)
    if not enrichments:
        logger.error("No enrichment files found in %s", args.enrichment_dir)
        sys.exit(1)

    # Load embedding model
    from sentence_transformers import SentenceTransformer

    logger.info("Loading nomic embedding model...")
    embedder = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

    t_start = time.time()
    all_segments = []
    total_segments = 0
    failed_episodes = []

    for episode_name, enrichment in enrichments.items():
        try:
            segments = build_segment_texts(enrichment)
            if not segments:
                logger.warning("No segments for %s, skipping", episode_name)
                continue

            segments = embed_segments(segments, embedder)
            total_segments += len(segments)

            # Save per-episode
            out_path = os.path.join(args.output_dir, f"{episode_name}_segments.json")
            with open(out_path, "w") as f:
                json.dump(
                    {
                        "episode": episode_name,
                        "segments": segments,
                    },
                    f,
                    indent=2,
                )

            # Collect for combined output
            for seg in segments:
                all_segments.append(
                    {
                        "episode": episode_name,
                        **seg,
                    }
                )

            logger.info("Embedded %s: %d segments", episode_name, len(segments))
        except Exception as e:
            logger.warning("Failed to embed %s: %s", episode_name, e)
            failed_episodes.append(episode_name)
            continue

    # Save combined
    combined_path = os.path.join(args.output_dir, "all_segment_embeddings.json")
    with open(combined_path, "w") as f:
        json.dump(
            {
                "segments": all_segments,
                "failed_episodes": failed_episodes,
            },
            f,
        )

    elapsed = round(time.time() - t_start, 1)
    logger.info("Done: %d segments across %d episodes in %.1fs", total_segments, len(enrichments), elapsed)
    if failed_episodes:
        logger.warning("Failed episodes: %s", failed_episodes)
    logger.info("Output: %s", combined_path)


if __name__ == "__main__":
    main()
