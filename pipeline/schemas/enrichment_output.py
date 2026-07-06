"""Canonical contract between Phase 1 (transcript_enricher) and all downstream phases.

Any new key added to EnrichmentOutput must be Optional to preserve backward
compatibility with existing JSON files on disk.
"""

from typing import TypedDict


class EnrichmentStats(TypedDict):
    input_chars: int
    output_chars: int
    description_chars: int
    model: str
    gapfill_model: str | None
    duration_seconds: float


class EnrichmentQuality(TypedDict):
    grade: str
    entity_count: int
    hallucination_rate: float


class InsightFeedbackStats(TypedDict):
    promoted_count: int
    skipped_count: int
    episode_slug: str | None
    categories_promoted: list[str]


class EnrichmentOutput(TypedDict):
    episode_slug: str | None
    description: str
    description_tiers: dict
    chunk_count: int
    chunk_summaries: list
    segment_titles: list
    chunk_offsets: list
    extractions: dict  # {category: str of deduped entities}
    structured_entities: dict  # {category: list of entity objects}
    entity_chunk_map: dict
    quotes: dict | None
    segment_provenance: dict
    synthesis: str
    summary: str
    stats: EnrichmentStats
    quality: EnrichmentQuality
    insight_feedback: "InsightFeedbackStats | None"  # None when feedback disabled or failed


# Which downstream phases read which keys from EnrichmentOutput.
# Used by tests and documentation to enforce contract stability.
DOWNSTREAM_READERS: dict[str, list[str]] = {
    "extractions": ["cluster_enhancer", "entity_matcher", "l7_tag_generator"],
    "structured_entities": ["episode_profiler"],
    "entity_chunk_map": ["episode_profiler"],
    "chunk_summaries": ["cluster_enhancer", "episode_profiler"],
    "description": ["episode_profiler", "pbcore_exporter"],
    "quality": ["episode_profiler"],
    "stats": ["episode_profiler"],
    "insight_feedback": ["episode_profiler", "db_persistence"],
}
