#!/usr/bin/env python3
"""
Entity deduplication utility — multi-strategy dedup for extracted entity names.

Strategies (applied in order):
1. Exact match after normalization (lowercase, strip articles)
2. Lemmatization match via spaCy
3. Word vector similarity (requires en_core_web_md)

Keeps the longest (most complete) form as canonical.
"""

import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


def normalize_entity(name: str) -> str:
    """Lowercase, strip articles, normalize unicode, strip extra whitespace."""
    # NFKD normalization + strip accents
    nfkd = unicodedata.normalize("NFKD", name.lower())
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    # Strip leading articles
    ascii_name = re.sub(r"^(the|a|an)\s+", "", ascii_name.strip())
    # Collapse whitespace
    return " ".join(ascii_name.split())


def lemmatize_entity(name: str, nlp) -> str:
    """Run spaCy lemmatizer on entity name tokens, rejoin."""
    doc = nlp(name)
    return " ".join(t.lemma_.lower() for t in doc if not t.is_space)


def deduplicate_entities(
    names: list[str],
    nlp=None,
    vector_threshold: float = 0.85,
) -> list[str]:
    """Multi-strategy dedup returning canonical (most complete) form per cluster.

    Steps:
    1. Exact match after normalize_entity()
    2. spaCy lemmatization match
    3. Word vector similarity >= vector_threshold (if vectors available)
    4. Merge duplicates: keep the longest form as canonical

    Returns deduplicated list of canonical names.
    """
    if not names:
        return []

    # Build clusters: list of lists, each inner list is a group of duplicates
    clusters = []  # [(canonical_name, [all_names])]
    assigned = set()

    # Index by normalized form
    norm_groups = {}
    for name in names:
        norm = normalize_entity(name)
        if norm not in norm_groups:
            norm_groups[norm] = []
        norm_groups[norm].append(name)

    # Step 1: Exact normalized match
    for norm, group in norm_groups.items():
        canonical = max(group, key=len)  # longest form
        clusters.append((canonical, set(normalize_entity(n) for n in group)))
        for n in group:
            assigned.add(normalize_entity(n))

    # Step 2: Lemmatization merge
    if nlp is not None:
        lemma_map = {}
        for i, (canonical, norms) in enumerate(clusters):
            lemma = lemmatize_entity(canonical, nlp)
            if lemma in lemma_map:
                # Merge into existing cluster
                target_idx = lemma_map[lemma]
                target_canonical, target_norms = clusters[target_idx]
                target_norms.update(norms)
                # Pick longest as new canonical
                if len(canonical) > len(target_canonical):
                    clusters[target_idx] = (canonical, target_norms)
                else:
                    clusters[target_idx] = (target_canonical, target_norms)
                clusters[i] = None  # mark for removal
            else:
                lemma_map[lemma] = i

        clusters = [c for c in clusters if c is not None]

    # Step 3: Vector similarity merge
    has_vectors = nlp is not None and hasattr(nlp.vocab, "vectors") and nlp.vocab.vectors.shape[0] > 0
    if has_vectors and len(clusters) > 1:
        # Compare all pairs (O(n^2) but n is typically < 100)
        merged = set()
        for i in range(len(clusters)):
            if i in merged:
                continue
            for j in range(i + 1, len(clusters)):
                if j in merged:
                    continue
                doc_i = nlp(clusters[i][0])
                doc_j = nlp(clusters[j][0])
                if doc_i.has_vector and doc_j.has_vector:
                    sim = doc_i.similarity(doc_j)
                    if sim >= vector_threshold:
                        # Merge j into i
                        can_i, norms_i = clusters[i]
                        can_j, norms_j = clusters[j]
                        norms_i.update(norms_j)
                        canonical = can_i if len(can_i) >= len(can_j) else can_j
                        clusters[i] = (canonical, norms_i)
                        merged.add(j)

        clusters = [c for i, c in enumerate(clusters) if i not in merged]

    result = [canonical for canonical, _ in clusters]
    if len(result) < len(names):
        logger.info("Entity dedup: %d -> %d (removed %d duplicates)", len(names), len(result), len(names) - len(result))
    return result


if __name__ == "__main__":
    import sys

    import spacy

    logging.basicConfig(level=logging.INFO)
    nlp = spacy.load("en_core_web_md")
    names = sys.argv[1:] or ["Lockheed Martin", "Lockheed", "LOCKHEED MARTIN", "the Lockheed team"]
    print(f"Input:  {names}")
    print(f"Output: {deduplicate_entities(names, nlp)}")
