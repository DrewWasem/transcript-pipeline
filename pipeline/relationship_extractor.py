#!/usr/bin/env python3
"""
Relationship Extractor — extract entity relationships from enrichment data.

Uses spaCy dependency parsing on segment summaries to extract
subject-verb-object triples, plus an optional LLM pass for
relationship extraction from the synthesis summary.

Usage:
    python3 src/workers/relationship_extractor.py \
        --enrichment-dir outputs/enrichment \
        --output-dir outputs/relationships
"""

import argparse
import json
import logging
import os
import sys
import time

logger = logging.getLogger(__name__)


def extract_spacy_triples(summaries: list[str], nlp) -> list[dict]:
    """Extract subject-verb-object triples via spaCy dependency parsing."""
    triples = []
    for seg_idx, summary in enumerate(summaries):
        if not summary:
            continue
        doc = nlp(summary[:50000])
        for token in doc:
            if token.pos_ != "VERB":
                continue
            # Find subject
            subjects = [child for child in token.children if child.dep_ in ("nsubj", "nsubjpass")]
            # Find object
            objects = [child for child in token.children if child.dep_ in ("dobj", "pobj", "attr")]

            for subj in subjects:
                subj_span = " ".join(t.text for t in subj.subtree)
                for obj in objects:
                    obj_span = " ".join(t.text for t in obj.subtree)
                    if len(subj_span) > 2 and len(obj_span) > 2:
                        triples.append(
                            {
                                "subject": subj_span.strip(),
                                "predicate": token.lemma_,
                                "object": obj_span.strip(),
                                "segment": seg_idx,
                                "source": "spacy_dep",
                            }
                        )
    return triples


def extract_llm_triples(synthesis_text: str, model: str = "qwen2.5:7b") -> list[dict]:
    """Extract relationship triples from synthesis summary via LLM.

    Uses pipe-delimited format (not JSON) for reliable parsing.
    """
    if not synthesis_text:
        return []

    prompt = (
        "From this episode summary, extract entity relationships. "
        "List one per line in this format:\n"
        "subject | predicate | object\n\n"
        "Example:\n"
        "Lockheed Martin | developed | X-35\n"
        "Tom Morgenfeld | piloted | X-35\n\n"
        "Only include relationships explicitly stated in the summary.\n\n"
        f"Summary: {synthesis_text}"
    )

    try:
        # Import run_ollama from transcript_enricher
        sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
        from pipeline.transcript_enricher import run_ollama

        response = run_ollama(model, prompt, timeout=120)
    except Exception as e:
        logger.warning("LLM relationship extraction failed: %s", e)
        return []

    triples = []
    for line in response.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("Example") or line.startswith("subject"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and all(len(p) > 1 for p in parts):
            triples.append(
                {
                    "subject": parts[0],
                    "predicate": parts[1],
                    "object": parts[2],
                    "source": "llm",
                }
            )
    return triples


def deduplicate_triples(triples: list[dict]) -> list[dict]:
    """Remove duplicate triples by (subject, predicate, object) tuple."""
    seen = set()
    deduped = []
    for t in triples:
        key = (t["subject"].lower(), t["predicate"].lower(), t["object"].lower())
        if key not in seen:
            seen.add(key)
            deduped.append(t)
    return deduped


def main():
    parser = argparse.ArgumentParser(description="Entity Relationship Extractor")
    parser.add_argument("--enrichment-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama model for LLM extraction")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM extraction, use only spaCy")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    os.makedirs(args.output_dir, exist_ok=True)

    # Load spaCy
    import spacy

    nlp = spacy.load("en_core_web_md")

    # Load enrichments
    enrichments = {}
    for fname in sorted(os.listdir(args.enrichment_dir)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(args.enrichment_dir, fname)) as f:
            enrichments[fname.replace(".json", "")] = json.load(f)

    logger.info("Loaded %d enrichments", len(enrichments))
    t_start = time.time()
    all_relationships = {}
    total_triples = 0

    for ep_name, enrichment in sorted(enrichments.items()):
        summaries = enrichment.get("chunk_summaries", [])
        synthesis = enrichment.get("synthesis", {})

        # spaCy dependency parsing
        spacy_triples = extract_spacy_triples(summaries, nlp)

        # LLM extraction from synthesis
        llm_triples = []
        if not args.no_llm:
            synthesis_text = synthesis.get("description", "")
            if synthesis_text:
                llm_triples = extract_llm_triples(synthesis_text, args.model)

        # Merge and dedup
        all_triples = deduplicate_triples(spacy_triples + llm_triples)
        total_triples += len(all_triples)
        all_relationships[ep_name] = all_triples

        # Save per-episode
        out_path = os.path.join(args.output_dir, f"{ep_name}_relationships.json")
        with open(out_path, "w") as f:
            json.dump(all_triples, f, indent=2)

        logger.info(
            "%s: %d spaCy + %d LLM = %d unique triples", ep_name, len(spacy_triples), len(llm_triples), len(all_triples)
        )

    # Save combined
    combined_path = os.path.join(args.output_dir, "all_relationships.json")
    with open(combined_path, "w") as f:
        json.dump(all_relationships, f, indent=2)

    elapsed = round(time.time() - t_start, 1)
    logger.info("Done: %d total triples across %d episodes in %.1fs", total_triples, len(enrichments), elapsed)


if __name__ == "__main__":
    main()
