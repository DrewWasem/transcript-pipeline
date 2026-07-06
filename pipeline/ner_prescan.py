#!/usr/bin/env python3
"""NER pre-scan providers for transcript enrichment — spaCy, GLiNER, and regex."""

import logging
import re

logger = logging.getLogger("transcript_enricher.ner_prescan")

# spaCy for NER pre-scan (hint provider only — does not replace LLM extraction)
try:
    import spacy as _spacy

    _SPACY_MODEL = None  # lazy-loaded on first call

    def _get_spacy():
        global _SPACY_MODEL
        if _SPACY_MODEL is None:
            try:
                _SPACY_MODEL = _spacy.load("en_core_web_md")
            except OSError:
                logger.warning(
                    "spaCy model 'en_core_web_md' not found. "
                    "Install with: python -m spacy download en_core_web_md. "
                    "Continuing without NER hints."
                )
        return _SPACY_MODEL

    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False
    _get_spacy = lambda: None
    logger.info("spaCy not installed. Continuing without NER hints.")

# GLiNER for zero-shot custom NER (Tier 2 — domain-specific entities)
# pip install gliner
try:
    from gliner import GLiNER as _GLiNER

    _GLINER_MODEL = None  # lazy-loaded on first call

    _GLINER_LABELS = [
        "person",
        "organization",
        "location",
        "technology",
        "aircraft",
        "weapon system",
        "scientific concept",
        "military event",
        "engineering facility",
        "propulsion system",
    ]

    def _get_gliner():
        global _GLINER_MODEL
        if _GLINER_MODEL is None:
            try:
                _GLINER_MODEL = _GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
                logger.info("Loaded GLiNER medium-v2.1 for domain NER")
            except Exception as e:
                logger.warning("Could not load GLiNER model: %s. Continuing without GLiNER.", e)
        return _GLINER_MODEL

    _GLINER_AVAILABLE = True
except ImportError:
    _GLINER_AVAILABLE = False
    _get_gliner = lambda: None
    _GLINER_LABELS = []
    logger.info("GLiNER not installed. Continuing without domain NER. Install with: pip install gliner")


def spacy_ner_prescan(text: str) -> dict[str, list[str]]:
    """Run spaCy NER on text and return detected entities grouped by type.

    This is a HINT PROVIDER for the LLM — it does not replace LLM extraction.
    Provides entity candidates that the LLM might otherwise omit.

    Returns:
        Dict mapping spaCy entity types to lists of unique entity strings.
        Keys: PERSON, ORG, GPE, DATE, FAC, EVENT, WORK_OF_ART, PRODUCT, NORP, LOC
    """
    nlp = _get_spacy()
    if nlp is None:
        return {}

    # spaCy en_core_web_sm has a 1M char limit; truncate if needed
    if len(text) > 900000:
        text = text[:900000]

    doc = nlp(text)
    entities = {}
    for ent in doc.ents:
        label = ent.label_
        if label not in entities:
            entities[label] = []
        name = ent.text.strip()
        if name and name not in entities[label]:
            entities[label].append(name)

    return entities


def gliner_ner_prescan(text: str) -> dict[str, list[str]]:
    """Run GLiNER zero-shot NER and return entities grouped by spaCy-compatible type.

    Targets domain-specific entities that spaCy misses: aircraft, weapon systems,
    scientific concepts, military events, engineering facilities.

    Returns:
        Dict mapping spaCy-compatible type keys to lists of unique entity strings.
        Returns empty dict if GLiNER is not available.
    """
    model = _get_gliner()
    if model is None:
        return {}

    if len(text) > 900000:
        text = text[:900000]

    _GLINER_TO_SPACY = {
        "person": "PERSON",
        "organization": "ORG",
        "location": "GPE",
        "technology": "PRODUCT",
        "aircraft": "PRODUCT",
        "weapon system": "PRODUCT",
        "scientific concept": "SCIENTIFIC",
        "military event": "EVENT",
        "engineering facility": "FAC",
        "propulsion system": "PRODUCT",
    }

    try:
        predictions = model.predict_entities(text, _GLINER_LABELS, threshold=0.5)
    except Exception as e:
        logger.warning("GLiNER prediction failed: %s", e)
        return {}

    entities: dict[str, list[str]] = {}
    for pred in predictions:
        spacy_key = _GLINER_TO_SPACY.get(pred["label"], "PRODUCT")
        name = pred["text"].strip()
        if not name:
            continue
        if spacy_key not in entities:
            entities[spacy_key] = []
        if name not in entities[spacy_key]:
            entities[spacy_key].append(name)

    return entities


# --- Regex patterns for zero-cost entity candidate extraction ---
_REGEX_ENTITY_PATTERNS = [
    # Multi-word proper nouns (Space Shuttle, Falkland Islands, Air Force Base)
    re.compile(r"\b[A-Z][a-z]+(?:[\s-]+[A-Z][a-z]+)+\b"),
    # Single capitalized word NOT at sentence start (Typhoon, Harrier, Canards)
    # Requires preceding lowercase or punctuation (not start-of-sentence)
    re.compile(r"(?<=[a-z,;]\s)[A-Z][a-z]{3,}\b"),
    # Military/aircraft designations (F-16, X-32, AV-8B, SR-71, KC-135)
    re.compile(r"\b[A-Z]{1,3}-\d+[A-Z]?\b"),
    # Hyphenated technical compounds (one-piece wing, direct-lift)
    re.compile(r"\b\w+-\w+(?:\s+\w+)?\b"),
    # Technical adjective + noun (rotating nozzles, vertical landing, delta wing)
    re.compile(
        r"\b(?:rotating|vertical|direct|delta|one-piece|stealth|carrier|"
        r"supersonic|subsonic|infrared|thrust|radar|composite|laser|nuclear|"
        r"ballistic|turbofan|afterburn(?:ing)?|short|conventional|"
        r"forward|tactical|unmanned|combat)\s+\w+(?:\s+\w+)?",
        re.IGNORECASE,
    ),
    # Lowercase technical nouns that are domain-specific (canards, fuselage, etc.)
    # These are rare enough in everyday English to be meaningful signals
    re.compile(
        r"\b(?:canard|aileron|fuselage|empennage|avionics|"
        r"afterburner|vectoring|nozzle|tailhook|catapult|"
        r"boneyard|sortie|mach|payload|airframe|bulkhead)s?\b",
        re.IGNORECASE,
    ),
    # "X noun" where X is a known article/the (Space Shuttle, Skunk Works)
    re.compile(r"\b(?:Space|Skunk|Joint|Strike|Air)\s+[A-Z]\w+", re.IGNORECASE),
]

# Words too generic to be useful as entity hints
_REGEX_STOPWORDS = frozenset(
    {
        "the",
        "this",
        "that",
        "with",
        "from",
        "have",
        "been",
        "will",
        "more",
        "than",
        "their",
        "they",
        "them",
        "there",
        "these",
        "those",
        "about",
        "would",
        "could",
        "should",
        "which",
        "where",
        "first",
        "second",
        "other",
        "after",
        "before",
        "between",
        "under",
        "over",
        "into",
    }
)


def regex_entity_candidates(text: str) -> list[str]:
    """Extract entity candidates from text using regex patterns.

    Zero-cost pre-pass that catches capitalized phrases, military designations,
    hyphenated technical terms, and technical adjective+noun pairs that LLMs
    often skip. Results are used as hints to the LLM, not final entities.
    """
    candidates = set()
    for pattern in _REGEX_ENTITY_PATTERNS:
        for m in pattern.finditer(text):
            term = m.group().strip()
            if len(term) > 3 and term.lower() not in _REGEX_STOPWORDS:
                candidates.add(term)
    # Deduplicate substrings (keep longer form)
    filtered = []
    sorted_cands = sorted(candidates, key=len, reverse=True)
    for cand in sorted_cands:
        if not any(cand.lower() in existing.lower() and cand != existing for existing in filtered):
            filtered.append(cand)
    return filtered[:50]  # Cap to avoid prompt bloat


def _format_ner_hints(ner_entities: dict[str, list[str]], category: str) -> str:
    """Format spaCy NER entities as a hint line for the LLM prompt.

    Maps enricher categories to relevant spaCy entity types.
    """
    if not ner_entities:
        return ""

    category_to_spacy = {
        "people": ["PERSON"],
        "organizations": ["ORG", "NORP"],
        "locations": ["GPE", "LOC", "FAC"],
        "dates_and_time_periods": ["DATE"],
        "technology": ["PRODUCT"],
        "events_and_milestones": ["EVENT"],
        "scientific_concepts": [],
        "statistics_and_measurements": ["QUANTITY", "CARDINAL", "PERCENT", "MONEY"],
        "themes": [],
    }

    spacy_types = category_to_spacy.get(category, [])
    if not spacy_types:
        return ""

    hints = []
    for stype in spacy_types:
        for name in ner_entities.get(stype, []):
            if name not in hints:
                hints.append(name)

    if not hints:
        return ""

    # Cap to avoid prompt bloat
    hints = hints[:30]
    return f"\nspaCy detected these potential entities (verify against the text): {', '.join(hints)}\n"
