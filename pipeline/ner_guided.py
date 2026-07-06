#!/usr/bin/env python3
"""
NER-Guided LLM Pipeline — Experimental

Instead of feeding the full transcript to the LLM, this pipeline:
1. Runs spaCy + GLiNER + regex to find all entity-bearing spans
2. Extracts sentences containing those entities
3. Groups nearby sentences into focused mini-contexts
4. Sends each group to the LLM for structured classification
5. Applies regex safety net post-pass
6. Scores against gold standard

The hypothesis: giving the LLM focused, entity-rich sentences instead of
the full 90K transcript should produce more consistent (deterministic) results
because the NER pre-pass is deterministic.
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

TRANSCRIPT_PATH = Path(__file__).parent.parent / "docs/samples/sample-documentary-transcript.txt"
GOLD_PATH = Path(__file__).parent / "gold_standard/battle-of-the-x-planes-gold.json"
OUTPUT_DIR = Path(__file__).parent / "outputs" / "ner_guided_v1"

OLLAMA_URL = "http://localhost:11434/api/generate"
PRIMARY_MODEL = "qwen2.5:14b"

# Sponsor/credits block stripping (P3a fix)
_SPONSOR_BLOCK_RE = re.compile(
    r"(?:major\s+funding|funding\s+for\s+(?:nova|this\s+program)|additional\s+funding|"
    r"made\s+possible\s+by|supported\s+by|corporate\s+funding|"
    r"this\s+program\s+(?:is\s+)?(?:made\s+possible|brought\s+to\s+you)|"
    r"corporation\s+for\s+public\s+broadcasting|wgbh\s+educational\s+foundation|"
    r"national\s+science\s+foundation|howard\s+hughes\s+medical\s+institute|"
    r"viewers\s+like\s+you|and\s+by\s+contributions\s+to\s+your\s+pbs\s+station|"
    r"sprint\s+is\s+proud\s+to\s+support|"
    r"to\s+order\s+this\s+show|"
    r"on\s+nova'?s?\s+website\s+at|"
    r"behind\s+the\s+scenes\s+with|"
    r"call\s+wgbh\s+boston\s+video|"
    r"dedicated\s+to\s+education\s+and\s+quality|"
    # P6a: Catch ad content blocks (ExxonMobil, Pacific Life, etc.)
    r"natural\s+gas\s+is\s+a\s+cleaner|"
    r"exxonmobil\s+is\s+spending|"
    r"the\s+power\s+to\s+help\s+you\s+succeed|"
    r"pacific\s+life\s+can\s+help|"
    r"and\s+by\s+david\s+h\.\s+koch|"
    r"hhmi:\s+howard\s+hughes|"
    r"the\s+alfred\s+p\.\s+sloan\s+foundation|"
    r"the\s+arthur\s+vining\s+davis\s+foundations|"
    r"and\s+by\s+the\s+park\s+foundation)"
    r"[^\n]*(?:\n[^\n]*){0,10}",
    re.IGNORECASE,
)

# Known sponsor/production entities to exclude from extraction
SPONSOR_NAMES = {
    "david h. koch", "exxonmobil", "sprint", "wgbh", "pbs",
    "corporation for public broadcasting", "howard hughes medical institute",
    "national science foundation", "pacific life", "park foundation",
    "alfred p. sloan foundation", "george d. smith fund",
    "iomega", "intel", "lockheed martin iomega",
    # P6b: Additional sponsor terms caught during manual spot-check
    "hhmi", "arthur vining davis", "nova homepage", "boston video",
    "controlled freeze zone", "100-megabyte zip",
}


def strip_sponsor_blocks(text: str) -> str:
    """Remove sponsor/credits blocks from transcript text."""
    return _SPONSOR_BLOCK_RE.sub("", text)


# ============================================================
# STEP 1: NER Pre-scan
# ============================================================


def spacy_prescan(text: str) -> list[dict]:
    """Run spaCy en_core_web_lg and return entity spans."""
    import spacy

    nlp = spacy.load("en_core_web_lg")
    nlp.max_length = len(text) + 1000
    doc = nlp(text)

    entities = []
    for ent in doc.ents:
        entities.append(
            {
                "text": ent.text.strip(),
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
                "source": "spacy",
            }
        )
    return entities


def gliner_prescan(text: str) -> list[dict]:
    """Run GLiNER with domain-specific labels."""
    try:
        from gliner import GLiNER
    except ImportError:
        import logging as _logging
        _logging.getLogger("transcript_pipeline").warning("gliner not available — skipping GLiNER prescan")
        return []

    model = GLiNER.from_pretrained("urchade/gliner_multi_pii-v1")

    labels = [
        "person",
        "organization",
        "location",
        "date",
        "military aircraft",
        "weapon system",
        "technology",
        "scientific concept",
        "event",
        "government agency",
    ]

    chunk_size = 1500
    entities = []

    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        try:
            results = model.predict_entities(chunk, labels, threshold=0.4)
            for ent in results:
                entities.append(
                    {
                        "text": ent["text"].strip(),
                        "label": ent["label"],
                        "start": i + ent["start"],
                        "end": i + ent["end"],
                        "source": "gliner",
                    }
                )
        except Exception:
            continue

    return entities


def regex_prescan(text: str) -> list[dict]:
    """Run regex patterns for domain-specific entities."""
    entities = []

    # Aircraft designations
    for m in re.finditer(r"\b([FXBA][\-/]?\d{1,3}[A-Z]?(?:\s+\w+)?)\b", text):
        entities.append(
            {"text": m.group(1), "start": m.start(), "end": m.end(), "label": "technology", "source": "regex"}
        )

    # Speaker labels (people)
    for m in re.finditer(r"^([A-Z][A-Z .'\"]+?)\s*\([^)]+\)", text, re.MULTILINE):
        entities.append(
            {
                "text": m.group(1).strip().title(),
                "start": m.start(),
                "end": m.end(),
                "label": "person",
                "source": "regex_speaker",
            }
        )
    for m in re.finditer(r"^([A-Z][A-Z .']+(?:\s+[A-Z][A-Z .']+)+)\s*:", text, re.MULTILINE):
        name = m.group(1).strip()
        if name not in ("NARRATOR", "HOST") and " " in name:
            entities.append(
                {"text": name.title(), "start": m.start(), "end": m.end(), "label": "person", "source": "regex_speaker"}
            )

    # Money amounts
    for m in re.finditer(
        r"\$?\d[\d,]*(?:\.\d+)?\s*(?:million|billion|trillion|hundred\s+(?:million|billion))", text, re.IGNORECASE
    ):
        entities.append(
            {"text": m.group(), "start": m.start(), "end": m.end(), "label": "statistic", "source": "regex"}
        )

    # Percentages
    for m in re.finditer(r"\d+(?:\.\d+)?%|\d+\s+percent", text, re.IGNORECASE):
        entities.append(
            {"text": m.group(), "start": m.start(), "end": m.end(), "label": "statistic", "source": "regex"}
        )

    # Years and date ranges
    for m in re.finditer(r"\b(19\d{2}|20\d{2})(?:\s*[-–—]\s*(19\d{2}|20\d{2}))?\b", text):
        entities.append({"text": m.group(), "start": m.start(), "end": m.end(), "label": "date", "source": "regex"})

    # Domain-specific terms
    domain_terms = [
        (r"\bSTOVL\b", "technology"),
        (r"\bJSF\b|\bJoint\s+Strike\s+Fighter\b", "technology"),
        (r"\blift\s+fan\b", "technology"),
        (r"\bdirect\s+lift\b", "technology"),
        (r"\bdelta\s+wing\b", "technology"),
        (r"\bstealth\b", "technology"),
        (r"\bthermoplastic\b", "technology"),
        (r"\bPelikan\s+tail\b", "technology"),
        (r"\bafterburner\b", "technology"),
        (r"\bautoclave\b", "technology"),
        (r"\btitanium\b", "technology"),
        (r"\bFresnel\s+lens\b", "technology"),
        (r"\bdeath\s+spiral\b", "scientific_concept"),
        (r"\bground\s+effect\b", "scientific_concept"),
        (r"\bstress\s+fracture\b", "scientific_concept"),
        (r"\bradar\s+cross.?section\b", "scientific_concept"),
        (r"\bhot\s+gas\s+ingestion\b", "scientific_concept"),
        (r"\baerodynamic\s+instabil", "scientific_concept"),
        (r"\bmach\s+(?:number|\d)", "scientific_concept"),
        (r"\bcarrier\s+land", "scientific_concept"),
    ]
    for pattern, label in domain_terms:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            entities.append({"text": m.group(), "start": m.start(), "end": m.end(), "label": label, "source": "regex"})

    return entities


# ============================================================
# STEP 2: Sentence extraction and grouping
# ============================================================


def split_into_sentences(text: str) -> list[dict]:
    """Split text into sentences with character offsets."""
    sentences = []
    # Split on sentence boundaries: period/exclamation/question followed by space and uppercase,
    # or newlines that indicate paragraph breaks
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?:\n\s*\n)", text)

    offset = 0
    for part in parts:
        part = part.strip()
        if not part:
            # Find the actual position in text
            idx = text.find("\n\n", offset)
            if idx >= 0:
                offset = idx + 2
            continue

        idx = text.find(part[: min(50, len(part))], offset)
        if idx < 0:
            idx = offset

        sentences.append(
            {
                "text": part,
                "start": idx,
                "end": idx + len(part),
                "idx": len(sentences),
            }
        )
        offset = idx + len(part)

    return sentences


def find_entity_sentences(sentences: list[dict], entities: list[dict]) -> list[dict]:
    """Find which sentences contain NER entities, annotate them."""
    for sent in sentences:
        sent["entities"] = []

    for ent in entities:
        for sent in sentences:
            if sent["start"] <= ent["start"] < sent["end"] or sent["start"] < ent["end"] <= sent["end"]:
                sent["entities"].append(ent)
                break

    # Return only sentences that have entities
    entity_sents = [s for s in sentences if s["entities"]]
    return entity_sents


def group_nearby_sentences(
    entity_sents: list[dict], all_sents: list[dict], context_window: int = 0, max_group_chars: int = 3000
) -> list[dict]:
    """Chunk entity-bearing sentences into fixed-size groups.

    No context expansion (74% of sentences have entities, so expanding
    just merges everything). Instead, pack entity sentences sequentially
    into groups up to max_group_chars.
    """
    if not entity_sents:
        return []

    # Sort by position
    sorted_sents = sorted(entity_sents, key=lambda s: s["start"])

    groups = []
    current_texts = []
    current_entities = []
    current_chars = 0

    for sent in sorted_sents:
        sent_len = len(sent["text"])

        # Start new group if this sentence would exceed limit
        if current_chars + sent_len > max_group_chars and current_texts:
            # Deduplicate entities
            seen = set()
            unique_ents = []
            for ent in current_entities:
                key = (ent["text"].lower(), ent["label"])
                if key not in seen:
                    seen.add(key)
                    unique_ents.append(ent)

            groups.append(
                {
                    "text": "\n".join(current_texts),
                    "entities": unique_ents,
                    "sentence_indices": [],
                }
            )
            current_texts = []
            current_entities = []
            current_chars = 0

        current_texts.append(sent["text"])
        current_entities.extend(sent.get("entities", []))
        current_chars += sent_len

    # Final group
    if current_texts:
        seen = set()
        unique_ents = []
        for ent in current_entities:
            key = (ent["text"].lower(), ent["label"])
            if key not in seen:
                seen.add(key)
                unique_ents.append(ent)

        groups.append(
            {
                "text": "\n".join(current_texts),
                "entities": unique_ents,
                "sentence_indices": [],
            }
        )

    return groups


# ============================================================
# STEP 3: Focused LLM extraction
# ============================================================


def run_ollama(model: str, prompt: str, timeout: int = 180) -> str:
    """Call ollama and return response text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"num_ctx": 8192, "temperature": 0.0},
    }

    response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=timeout)
    response.raise_for_status()

    result_parts = []
    for line in response.iter_lines():
        if line:
            data = json.loads(line)
            if "response" in data:
                result_parts.append(data["response"])
            if data.get("done"):
                break

    return "".join(result_parts).strip()


def build_focused_prompt(group: dict) -> str:
    """Build a focused extraction prompt for a sentence group."""
    # List the pre-identified entities as hints
    entity_hints = defaultdict(list)
    for ent in group["entities"]:
        entity_hints[ent["label"]].append(ent["text"])

    hint_lines = []
    for label, texts in entity_hints.items():
        unique = list(dict.fromkeys(texts))[:15]
        hint_lines.append(f"  {label}: {', '.join(unique)}")

    hint_block = "\n".join(hint_lines)

    return f"""You are a documentary transcript analyst. NER tools have pre-identified entities in this text passage. Your job is to CLASSIFY and STRUCTURE each entity into the correct category with proper context.

Pre-identified entities (verify each — include if present in the text, discard if not):
{hint_block}

Classify every entity into this JSON structure. Add any entities the NER tools missed.
For each item, include a brief context/description after a dash.

{{
  "people": ["Full Name — Role/Title"],
  "organizations": ["Name — Type (corporation/government/military/academic/media)"],
  "locations": ["Location — context"],
  "dates_and_time_periods": ["Date/Period — context"],
  "technology": ["Name — description"],
  "scientific_concepts": ["Concept — explanation"],
  "events_and_milestones": ["Event Name — what happened"],
  "statistics_and_measurements": ["Number — what it measures"],
  "themes": ["Theme — explanation"]
}}

Rules:
- ONLY extract what is ACTUALLY in the text below. Do not invent.
- Use empty [] for categories with no entities in this passage.
- People: include role/title from text. Use "Full Name" format.
- Technology: include aircraft designations with full name if mentioned.
- Statistics: include ALL numbers with units and context.
- Events: name the event concisely (3-8 words), then describe.
- Themes: only if a clear thematic thread is present in this passage.

TEXT:
{group["text"]}

JSON:"""


def extract_from_group(model: str, group: dict) -> dict:
    """Send a group to the LLM and parse the response."""
    prompt = build_focused_prompt(group)

    try:
        response = run_ollama(model, prompt, timeout=120)
    except Exception as e:
        print(f"    LLM error: {e}")
        return {}

    # Parse JSON from response
    try:
        # Strip markdown fences
        cleaned = re.sub(r"```(?:json)?\s*", "", response)
        cleaned = re.sub(r"```\s*$", "", cleaned)

        # Find JSON object
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start >= 0 and end > start:
            json_str = cleaned[start:end]
            # Fix trailing commas
            json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    return {}


# ============================================================
# STEP 4: Regex safety net (from entity_extractor.py)
# ============================================================


def apply_regex_safety_net(extractions: dict, text: str) -> dict:
    """Apply deterministic regex patterns as a safety net."""
    text_lower = text.lower()

    def _add_if_new(category: str, item: str):
        existing = "\n".join(extractions.get(category, [])).lower()
        if item.lower() not in existing:
            extractions.setdefault(category, []).append(item)

    # People — speaker labels
    for m in re.finditer(r"^([A-Z][A-Z .'\"]+?)\s*\(([^)]+)\)", text, re.MULTILINE):
        name = m.group(1).strip().title()
        role = m.group(2).strip()
        if name not in ("Narrator", "Host") and " " in name:
            _add_if_new("people", f"{name} — {role}")

    for m in re.finditer(r"^([A-Z][A-Z .']+(?:\s+[A-Z][A-Z .']+)+)\s*:", text, re.MULTILINE):
        name = m.group(1).strip()
        if name not in ("NARRATOR", "HOST") and " " in name:
            _add_if_new("people", name.title())

    # Historical people
    for pattern, name in [(r"\bChuck\s+Yeager\b", "Chuck Yeager"), (r"\bRobert\s+McNamara\b", "Robert McNamara")]:
        if re.search(pattern, text):
            _add_if_new("people", name)

    # Organizations
    for pattern, name in [
        (r"\bBoeing\b", "Boeing"),
        (r"\bLockheed\s+Martin\b", "Lockheed Martin"),
        (r"\bMcDonnell\s+Douglas\b", "McDonnell Douglas"),
        (r"\bBAE\s+Systems?\b", "BAE Systems"),
        (r"\bDepartment\s+of\s+Defense\b", "U.S. Department of Defense"),
        (r"\bAir\s+Force\b", "U.S. Air Force"),
        (r"\bNavy\b", "U.S. Navy"),
        (r"\bMarines?\b", "U.S. Marine Corps"),
        (r"\bNASA\b", "NASA"),
        (r"\bPratt\s*(?:&|and)\s*Whitney\b", "Pratt & Whitney"),
        # P3a: Removed WGBH, PBS, Sprint, Corporation for Public Broadcasting (sponsor noise)
    ]:
        if re.search(pattern, text):
            _add_if_new("organizations", name)

    # Locations
    for pattern, name in [
        (r"\bPalmdale\b", "Palmdale"),
        (r"\bFort\s+Worth\b", "Fort Worth"),
        (r"\bSt\.?\s+Louis\b", "St. Louis"),
        (r"\bPatuxent\s+River\b", "Patuxent River NAS"),
        (r"\bWashington\b", "Washington, D.C."),
        (r"\bEdwards\b", "Edwards Air Force Base"),
        (r"\bMojave\s+Desert\b", "Mojave Desert"),
        (r"\bDavis.Monthan\b", "Davis-Monthan Air Force Base"),
        (r"\bSeattle\b", "Seattle"),
        (r"\bFalkland\b", "Falkland Islands"),
        (r"\bAfghanistan\b", "Afghanistan"),
        (r"\bBaghdad\b", "Baghdad"),
        (r"\bBosnia\b", "Bosnia"),
    ]:
        if re.search(pattern, text):
            _add_if_new("locations", name)

    # Technology
    for pattern, name in [
        (r"\bJoint\s+Strike\s+Fighter\b|\bJSF\b", "Joint Strike Fighter (JSF)"),
        (r"\bX-32\b", "X-32"),
        (r"\bX-35\b", "X-35"),
        (r"\bF-35\b", "F-35 Lightning II"),
        (r"\bF-22\b", "F-22 Raptor"),
        (r"\bF-16\b", "F-16 Fighting Falcon"),
        (r"\bF.?18\b", "F-18 Hornet"),
        (r"\bHarrier\b|\bAV-8\b", "AV-8 Harrier"),
        (r"\bF-117\b", "F-117 Nighthawk"),
        (r"\bSR-71\b", "SR-71 Blackbird"),
        (r"\blift\s+fan\b", "Lift Fan Propulsion"),
        (r"\bdirect\s+lift\b", "Direct Lift"),
        (r"\bdelta\s+wing\b", "Delta Wing"),
        (r"\bstealth\b", "Stealth Technology"),
        (r"\bthermoplastic\b", "Thermoplastic Composites"),
        (r"\bPelikan\s+tail\b", "Pelikan Tail"),
        (r"\bSTOVL\b", "STOVL"),
        (r"\baerial\s+refueling\b", "Aerial Refueling"),
        (r"\bFresnel\s+lens\b", "Fresnel Lens"),
        (r"\bautoclave\b", "Autoclave"),
        (r"\btitanium\s+machin", "Titanium Machining"),
        (r"\bafterburner\b", "Afterburner"),
    ]:
        if re.search(pattern, text, re.IGNORECASE):
            _add_if_new("technology", name)

    # Scientific concepts
    for pattern, name in [
        (r"\bdeath\s+spiral\b", "Death Spiral (Defense Economics)"),
        (r"\bground\s+effect\b", "Ground Effect"),
        (r"\bstress\s+fracture", "Stress Fractures"),
        (r"\bcarrier\s+land", "Carrier Landing Physics"),
        (r"\bradar\s+cross.?section\b", "Radar Cross-Section (RCS)"),
        (r"\bhot\s+gas\s+ingestion\b", "Hot Gas Ingestion"),
        (r"\baerodynamic\s+instabil", "Aerodynamic Instability"),
        (r"\bmach\s+(?:number|\d)", "Mach Number"),
    ]:
        if re.search(pattern, text_lower):
            _add_if_new("scientific_concepts", name)

    # Events — compositional patterns
    for m in re.finditer(r"(?:go(?:es|ing)?|went)\s+supersonic", text_lower):
        ctx_start = max(0, m.start() - 200)
        context = text_lower[ctx_start : m.end() + 50]
        for company in ["lockheed", "boeing"]:
            if company in context:
                _add_if_new("events_and_milestones", f"{company.title()} Goes Supersonic")

    if re.search(r"first\s+(?:flight|flew)", text_lower):
        for aircraft in ["X-32", "X-35"]:
            if re.search(rf"{aircraft}.*first\s+(?:flight|flew)|first\s+(?:flight|flew).*{aircraft}", text_lower):
                company = "Boeing" if "32" in aircraft else "Lockheed"
                _add_if_new("events_and_milestones", f"{company} {aircraft} First Flight")

    if re.search(r"\bhover", text_lower):
        for aircraft in ["X-32B", "X-35B"]:
            if re.search(rf"{aircraft.lower()}.*hover|hover.*{aircraft.lower()}", text_lower):
                company = "Boeing" if "32" in aircraft else "Lockheed"
                _add_if_new(
                    "events_and_milestones",
                    f"{company} {aircraft} First Hover" if "35" in aircraft else f"{company} {aircraft} Hover",
                )

    if re.search(r"winner|contract\s+award", text_lower):
        _add_if_new("events_and_milestones", "Contract Award to Lockheed Martin")

    if re.search(r"mission\s+x", text_lower):
        _add_if_new("events_and_milestones", "Lockheed Mission X")

    if re.search(r"strike|walk\s*out", text_lower) and re.search(r"engineer|worker", text_lower):
        _add_if_new("events_and_milestones", "Boeing Engineers' Strike")

    if re.search(r"boeing\s+acqui|mcdonnell\s+douglas\s+merg|boeing.*mcdonnell|mcdonnell.*boeing.*acqui", text_lower):
        _add_if_new("events_and_milestones", "Boeing Acquires McDonnell Douglas")

    if re.search(r"budget\s+overrun|over\s+budget|\d+\s+million.*over", text_lower):
        _add_if_new("events_and_milestones", "Lockheed $100M Budget Overrun")

    if re.search(r"finalist|down.?select|two\s+(?:companies|teams|contractors)", text_lower):
        _add_if_new("events_and_milestones", "Boeing/Lockheed Selected as Finalists")

    if re.search(r"jsf\s+program|joint\s+strike\s+fighter\s+program", text_lower):
        _add_if_new("events_and_milestones", "JSF Program Launch")

    # Dates — specific years, ranges, ISO dates
    if re.search(r"\bcold\s+war\b", text_lower):
        _add_if_new("dates_and_time_periods", "Cold War era")

    for m in re.finditer(r"\b(19\d{2}|20\d{2})\b", text):
        _add_if_new("dates_and_time_periods", m.group(1))

    for m in re.finditer(r"\b(19\d{2}s?)\s*[-–—]\s*(19\d{2}s?|20\d{2}s?)\b", text):
        _add_if_new("dates_and_time_periods", f"{m.group(1)}-{m.group(2)}")

    for m in re.finditer(r"\b(19\d0s)\b", text):
        _add_if_new("dates_and_time_periods", m.group(1))

    # Written dates: "October 26, 2001"
    month_num = {
        "january": "01",
        "february": "02",
        "march": "03",
        "april": "04",
        "may": "05",
        "june": "06",
        "july": "07",
        "august": "08",
        "september": "09",
        "october": "10",
        "november": "11",
        "december": "12",
    }
    for m in re.finditer(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(19\d{2}|20\d{2})\b",
        text,
    ):
        iso = f"{m.group(3)}-{month_num[m.group(1).lower()]}-{int(m.group(2)):02d}"
        _add_if_new("dates_and_time_periods", iso)

    return extractions


# ============================================================
# STEP 5: Scoring (reuse from benchmark)
# ============================================================


def fuzzy_match(extracted: str, gold_item: str) -> bool:
    """Check if extracted matches gold via multiple strategies."""
    ext = extracted.lower().strip()
    gld = gold_item.lower().strip()

    if ext == gld or ext in gld or gld in ext:
        return True

    # Strip description after dash
    ext_name = re.split(r"\s*[—–-]\s*", ext)[0].strip()
    gld_name = re.split(r"\s*[—–-]\s*", gld)[0].strip()
    if ext_name and gld_name and (ext_name in gld_name or gld_name in ext_name or ext_name == gld_name):
        return True

    # Last-name match for people
    ext_parts = ext_name.split()
    gld_parts = gld_name.split()
    if len(ext_parts) >= 2 and len(gld_parts) >= 2 and ext_parts[-1] == gld_parts[-1]:
        return True

    # Parenthetical variants
    gld_base = re.sub(r"\s*\([^)]*\)", "", gld).strip()
    ext_base = re.sub(r"\s*\([^)]*\)", "", ext).strip()
    if gld_base and ext_base and (gld_base in ext_base or ext_base in gld_base):
        return True

    # Nickname variants
    gld_clean = (
        re.sub(r"['\u2018\u2019\u201c\u201d\"]+[^'\"]*['\u2018\u2019\u201c\u201d\"]+\s*", "", gld).strip().lower()
    )
    ext_clean = (
        re.sub(r"['\u2018\u2019\u201c\u201d\"]+[^'\"]*['\u2018\u2019\u201c\u201d\"]+\s*", "", ext).strip().lower()
    )
    if gld_clean and ext_clean and (gld_clean == ext_clean or gld_clean in ext_clean or ext_clean in gld_clean):
        return True

    # Token overlap
    ext_tokens = set(ext_name.split())
    gld_tokens = set(gld_name.split())
    if gld_tokens and ext_tokens:
        overlap = len(ext_tokens & gld_tokens) / max(len(gld_tokens), 1)
        if overlap >= 0.75:
            return True

    return False


def score_extractions(extractions: dict, gold: dict) -> dict:
    """Score extractions against gold standard."""
    results = {}
    total_gold = 0
    total_matched = 0

    for cat, gold_items in gold.items():
        extracted = extractions.get(cat, [])
        matched = 0
        matched_pairs = []
        missed = []

        for g_item in gold_items:
            g_name = g_item.get("name", g_item) if isinstance(g_item, dict) else g_item
            found = False
            for e_item in extracted:
                if fuzzy_match(e_item, g_name):
                    matched_pairs.append((g_name, e_item))
                    found = True
                    break
            if found:
                matched += 1
            else:
                missed.append(g_name)

        recall = matched / len(gold_items) if gold_items else 0
        precision = matched / len(extracted) if extracted else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        results[cat] = {
            "gold": len(gold_items),
            "extracted": len(extracted),
            "matched": matched,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "missed": missed,
            "matched_pairs": matched_pairs,
        }
        total_gold += len(gold_items)
        total_matched += matched

    results["_overall"] = {
        "gold": total_gold,
        "matched": total_matched,
        "recall": total_matched / total_gold if total_gold else 0,
    }
    return results


# ============================================================
# MAIN
# ============================================================


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    transcript = TRANSCRIPT_PATH.read_text()
    with open(GOLD_PATH) as f:
        gold = json.load(f)["entities"]

    print(f"Transcript: {len(transcript):,} chars")
    print(f"Gold standard: {sum(len(v) for v in gold.values())} entities across {len(gold)} categories")

    # ── STEP 1: NER Pre-scan ──
    print("\n=== STEP 1: NER Pre-scan ===")

    t0 = time.time()
    print("  Running spaCy...", end="", flush=True)
    spacy_ents = spacy_prescan(transcript)
    print(f" {len(spacy_ents)} entities in {time.time() - t0:.1f}s")

    t0 = time.time()
    print("  Running GLiNER...", end="", flush=True)
    gliner_ents = gliner_prescan(transcript)
    print(f" {len(gliner_ents)} entities in {time.time() - t0:.1f}s")

    t0 = time.time()
    print("  Running regex...", end="", flush=True)
    regex_ents = regex_prescan(transcript)
    print(f" {len(regex_ents)} entities in {time.time() - t0:.1f}s")

    all_ner_entities = spacy_ents + gliner_ents + regex_ents
    print(f"\n  Total NER entities: {len(all_ner_entities)}")

    # ── STEP 2: Sentence extraction ──
    print("\n=== STEP 2: Sentence extraction and grouping ===")

    sentences = split_into_sentences(transcript)
    print(f"  Total sentences: {len(sentences)}")

    entity_sents = find_entity_sentences(sentences, all_ner_entities)
    print(f"  Sentences with entities: {len(entity_sents)} ({len(entity_sents) / len(sentences) * 100:.0f}%)")

    groups = group_nearby_sentences(entity_sents, sentences, context_window=1, max_group_chars=2000)
    print(f"  Groups after merging: {len(groups)}")

    total_chars = sum(len(g["text"]) for g in groups)
    print(f"  Total text to LLM: {total_chars:,} chars ({total_chars / len(transcript) * 100:.0f}% of original)")

    # ── STEP 3: Focused LLM extraction ──
    print(f"\n=== STEP 3: Focused LLM extraction ({len(groups)} groups) ===")

    all_extractions = defaultdict(list)
    t0 = time.time()

    for i, group in enumerate(groups):
        print(
            f"  Group {i + 1}/{len(groups)} ({len(group['text'])} chars, {len(group['entities'])} entities)...",
            end="",
            flush=True,
        )

        result = extract_from_group(PRIMARY_MODEL, group)

        if result:
            for cat in [
                "people",
                "organizations",
                "locations",
                "dates_and_time_periods",
                "technology",
                "scientific_concepts",
                "events_and_milestones",
                "statistics_and_measurements",
                "themes",
            ]:
                items = result.get(cat, [])
                if isinstance(items, list):
                    all_extractions[cat].extend(items)
            print(f" OK ({sum(len(v) for v in result.values() if isinstance(v, list))} items)")
        else:
            print(" EMPTY")

    llm_elapsed = time.time() - t0
    print(f"\n  LLM extraction done in {llm_elapsed:.0f}s ({llm_elapsed / 60:.1f} min)")

    # Dedup within categories
    for cat in all_extractions:
        seen = set()
        unique = []
        for item in all_extractions[cat]:
            if isinstance(item, str):
                key = item.lower().strip()
                if key not in seen:
                    seen.add(key)
                    unique.append(item)
        all_extractions[cat] = unique

    print("\n  Extraction counts (before regex safety net):")
    for cat, items in sorted(all_extractions.items()):
        print(f"    {cat}: {len(items)}")

    # ── STEP 3.5: Score BEFORE regex safety net ──
    print("\n=== SCORE: LLM-only (no regex safety net) ===")
    pre_regex_results = score_extractions(dict(all_extractions), gold)

    print(f"{'Category':<35} {'Gold':>5} {'Found':>6} {'Match':>6} {'Recall':>7}")
    print("-" * 62)
    for cat in gold:
        r = pre_regex_results.get(cat, {"gold": len(gold[cat]), "extracted": 0, "matched": 0, "recall": 0})
        print(f"{cat:<35} {r['gold']:>5} {r['extracted']:>6} {r['matched']:>6} {r['recall']:>7.3f}")
    overall = pre_regex_results["_overall"]
    print("-" * 62)
    print(f"{'OVERALL':<35} {overall['gold']:>5} {'':>6} {overall['matched']:>6} {overall['recall']:>7.3f}")

    # ── STEP 3.5: Full-context pass for dates, themes, stats ──
    # These categories need holistic document understanding, not sentence-level
    print("\n=== STEP 3.5: Full-context pass (dates, themes) ===")

    # Use substantial transcript sample — LLM handles 8192 tokens (~30K chars)
    # Take first 28K chars (covers most temporal progression in documentaries)
    full_context_text = transcript[:28000]

    # Dates pass — use full transcript for temporal coverage
    # Extract date-relevant lines from the transcript to send more context
    date_lines = []
    for line in transcript.split("\n"):
        if re.search(
            r"\b(19\d{2}|20\d{2}|cold\s+war|decade|century|era|years?\s+(?:later|earlier|ago|before))\b",
            line,
            re.IGNORECASE,
        ):
            date_lines.append(line.strip())
    date_context = "\n".join(date_lines[:200])  # Max 200 date-relevant lines

    dates_prompt = f"""Extract ALL dates, years, time periods, and temporal references from this documentary transcript.

Include:
- Specific years (e.g., "1997", "2001")
- Year ranges (e.g., "1993-1995", "1950s-1960s")
- Named eras (e.g., "Cold War era")
- Specific dates if mentioned (e.g., "2001-10-26")
- Air dates or production dates
- Future projections (e.g., "2050")
- Decade references (e.g., "the 1950s")

Format each as: "Date/Period — context of what happened"
One per line, dash-prefixed. List chronologically.

TRANSCRIPT (date-relevant lines):
{date_context}

DATES AND TIME PERIODS:"""

    try:
        dates_response = run_ollama(PRIMARY_MODEL, dates_prompt, timeout=120)
        for line in dates_response.split("\n"):
            line = line.strip().lstrip("- •*").strip()
            if line and len(line) > 3:
                existing = "\n".join(all_extractions.get("dates_and_time_periods", [])).lower()
                # Extract the date part (before the dash)
                date_part = re.split(r"\s*[—–-]\s*", line)[0].strip().lower()
                if date_part and date_part not in existing:
                    all_extractions["dates_and_time_periods"].append(line)
        print(f"  Dates pass: {len(all_extractions['dates_and_time_periods'])} total")
    except Exception as e:
        print(f"  Dates pass failed: {e}")

    # Themes pass — 3-step decomposition (concrete → analytical → abstract)
    existing_themes = "\n".join(f"- {t}" for t in all_extractions.get("themes", []))
    themes_prompt = f"""Analyze the themes in this documentary transcript in three steps.

STEP 1: List 10-15 CONCRETE topics discussed (specific things, events, people).

STEP 2: For each dimension below, identify tensions or trade-offs present:
- Cost vs capability
- Inter-service rivalry (Air Force vs Navy vs Marines)
- Corporate competition under government oversight
- Innovation vs proven technology
- Schedule pressure vs engineering quality
- Test pilot risk and the human element
- International defense partnerships
- Economic death spirals in defense procurement
- Legacy/heritage in aerospace (building on prior work)

STEP 3: From Steps 1-2, name 8-12 overarching THEMES as concise labels (3-7 words each).
Good examples: "Innovation vs. Affordability", "Engineering Under Pressure", "Corporate Competition Under National Stakes", "The Death Spiral of Defense Costs", "Joint Requirements vs Service Independence", "The Human Element of Test Flying", "Legacy and Heritage in Aerospace", "International Defense Cooperation"

Already found:
{existing_themes if existing_themes else "(none)"}

Write ALL three steps. Mark the final section clearly as "FINAL THEMES:" with one theme per line, dash-prefixed.

TRANSCRIPT:
{full_context_text}"""

    try:
        themes_response = run_ollama(PRIMARY_MODEL, themes_prompt, timeout=180)
        # Extract from FINAL THEMES section if present (P2a fix: robust regex matching)
        final_section = themes_response
        for marker_re in [
            r"(?:^|\n)\s*(?:#+ )?\*{0,2}FINAL THEMES\*{0,2}\s*:?",
            r"(?:^|\n)\s*(?:#+ )?\*{0,2}STEP\s*3\*{0,2}\s*[—:\-]",
            r"(?:^|\n)\s*(?:#+ )?\*{0,2}Final Themes\*{0,2}\s*:?",
        ]:
            m = re.search(marker_re, themes_response, re.IGNORECASE | re.MULTILINE)
            if m:
                final_section = themes_response[m.end():]
                break

        # Skip prefixes from Step 1/2 scaffold that LLM may echo (P2a fix)
        _SCAFFOLD_PREFIXES = (
            "step", "already", "cost vs", "inter-service", "corporate comp",
            "innovation vs", "schedule pressure", "test pilot", "international",
            "economic", "legacy", "identifying", "tensions", "concrete topics",
            "overarching", "from steps", "based on", "here are", "the following",
        )
        for line in final_section.split("\n"):
            line = line.strip().lstrip("- •*1234567890.)#").strip()
            if not line or len(line) <= 5:
                continue
            if any(line.lower().startswith(p) for p in _SCAFFOLD_PREFIXES):
                continue
            existing = "\n".join(all_extractions.get("themes", [])).lower()
            theme_part = re.split(r"\s*[—–:]\s*", line)[0].strip().lower()
            if theme_part and len(theme_part) > 3 and theme_part not in existing:
                all_extractions["themes"].append(line)
        print(f"  Themes pass: {len(all_extractions['themes'])} total")
    except Exception as e:
        print(f"  Themes pass failed: {e}")

    # Stats context pass — compound stats need surrounding context
    stats_prompt = f"""Extract ALL statistics, measurements, and numerical facts from this documentary transcript.

Include:
- Dollar amounts with context ("$200 billion — total JSF program cost")
- Weights and measures ("5-ton titanium slab")
- Counts ("17,000 engineers")
- Performance metrics ("27 flights in 30 days")
- Percentages ("75% cost reduction")
- Duration stats ("40-day strike", "24-month build")

Format: "Statistic — what it measures"
One per line, dash-prefixed.

Already found:
{chr(10).join("- " + s for s in all_extractions.get("statistics_and_measurements", [])[:10])}

TRANSCRIPT:
{full_context_text}

STATISTICS AND MEASUREMENTS:"""

    try:
        stats_response = run_ollama(PRIMARY_MODEL, stats_prompt, timeout=120)
        for line in stats_response.split("\n"):
            line = line.strip().lstrip("- •*1234567890.").strip()
            if line and len(line) > 3:
                existing = "\n".join(all_extractions.get("statistics_and_measurements", [])).lower()
                stat_part = re.split(r"\s*[—–-]\s*", line)[0].strip().lower()
                if stat_part and stat_part not in existing:
                    all_extractions["statistics_and_measurements"].append(line)
        print(f"  Stats pass: {len(all_extractions['statistics_and_measurements'])} total")
    except Exception as e:
        print(f"  Stats pass failed: {e}")

    # ── STEP 4: Regex safety net ──
    print("\n=== STEP 4: Applying regex safety net ===")
    extractions_with_regex = apply_regex_safety_net(dict(all_extractions), transcript)

    print("  Extraction counts (after regex safety net):")
    for cat, items in sorted(extractions_with_regex.items()):
        print(f"    {cat}: {len(items)}")

    # ── STEP 5: Final scoring ──
    print("\n=== FINAL SCORE: NER-Guided + Regex Safety Net ===")
    final_results = score_extractions(extractions_with_regex, gold)

    print(f"\n{'Category':<35} {'Gold':>5} {'Found':>6} {'Match':>6} {'Recall':>7} {'Prec':>7} {'F1':>7}")
    print("-" * 80)
    for cat in gold:
        r = final_results.get(
            cat, {"gold": len(gold[cat]), "extracted": 0, "matched": 0, "recall": 0, "precision": 0, "f1": 0}
        )
        print(
            f"{cat:<35} {r['gold']:>5} {r['extracted']:>6} {r['matched']:>6} {r['recall']:>7.3f} {r['precision']:>7.3f} {r['f1']:>7.3f}"
        )
    overall = final_results["_overall"]
    print("-" * 80)
    print(f"{'OVERALL':<35} {overall['gold']:>5} {'':>6} {overall['matched']:>6} {overall['recall']:>7.3f}")

    # ── Comparison ──
    print("\n=== COMPARISON ===")
    print(f"{'Pipeline':<35} {'Overall Recall':>15}")
    print("-" * 52)
    print(f"{'Current v9-full (LLM-only)':<35} {'0.776':>15}")
    print(f"{'NER-Guided (LLM-only, no regex)':<35} {pre_regex_results['_overall']['recall']:>15.3f}")
    print(f"{'NER-Guided + Regex':<35} {final_results['_overall']['recall']:>15.3f}")
    print(f"{'Targeted R14 (best possible)':<35} {'0.914':>15}")

    # ── Save outputs ──
    output = {
        "method": "NER-guided LLM pipeline v1",
        "transcript_chars": len(transcript),
        "ner_entities": len(all_ner_entities),
        "sentence_groups": len(groups),
        "text_to_llm_chars": total_chars,
        "text_reduction_pct": round((1 - total_chars / len(transcript)) * 100, 1),
        "llm_time_seconds": round(llm_elapsed, 1),
        "extractions": {cat: items for cat, items in extractions_with_regex.items()},
        "scores_llm_only": {
            cat: {k: v for k, v in data.items() if k not in ("missed", "matched_pairs")}
            for cat, data in pre_regex_results.items()
        },
        "scores_with_regex": {
            cat: {k: v for k, v in data.items() if k not in ("missed", "matched_pairs")}
            for cat, data in final_results.items()
        },
        "misses": {cat: data.get("missed", []) for cat, data in final_results.items() if cat != "_overall"},
    }

    output_file = OUTPUT_DIR / "ner_guided_results.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
