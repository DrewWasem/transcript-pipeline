#!/usr/bin/env python3
"""
PBCore 2.1 XML Exporter
========================
Exports episode profiles to PBCore 2.1 XML format, the standard accepted
by 95-98% of PBS stations for MAM system integration.

Also supports Dublin Core XML, JSON, CSV, and HTML exports.

Input:  episode_profiles.json (from episode_profiler.py)
Output: Per-episode .pbcore.xml files + bulk exports in other formats

Usage:
  python3 src/workers/pbcore_exporter.py \
    --profiles nova_testing/outputs/run_20260303_1419/profiles/episode_profiles.json \
    --output-dir nova_testing/outputs/run_20260303_1419/exports \
    --format pbcore
"""

import argparse
import csv
import json
import logging
import os
import re
import time
from xml.etree.ElementTree import Element, SubElement, indent, tostring

logger = logging.getLogger(__name__)

PBCORE_NS = "http://www.pbcore.org/PBCore/PBCoreNamespace.html"


def _is_noisy_affiliation(affiliation: str) -> bool:
    """Return True if the affiliation looks like a leaked description or date range."""
    text = affiliation.strip()
    # Date ranges like "1995-1997"
    if re.match(r"^\d{4}(-\d{4})?$", text):
        return True
    # Descriptions with parenthetical notes like "Defense (mentioned historically)"
    if "(mentioned" in text.lower() or "(historical" in text.lower():
        return True
    return False


def _normalize_person_name(name: str) -> str:
    """Normalize person name case.

    Converts fully-uppercase names (transcript speaker labels like 'ALDRIDGE')
    to title case. Names that already have mixed case are returned unchanged.
    """
    if not name:
        return name
    stripped = name.strip()
    letters = [c for c in stripped if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return stripped.title()
    return stripped


# Items that are not real geographic locations (enricher misclassifications)
_NOT_LOCATIONS = {
    "20,000 feet",
    "airplane",
    "american aircraft carriers",
    "boeing",
    "boston video",
    "british aircraft carriers",
    "carrier deck",
    "cia",
    "cockpits of experimental fighters",
    "cold war",
    "engine",
    "european designers",
    "gulf war",
    "hover pit",
    "lakebed",
    "marine corp",
    "marine corps",
    "navy",
    "navy destroyer",
    "over edwards",
    "pbs.org",
    "phantom works",
    "salty dog",
    # Aircraft/vehicle designations misclassified as locations
    "f-22 raptor",
    "f-35",
    "x-32",
    "x-35",
    "av-8 harrier",
    "av-8b",
    "f-16",
    "f-18",
    "harrier",
    "raptor",
    "blackbird",
    "sr-71",
    "sr-71 blackbird",
    "p-26 peashooter",
    "p-80",
    "u-2",
    "f-117",
    "nighthawk",
}

# Phrases in locations that indicate a description, not a place name
_LOCATION_DESCRIPTION_PATTERNS = re.compile(
    r"(marked off|section|runway section|like a|facility|miles away|simulator)",
    re.IGNORECASE,
)

# Items that are not useful temporal values
_NOT_DATES = {
    "today",
    "five years",
    "half a century ago",
}

# Program/competition names misclassified as organizations
_ORG_PROGRAM_PATTERN = re.compile(
    r"\b(competition|program|contract|initiative|project|challenge|bid|race)\b",
    re.IGNORECASE,
)


def _dedup_extraction_lines(raw: str) -> list:
    """Parse newline-delimited extraction text, strip descriptions, and deduplicate.

    Filters out LLM artifacts, bare numbers/units, fragments, and duplicates.
    """
    if not raw:
        return []
    seen = set()
    results = []
    for line in raw.strip().split("\n"):
        cleaned = _strip_description(line)
        if not cleaned or len(cleaned) < 3:
            continue
        # Strip markdown bold artifacts from LLM output
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
        cleaned = cleaned.replace("**", "")
        # Skip LLM artifacts and instruction leakage
        if cleaned.startswith(("Here are", "These items", "Dash-prefixed", "After reviewing", "Based on")):
            continue
        if "from Steps" in cleaned or "from the provided text" in cleaned or "were missed" in cleaned:
            continue
        # Strip numbered list prefixes from LLM ("1. Aerial Refueling...")
        cleaned = re.sub(r"^\d+\.\s+", "", cleaned)
        if not cleaned or len(cleaned) < 3:
            continue
        # Skip bare numbers, bare units, and meaningless fragments
        if re.match(r"^[\d,.\s$%]+$", cleaned):
            continue
        if cleaned.lower() in ("miles", "percent", "program", "million dollars", "billion dollars", "today", "none"):
            continue
        key = cleaned.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        results.append(cleaned)
    return results


def _strip_description(line: str) -> str:
    """Strip description suffix from enricher entity lines.

    Handles formats like:
      'Afghanistan — Country'
      'Edwards -- Flight test location'
      '- Gulf War'
      'Fred Knox - Chief Test Pilot'
    """
    text = line.strip().lstrip("- ").strip()
    for sep in [" — ", " -- ", " – "]:
        if sep in text:
            text = text.split(sep)[0].strip()
            break
    # Handle single-dash separator only if result looks like "Name - Role"
    # (avoid stripping from names like "SR-71")
    if " - " in text:
        parts = text.split(" - ", 1)
        # Only strip if left side is >=3 chars and right side looks like a description
        if len(parts[0]) >= 3 and len(parts[1]) >= 5:
            text = parts[0].strip()
    return text


# PBCore 2.1 pbcoreDescriptionDocument is an xsd:sequence — children must
# appear in schema order. Emission sites build in narrative order, so a
# stable canonical reorder runs once before returning the document.
_PBCORE_CHILD_ORDER = [
    "pbcoreAssetType", "pbcoreAssetDate", "pbcoreIdentifier", "pbcoreTitle",
    "pbcoreSubject", "pbcoreDescription", "pbcoreGenre", "pbcoreRelation",
    "pbcoreCoverage", "pbcoreAudienceLevel", "pbcoreAudienceRating",
    "pbcoreCreator", "pbcoreContributor", "pbcorePublisher",
    "pbcoreRightsSummary", "pbcoreInstantiation", "pbcoreAnnotation",
    "pbcorePart", "pbcoreExtension",
]


def _reorder_pbcore_children(root: Element) -> None:
    """Stable-sort direct children into PBCore 2.1 sequence order."""
    rank = {tag: i for i, tag in enumerate(_PBCORE_CHILD_ORDER)}
    root[:] = sorted(list(root), key=lambda el: rank.get(el.tag, len(rank)))


def profile_to_pbcore(profile: dict) -> Element:
    """Convert an episode profile to a PBCore 2.1 XML element."""
    root = Element("pbcoreDescriptionDocument")
    root.set("xmlns", PBCORE_NS)

    # Asset type
    asset_type = SubElement(root, "pbcoreAssetType")
    asset_type.set("source", "PBCore")
    asset_type.text = "Episode"

    # Air date
    air_date = profile.get("air_date") or profile.get("enrichment", {}).get("stats", {}).get("air_date")
    if air_date:
        date_el = SubElement(root, "pbcoreAssetDate")
        date_el.set("dateType", "broadcast")
        date_el.text = str(air_date)

    # Identifier
    ep_id = profile.get("episode_name", "unknown")
    season = profile.get("season")
    ep_num = profile.get("episode_number")
    identifier = SubElement(root, "pbcoreIdentifier")
    identifier.set("source", "transcript-pipeline")
    if season and ep_num:
        identifier.text = f"S{season}E{ep_num}"
    else:
        identifier.text = ep_id

    # Titles
    series_title = SubElement(root, "pbcoreTitle")
    series_title.set("titleType", "Series")
    series_title.text = profile.get("series", "NOVA")

    ep_title = SubElement(root, "pbcoreTitle")
    ep_title.set("titleType", "Episode")
    ep_title.text = profile.get("title", ep_id)

    if season:
        season_title = SubElement(root, "pbcoreTitle")
        season_title.set("titleType", "Season")
        season_title.text = f"Season {season}"

    # Hierarchy → pbcoreSubject (L1-L6)
    hierarchy = profile.get("hierarchy", {})
    for level in ["L1", "L2", "L3", "L4", "L5", "L6"]:
        level_data = hierarchy.get(level, {})
        name = level_data.get("name")
        if name:
            subject = SubElement(root, "pbcoreSubject")
            subject.set("source", f"Transcript Pipeline Taxonomy v1 {level}")
            subject.set("annotation", level)
            subject.text = name

    # L7 tags → pbcoreSubject
    for tag in profile.get("l7_tags", [])[:20]:
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Taxonomy v1 L7")
        subject.set("annotation", "theme-tag")
        subject.text = tag

    # Fine tags → pbcoreSubject
    for tag in profile.get("fine_tags", [])[:20]:
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Taxonomy v1")
        subject.set("annotation", "fine-tag")
        subject.text = tag

    # LCSH subjects → pbcoreSubject
    for term in profile.get("lcsh_subjects", []):
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Library of Congress Subject Headings")
        subject.text = term

    # AI Descriptions (multi-tier if available)
    description_tiers = profile.get("enrichment", {}).get("description_tiers", {})
    description = profile.get("ai_description", "")

    if description_tiers:
        for tier_name, tier_text in description_tiers.items():
            if tier_text:
                desc_el = SubElement(root, "pbcoreDescription")
                tier_label = {
                    "headline": "Headline",
                    "short": "Short Description",
                    "long": "Description",
                    "medium": "Episode Description",
                    "educational": "Educational Description",
                }.get(tier_name, tier_name.title())
                desc_el.set("descriptionType", tier_label)
                desc_el.text = tier_text
    elif description:
        desc_el = SubElement(root, "pbcoreDescription")
        desc_el.set("descriptionType", "Episode Description")
        desc_el.text = description

    # Genre from hierarchy L1
    l1_name = hierarchy.get("L1", {}).get("name")
    if l1_name:
        genre = SubElement(root, "pbcoreGenre")
        genre.set("source", "Transcript Pipeline Taxonomy")
        genre.text = l1_name

    # Extractions → coverage and contributors
    enrichment = profile.get("enrichment", {})
    extractions = enrichment.get("extractions", {})

    # Locations → pbcoreCoverage spatial
    # Pass 1: basic filter (existing logic)
    _filtered_locs = []
    for loc in _dedup_extraction_lines(extractions.get("locations", "")):
        loc_lower = loc.lower()
        if loc_lower in _NOT_LOCATIONS:
            continue
        if len(loc) > 60 or _LOCATION_DESCRIPTION_PATTERNS.search(loc):
            continue
        _filtered_locs.append(loc)

    # Pass 2: subsumption — drop "Palmdale" when "Palmdale, California" exists
    _loc_lowers = [l.lower() for l in _filtered_locs]
    for loc in _filtered_locs:
        loc_lower = loc.lower()
        if any(loc_lower != other and loc_lower in other for other in _loc_lowers):
            continue
        cov = SubElement(root, "pbcoreCoverage")
        cov_val = SubElement(cov, "coverage")
        cov_val.text = loc
        cov_type = SubElement(cov, "coverageType")
        cov_type.text = "Spatial"

    # Dates → pbcoreCoverage temporal
    _YEAR_PATTERN = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")
    for date_val in _dedup_extraction_lines(extractions.get("dates_and_time_periods", "")):
        if date_val.lower() in _NOT_DATES:
            continue
        # Skip description phrases: > 5 words AND no 4-digit year
        words = date_val.split()
        if len(words) > 5 and not _YEAR_PATTERN.search(date_val):
            continue
        cov = SubElement(root, "pbcoreCoverage")
        cov_val = SubElement(cov, "coverage")
        cov_val.text = date_val
        cov_type = SubElement(cov, "coverageType")
        cov_type.text = "Temporal"

    # People → pbcoreContributor (use structured entities if available)
    structured = enrichment.get("structured_entities", {})
    people_structured = structured.get("people", [])
    seen_people = set()
    if people_structured:
        for person in people_structured:
            name = person.get("name", "")
            if not name or len(name) < 3:
                continue
            key = name.lower().strip()
            if key in seen_people:
                continue
            seen_people.add(key)
            contrib = SubElement(root, "pbcoreContributor")
            contrib_name = SubElement(contrib, "contributor")
            contrib_name.text = _normalize_person_name(name)
            contrib_role = SubElement(contrib, "contributorRole")
            role = person.get("role", "Subject")
            # Clean role: strip trailing/leading parens and fix unmatched parens
            if role:
                role = role.strip("()").strip()
                # Remove trailing unmatched open paren with content (e.g. "Director (1999-2001")
                if "(" in role and ")" not in role:
                    role = role.split("(")[0].strip()
            # If role looks like an org name (contains the person's name), use "Subject"
            if not role or role.lower() in ("spectator", "subject", ""):
                role = "Subject"
            contrib_role.text = role
            affiliation = person.get("affiliation") or ""
            # Clean affiliations: strip mismatched parentheses
            affiliation = affiliation.strip("()").strip()
            # Clean affiliations that have descriptions or date ranges leaked in
            if affiliation and not _is_noisy_affiliation(affiliation):
                contrib_name.set("affiliation", affiliation)
    else:
        for person in _dedup_extraction_lines(extractions.get("people", "")):
            contrib = SubElement(root, "pbcoreContributor")
            contrib_name = SubElement(contrib, "contributor")
            contrib_name.text = _normalize_person_name(person)
            contrib_role = SubElement(contrib, "contributorRole")
            contrib_role.text = "Subject"

    # Organizations → pbcoreSubject (annotation="organization")
    # PBCore 2.1 §4.2: pbcoreContributor is for people; organizations that are
    # subjects of the documentary belong in pbcoreSubject.
    all_orgs = _dedup_extraction_lines(extractions.get("organizations", ""))
    all_orgs.sort(key=len, reverse=True)
    seen_orgs = set()
    for org in all_orgs:
        org_lower = org.lower()
        if any(org_lower in s and org_lower != s for s in seen_orgs):
            continue
        # Drop program/competition names misclassified as orgs
        if _ORG_PROGRAM_PATTERN.search(org):
            continue
        seen_orgs.add(org_lower)
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Enrichment")
        subject.set("annotation", "organization")
        subject.text = org

    # Technology → pbcoreSubject (skip sentence-length items and misclassified non-tech)
    _NOT_TECHNOLOGY = {
        "british invasion of america by the beatles",
        "palmdale",
    }
    _TECH_LOCATION_PATTERN = re.compile(r"\b(boneyard|air force base|arizona|california|desert)\b", re.IGNORECASE)
    _TECH_PERSON_PATTERN = re.compile(
        r"^(test pilot|chief pilot|pilot|engineer|director|colonel|captain|general)\b",
        re.IGNORECASE,
    )
    _TECH_STAT_PATTERN = re.compile(
        r"\b\d[\d,]*[-\s]?(pound|ton|foot|feet|inch|mile|km|kg|lbs?|mph|knot)\b",
        re.IGNORECASE,
    )
    _TECH_EVENT_VERBS = re.compile(
        r"^(first|initial|maiden|successfully|completed|wins|won|lost|awarded|flew|tested)\b",
        re.IGNORECASE,
    )
    for item in _dedup_extraction_lines(extractions.get("technology", "")):
        if len(item) > 80:
            continue
        if item.lower() in _NOT_TECHNOLOGY:
            continue
        if _TECH_LOCATION_PATTERN.search(item):
            continue
        if _TECH_PERSON_PATTERN.match(item):
            continue
        if _TECH_STAT_PATTERN.search(item):
            continue
        if _TECH_EVENT_VERBS.match(item):
            continue
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Enrichment")
        subject.set("annotation", "technology")
        subject.text = item

    # Scientific concepts → pbcoreSubject
    for item in _dedup_extraction_lines(extractions.get("scientific_concepts", "")):
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Enrichment")
        subject.set("annotation", "scientific-concept")
        subject.text = item

    # Events → pbcoreSubject
    for item in _dedup_extraction_lines(extractions.get("events_and_milestones", "")):
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Enrichment")
        subject.set("annotation", "event")
        subject.text = item

    # Themes → pbcoreSubject (fuzzy dedup to collapse near-duplicate theme wordings)
    _raw_themes = _dedup_extraction_lines(extractions.get("themes", ""))
    _theme_deduped = []
    _theme_lowers = []
    for item in _raw_themes:
        item_lower = item.lower()
        item_words = set(item_lower.replace("/", " ").replace("-", " ").split())
        is_dup = False
        for existing_lower in _theme_lowers:
            # SequenceMatcher
            from difflib import SequenceMatcher

            if SequenceMatcher(None, item_lower, existing_lower).ratio() > 0.55:
                is_dup = True
                break
            # Jaccard word overlap
            ex_words = set(existing_lower.replace("/", " ").replace("-", " ").split())
            if item_words and ex_words:
                jaccard = len(item_words & ex_words) / len(item_words | ex_words)
                if jaccard > 0.4:
                    is_dup = True
                    break
        if not is_dup:
            _theme_deduped.append(item)
            _theme_lowers.append(item_lower)
    for item in _theme_deduped[:15]:  # Cap at 15 themes in XML
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Enrichment")
        subject.set("annotation", "theme")
        subject.text = item

    # Statistics → pbcoreSubject (skip items that are just dollar amounts
    # repeated with different suffixes — dedup on the numeric value)
    seen_stats = set()
    for item in _dedup_extraction_lines(extractions.get("statistics_and_measurements", "")):
        # Drop bare values shorter than 12 chars (e.g., "$19.95", "99%", "100%")
        if len(item) < 12:
            continue
        if len(item) > 60:  # Sentence, not a measurement
            continue
        # Normalize dollar amounts for dedup:
        # "$200 billion" == "200 billion dollars" == "$200B"
        stat_key = re.sub(r"[$,]", "", item.lower()).strip()
        # Remove trailing "dollars" so "$200 billion" and "200 billion dollars" match
        stat_key = re.sub(r"\s+dollars$", "", stat_key)
        if stat_key in seen_stats:
            continue
        seen_stats.add(stat_key)
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Enrichment")
        subject.set("annotation", "statistic")
        subject.text = item

    # Segment timestamps → pbcorePart
    segment_timestamps = enrichment.get("segment_timestamps", [])
    if segment_timestamps:
        for seg in segment_timestamps:
            part = SubElement(root, "pbcorePart")
            part_title = SubElement(part, "pbcoreTitle")
            part_title.set("titleType", "Segment")
            part_title.text = seg.get("title", f"Segment {seg.get('chunk_index', 0) + 1}")

            if seg.get("start_time"):
                part_start = SubElement(part, "pbcoreAssetDate")
                part_start.set("dateType", "segment-start")
                part_start.text = seg["start_time"]
            if seg.get("end_time"):
                part_end = SubElement(part, "pbcoreAssetDate")
                part_end.set("dateType", "segment-end")
                part_end.text = seg["end_time"]

    # Publisher elements from metadata sidecar
    _pbmeta = profile.get("metadata", {})
    if _pbmeta.get("copyright_holder"):
        pub = SubElement(root, "pbcorePublisher")
        pub_name_el = SubElement(pub, "publisher")
        pub_name_el.text = _pbmeta["copyright_holder"]
        pub_role_el = SubElement(pub, "publisherRole")
        pub_role_el.text = "Copyright Holder"
    if _pbmeta.get("producer"):
        pub2 = SubElement(root, "pbcorePublisher")
        pub2_name = SubElement(pub2, "publisher")
        pub2_name.text = _pbmeta["producer"]
        pub2_role = SubElement(pub2, "publisherRole")
        pub2_role.text = "Producer"
    if _pbmeta.get("language"):
        lang_el = SubElement(root, "pbcoreAnnotation")
        lang_el.set("annotationType", "language")
        lang_el.text = _pbmeta["language"]

    # --- Quotes ---
    quotes_data = enrichment.get("quotes")
    if quotes_data:
        for q in quotes_data.get("quotes", [])[:20]:  # Cap at 20 quotes
            text_val = q.get("text", "").strip()
            if not text_val or len(text_val) < 15:
                continue
            speaker = q.get("speaker", "")
            # Skip narrator quotes — they're scene descriptions, not real quotes
            if speaker and speaker.upper() == "NARRATOR":
                continue
            # Strip embedded newlines (transcript formatting leak)
            text_val = re.sub(r"\s*\n\s*", " ", text_val).strip()
            # Truncate at speaker contamination (another speaker's name in ALL CAPS + colon)
            speaker_break = re.search(r"\n?[A-Z][A-Z .']+\s*(?:\([^)]*\))?\s*:", text_val)
            if speaker_break:
                text_val = text_val[: speaker_break.start()].strip()
            # Cap quote length at 300 chars
            if len(text_val) > 300:
                cut = text_val[:300].rfind(" ")
                text_val = text_val[: cut if cut > 100 else 300] + "..."
            if not text_val or len(text_val) < 15:
                continue
            ann = SubElement(root, "pbcoreAnnotation")
            ann.set("annotationType", "Quote")
            if speaker:
                ann.set("ref", f"speaker:{speaker}")
            ann.text = text_val

    # Annotations (metadata)
    enrichment_model = profile.get("enrichment_model", "qwen2.5:7b")
    annotations = {
        "enrichment_model": enrichment_model,
        "pipeline_run_id": profile.get("pipeline_run_id", ""),
        "low_confidence": str(profile.get("low_confidence", False)).lower(),
    }

    # Entity count from enrichment
    total_entities = 0
    for cat_text in extractions.values():
        if isinstance(cat_text, str):
            total_entities += len([l for l in cat_text.split("\n") if l.strip()])
    annotations["entity_count"] = str(total_entities)

    # Matched insights → pbcoreSubject (from Insight Library matching)
    match_data = profile.get("match_data") or {}
    matched_insights = match_data.get("matched_insights", [])
    for insight in matched_insights:
        if isinstance(insight, str):
            insight_name = insight
            score = None
        elif isinstance(insight, dict):
            insight_name = insight.get("name")
            score = insight.get("score")
        else:
            continue
        if not insight_name:
            continue
        subject = SubElement(root, "pbcoreSubject")
        subject.set("source", "Transcript Pipeline Editorial Topics")
        subject.set("annotation", "insight-match")
        if score is not None:
            subject.set("ref", f"score:{score:.3f}")
        subject.text = insight_name

    if matched_insights:
        annotations["insight_match_count"] = str(len(matched_insights))
        scores = [i.get("score", 0) for i in matched_insights if isinstance(i, dict)]
        if scores:
            annotations["insight_avg_score"] = f"{sum(scores) / len(scores):.3f}"

    # Best match score
    if "best_score" in match_data:
        annotations["confidence"] = str(match_data["best_score"])

    for ann_type, ann_val in annotations.items():
        if ann_val:
            ann = SubElement(root, "pbcoreAnnotation")
            ann.set("annotationType", ann_type)
            ann.text = ann_val

    # pbcoreDescription is required by the 2.1 schema — guarantee one exists.
    if not root.findall("pbcoreDescription"):
        fallback_desc = SubElement(root, "pbcoreDescription")
        fallback_desc.text = profile.get("ai_description") or "No description available."

    _reorder_pbcore_children(root)
    return root


def export_pbcore(profiles: list[dict], output_dir: str) -> int:
    """Export profiles as individual PBCore 2.1 XML files."""
    pbcore_dir = os.path.join(output_dir, "pbcore")
    os.makedirs(pbcore_dir, exist_ok=True)

    count = 0
    for profile in profiles:
        ep_name = profile.get("episode_name", f"episode_{count}")
        root = profile_to_pbcore(profile)
        indent(root, space="  ")

        xml_bytes = tostring(root, encoding="unicode", xml_declaration=False)
        xml_content = f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_bytes}\n'

        output_path = os.path.join(pbcore_dir, f"{ep_name}.pbcore.xml")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(xml_content)
        count += 1

    return count


def export_json(profiles: list[dict], output_dir: str) -> str:
    """Export all profiles as a single JSON file."""
    output_path = os.path.join(output_dir, "all_profiles.json")
    with open(output_path, "w") as f:
        json.dump(profiles, f, indent=2)
    return output_path


def export_csv(profiles: list[dict], output_dir: str) -> str:
    """Export key fields as CSV."""
    output_path = os.path.join(output_dir, "profiles.csv")

    fieldnames = [
        "episode_name",
        "title",
        "series",
        "season",
        "episode_number",
        "l1_name",
        "l2_name",
        "l3_name",
        "hierarchy_path",
        "low_confidence",
        "l7_tag_count",
        "fine_tag_count",
        "related_count",
        "description_length",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for profile in profiles:
            hierarchy = profile.get("hierarchy", {})
            writer.writerow(
                {
                    "episode_name": profile.get("episode_name", ""),
                    "title": profile.get("title", ""),
                    "series": profile.get("series", ""),
                    "season": profile.get("season", ""),
                    "episode_number": profile.get("episode_number", ""),
                    "l1_name": hierarchy.get("L1", {}).get("name", ""),
                    "l2_name": hierarchy.get("L2", {}).get("name", ""),
                    "l3_name": hierarchy.get("L3", {}).get("name", ""),
                    "hierarchy_path": hierarchy.get("path", ""),
                    "low_confidence": profile.get("low_confidence", False),
                    "l7_tag_count": len(profile.get("l7_tags", [])),
                    "fine_tag_count": len(profile.get("fine_tags", [])),
                    "related_count": len(profile.get("related_episodes", [])),
                    "description_length": len(profile.get("ai_description", "")),
                }
            )

    return output_path


def export_html(profiles: list[dict], output_dir: str) -> str:
    """Export as dark-theme HTML review report."""
    output_path = os.path.join(output_dir, "review_report.html")

    # Sort by hierarchy path
    profiles_sorted = sorted(
        profiles,
        key=lambda p: p.get("hierarchy", {}).get("path", "zzz"),
    )

    # Count stats
    total = len(profiles_sorted)
    low_conf = sum(1 for p in profiles_sorted if p.get("low_confidence"))
    l1_groups = {}
    for p in profiles_sorted:
        l1 = p.get("hierarchy", {}).get("L1", {}).get("name", "Unassigned")
        l1_groups[l1] = l1_groups.get(l1, 0) + 1

    # Build episode cards
    episode_cards = []
    for i, p in enumerate(profiles_sorted):
        hierarchy = p.get("hierarchy", {})
        path = hierarchy.get("path", "Unassigned")
        confidence_badge = (
            '<span class="badge low">LOW CONFIDENCE</span>'
            if p.get("low_confidence")
            else '<span class="badge high">High confidence</span>'
        )

        fine_tags_html = " ".join(f'<span class="tag">{t}</span>' for t in p.get("fine_tags", [])[:10])

        related_html = ""
        for rel in p.get("related_episodes", [])[:5]:
            method_class = rel.get("method", "entity_overlap")
            related_html += (
                f'<div class="related-item">'
                f'<span class="related-name">{rel.get("title", rel.get("episode", ""))}</span> '
                f'<span class="related-score">{rel.get("score", 0):.3f}</span> '
                f'<span class="related-method {method_class}">{rel.get("method", "")}</span>'
                f"</div>"
            )

        desc = p.get("ai_description", "")[:500]

        episode_cards.append(f"""
        <div class="episode-card" id="ep-{i}">
            <div class="episode-header" onclick="this.parentElement.classList.toggle('expanded')">
                <span class="episode-title">{p.get("title", p.get("episode_name", ""))}</span>
                {confidence_badge}
                <span class="hierarchy-path">{path}</span>
            </div>
            <div class="episode-body">
                <div class="description">{desc}</div>
                <div class="tags-section">
                    <strong>Fine Tags:</strong> {fine_tags_html}
                </div>
                <div class="related-section">
                    <strong>Related Episodes:</strong>
                    {related_html if related_html else "<em>None computed</em>"}
                </div>
            </div>
        </div>
        """)

    l1_summary_rows = "\n".join(
        f"<tr><td>{name}</td><td>{count}</td></tr>" for name, count in sorted(l1_groups.items(), key=lambda x: -x[1])
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>NOVA Episode Profiles — Pipeline Review</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #0f172a; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; padding: 2rem; }}
h1 {{ color: #38bdf8; margin-bottom: 0.5rem; }}
h2 {{ color: #7dd3fc; margin: 1.5rem 0 0.5rem; }}
.stats {{ display: flex; gap: 2rem; margin: 1rem 0 2rem; flex-wrap: wrap; }}
.stat {{ background: #1e293b; padding: 1rem 1.5rem; border-radius: 12px; min-width: 150px; }}
.stat-value {{ font-size: 2rem; font-weight: 700; color: #38bdf8; }}
.stat-label {{ color: #94a3b8; font-size: 0.85rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
th, td {{ padding: 0.5rem 1rem; text-align: left; border-bottom: 1px solid #334155; }}
th {{ color: #38bdf8; }}
.episode-card {{ background: #1e293b; border-radius: 12px; margin: 0.5rem 0; overflow: hidden; }}
.episode-header {{ padding: 1rem 1.5rem; cursor: pointer; display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }}
.episode-header:hover {{ background: #334155; }}
.episode-title {{ font-weight: 600; color: #f1f5f9; min-width: 200px; }}
.hierarchy-path {{ color: #94a3b8; font-size: 0.85rem; margin-left: auto; }}
.badge {{ padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }}
.badge.high {{ background: #064e3b; color: #6ee7b7; }}
.badge.low {{ background: #7f1d1d; color: #fca5a5; }}
.episode-body {{ display: none; padding: 0 1.5rem 1rem; }}
.episode-card.expanded .episode-body {{ display: block; }}
.description {{ color: #cbd5e1; margin: 0.5rem 0; font-size: 0.9rem; line-height: 1.5; }}
.tag {{ display: inline-block; background: #334155; color: #7dd3fc; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; margin: 2px; }}
.related-item {{ padding: 4px 0; display: flex; gap: 0.5rem; align-items: center; }}
.related-name {{ color: #e2e8f0; }}
.related-score {{ color: #94a3b8; font-size: 0.85rem; }}
.related-method {{ font-size: 0.75rem; padding: 1px 6px; border-radius: 4px; }}
.related-method.both {{ background: #064e3b; color: #6ee7b7; }}
.related-method.cluster {{ background: #1e3a5f; color: #7dd3fc; }}
.related-method.entity_overlap {{ background: #3f3f46; color: #a1a1aa; }}
.tags-section, .related-section {{ margin: 0.5rem 0; }}
</style>
</head>
<body>
<h1>NOVA Episode Profiles</h1>
<p style="color: #94a3b8;">Generated by Transcript Pipeline</p>

<div class="stats">
    <div class="stat"><div class="stat-value">{total}</div><div class="stat-label">Episodes</div></div>
    <div class="stat"><div class="stat-value">{len(l1_groups)}</div><div class="stat-label">L1 Categories</div></div>
    <div class="stat"><div class="stat-value">{low_conf}</div><div class="stat-label">Low Confidence</div></div>
</div>

<h2>L1 Category Distribution</h2>
<table>
<tr><th>Category</th><th>Episodes</th></tr>
{l1_summary_rows}
</table>

<h2>All Episodes</h2>
<p style="color: #94a3b8; margin-bottom: 1rem;">Click to expand</p>
{"".join(episode_cards)}

</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(html)

    return output_path


def run_export(
    profiles_path: str,
    output_dir: str,
    formats: list[str] | None = None,
) -> dict:
    """Main entry point: export profiles in multiple formats.

    Args:
        profiles_path: Path to episode_profiles.json
        output_dir: Base output directory
        formats: List of formats to export (default: all)

    Returns:
        Summary dict
    """
    if formats is None:
        formats = ["pbcore", "json", "csv", "html"]

    logger.info(f"=== Exporting profiles: {', '.join(formats)} ===")
    t_start = time.time()

    with open(profiles_path) as f:
        profiles = json.load(f)
    logger.info(f"Loaded {len(profiles)} profiles")

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    if "pbcore" in formats:
        count = export_pbcore(profiles, output_dir)
        results["pbcore"] = {"count": count, "dir": os.path.join(output_dir, "pbcore")}
        logger.info(f"PBCore: {count} XML files")

    if "json" in formats:
        path = export_json(profiles, output_dir)
        results["json"] = {"path": path}
        logger.info(f"JSON: {path}")

    if "csv" in formats:
        path = export_csv(profiles, output_dir)
        results["csv"] = {"path": path}
        logger.info(f"CSV: {path}")

    if "html" in formats:
        path = export_html(profiles, output_dir)
        results["html"] = {"path": path}
        logger.info(f"HTML: {path}")

    elapsed = round(time.time() - t_start, 1)

    summary = {
        "total_profiles": len(profiles),
        "formats_exported": formats,
        "results": results,
        "elapsed_seconds": elapsed,
    }

    with open(os.path.join(output_dir, "export_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"=== Export complete in {elapsed}s ===")
    return summary


def main():
    parser = argparse.ArgumentParser(description="PBCore 2.1 + Multi-Format Exporter")
    parser.add_argument("--profiles", required=True, help="Path to episode_profiles.json")
    parser.add_argument("--output-dir", required=True, help="Output directory for exports")
    parser.add_argument(
        "--format",
        nargs="+",
        default=["pbcore", "json", "csv", "html"],
        choices=["pbcore", "json", "csv", "html"],
        help="Export formats (default: all)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--output-json", default=None, help="Write result dict to this JSON file path")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    result = run_export(
        profiles_path=args.profiles,
        output_dir=args.output_dir,
        formats=args.format,
    )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Result written to {args.output_json}")
    else:
        print("\nExport summary:")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
