#!/usr/bin/env python3
"""Transcript Pipeline runner — folder-based workflow.

Drop transcripts (.txt/.md) or media files (.mp3/.mp4/.wav/.m4a/.mov/.flac)
into input/, then:

    python run.py process              # full run (requires Ollama for enrichment)
    python run.py process --no-llm     # deterministic stages only (no LLM needed)
    python run.py process --model qwen2.5:7b
    python run.py status               # folder counts + recent runs

Per episode, results land in output/<slug>/:
    enriched.json     full enrichment (entities, themes, quotes, summaries)
    profile.json      assembled episode profile
    pbcore.xml        PBCore 2.1 metadata export
    quotes.json       extracted quotes
    timestamps.json   chunk → time alignment (audio inputs)
    report.md         human-readable summary

Consumed inputs move to archive/<timestamp>-<name>. Failed runs keep their
processing/<slug>/ scratch dir for debugging; successful runs clean it up.
"""

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from xml.etree.ElementTree import indent, tostring

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config  # noqa: E402

logger = logging.getLogger("run")

TRANSCRIPT_EXTS = {".txt", ".md"}
MEDIA_EXTS = {".mp3", ".mp4", ".wav", ".m4a", ".mov", ".flac"}


def _dir(name: str) -> Path:
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def _slugify(stem: str) -> str:
    slug = "".join(c.lower() if c.isalnum() else "-" for c in stem)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-") or "episode"


def _ollama_up() -> bool:
    try:
        import requests

        base = config.OLLAMA_URL.split("/api/")[0]
        return requests.get(f"{base}/api/tags", timeout=3).ok
    except Exception:
        return False


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _load_whisper_segments(workdir: Path) -> list | None:
    for candidate in sorted(workdir.glob("*.json")):
        try:
            data = json.loads(candidate.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        segments = data.get("segments") if isinstance(data, dict) else data
        if isinstance(segments, list) and segments and isinstance(segments[0], dict) and "start" in segments[0]:
            return segments
    return None


def _read_ingested_transcript(workdir: Path) -> str | None:
    txts = sorted(workdir.glob("*.txt"), key=lambda p: p.stat().st_size, reverse=True)
    return txts[0].read_text() if txts else None


def _deterministic_enrichment(text: str, slug: str) -> dict:
    """LLM-free enrichment shell: preprocessing, chunking, regex quotes."""
    from pipeline.ner_guided import strip_sponsor_blocks
    from pipeline.quote_extractor import extract_quotes
    from pipeline.text_preprocessor import split_transcript, strip_production_credits

    cleaned = strip_sponsor_blocks(strip_production_credits(text))
    chunks = split_transcript(cleaned)
    quotes = extract_quotes(cleaned)
    return {
        "_title": slug.replace("-", " ").title(),
        "description": "(deterministic run — LLM stages skipped)",
        "chunk_count": len(chunks),
        "chunks": chunks,
        "structured_entities": {},
        "quotes": quotes,
        "stats": {"input_chars": len(text), "output_chars": 0, "duration_seconds": 0.0, "mode": "no-llm"},
    }


def _align_timestamps(enrichment: dict, whisper_segments: list) -> list | None:
    chunks = enrichment.get("chunks") or []
    if not chunks or not whisper_segments:
        return None
    from pipeline import timestamp_aligner as ta

    chunk_dicts = [c if isinstance(c, dict) else {"text": str(c)} for c in chunks]
    if hasattr(ta, "align_chunks_by_anchor_words"):
        return ta.align_chunks_by_anchor_words(chunk_dicts, whisper_segments)
    # Fallback for older aligner API
    char_map = ta.build_char_to_time_map(whisper_segments)
    offsets = [{"char_start": c.get("char_start", 0), "char_end": c.get("char_end", 0)} for c in chunk_dicts]
    return ta.align_chunks_to_timestamps(offsets, char_map, whisper_segments)


def process_one(path: Path, *, no_llm: bool, model: str, diarize: bool) -> dict:
    from pipeline.episode_profiler import build_episode_profile
    from pipeline.pbcore_exporter import profile_to_pbcore

    slug = _slugify(path.stem)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    workdir = _dir(config.PROCESSING_DIR) / slug
    outdir = _dir(config.OUTPUT_DIR) / slug
    workdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Obtain transcript (+ whisper segments when starting from media)
    whisper_segments = None
    if path.suffix.lower() in MEDIA_EXTS:
        from pipeline.audio_ingest import ingest_audio_file

        logger.info("[%s] transcribing media (%s)...", slug, config.WHISPER_MODEL)
        ingest_audio_file(
            path,
            workdir,
            model=config.WHISPER_MODEL,
            diarize=diarize,
            hf_token=config.HF_TOKEN or None,
        )
        text = _read_ingested_transcript(workdir)
        if not text:
            raise RuntimeError("transcription produced no transcript text")
        whisper_segments = _load_whisper_segments(workdir)
    else:
        text = path.read_text()

    if not text.strip():
        raise RuntimeError("empty input")

    # 2. Enrichment
    if no_llm:
        enrichment = _deterministic_enrichment(text, slug)
    else:
        from pipeline.transcript_enricher import enrich_transcript

        logger.info("[%s] enriching with %s...", slug, model)
        enrichment = enrich_transcript(
            text,
            model=model,
            episode_slug=slug,
            enable_insight_feedback=False,
            promote_to_insights=False,
        )

    _write_json(outdir / "enriched.json", enrichment)
    _write_json(outdir / "quotes.json", enrichment.get("quotes") or [])

    # 3. Timestamp alignment (only meaningful when we have whisper segments)
    if whisper_segments:
        aligned = _align_timestamps(enrichment, whisper_segments)
        if aligned:
            _write_json(outdir / "timestamps.json", aligned)

    # 4. Profile + PBCore export
    profile = build_episode_profile(slug, enrichment, None, None, [], run_id)
    _write_json(outdir / "profile.json", profile)
    xml_root = profile_to_pbcore(profile)
    indent(xml_root)
    xml_bytes = tostring(xml_root, encoding="utf-8")
    (outdir / "pbcore.xml").write_bytes(b'<?xml version="1.0" encoding="UTF-8"?>\n' + xml_bytes)

    from pipeline.pbcore_validator import validate_pbcore

    valid, verrors = validate_pbcore(xml_bytes)
    if valid is False:
        logger.warning("[%s] PBCore schema validation FAILED: %s", slug, "; ".join(verrors[:3]))
    elif valid is None:
        logger.info("[%s] %s", slug, verrors[0])
    else:
        logger.info("[%s] pbcore.xml validates against PBCore 2.1 XSD", slug)

    # 5. Human report
    report = None
    if not no_llm:
        try:
            from pipeline.transcript_enricher import format_text_output

            report = format_text_output(enrichment)
        except Exception as exc:  # report is a nicety, never fatal
            logger.warning("report formatting failed (non-fatal): %s", exc)
    if report is None:
        report = (
            f"# {profile.get('title', slug)}\n\n"
            f"- Mode: {'deterministic (--no-llm)' if no_llm else model}\n"
            f"- Chunks: {enrichment.get('chunk_count', 0)}\n"
            f"- Quotes: {len(enrichment.get('quotes') or [])}\n"
            f"- Input chars: {enrichment.get('stats', {}).get('input_chars', len(text))}\n"
        )
    (outdir / "report.md").write_text(report)

    # 6. Archive input, clean scratch
    archive_dir = _dir(config.ARCHIVE_DIR)
    shutil.move(str(path), archive_dir / f"{run_id}-{path.name}")
    shutil.rmtree(workdir, ignore_errors=True)

    return {"episode": slug, "status": "ok", "seconds": round(time.time() - t0, 1), "output": str(outdir)}


def cmd_process(args) -> int:
    input_dir = _dir(config.INPUT_DIR)
    candidates = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in TRANSCRIPT_EXTS | MEDIA_EXTS
    )
    if not candidates:
        print(f"Nothing to do — drop .txt/.md transcripts or media files into {input_dir}/")
        return 0

    if not args.no_llm and not _ollama_up():
        print(
            f"Ollama is not reachable at {config.OLLAMA_URL}.\n"
            "Start it (`ollama serve`) or rerun with --no-llm for the deterministic stages only."
        )
        return 2

    results = []
    for path in candidates:
        try:
            results.append(process_one(path, no_llm=args.no_llm, model=args.model, diarize=args.diarize))
        except Exception as exc:
            logger.error("[%s] FAILED: %s", path.name, exc)
            results.append({"episode": path.name, "status": f"failed: {exc}", "seconds": None, "output": None})

    print("\n=== Transcript Pipeline run summary ===")
    for r in results:
        print(f"  {r['episode']:<40} {r['status']:<12} {r['seconds'] if r['seconds'] is not None else '-':>8}s")
    failed = [r for r in results if r["status"] != "ok"]
    print(f"{len(results) - len(failed)}/{len(results)} succeeded. Outputs in {_dir(config.OUTPUT_DIR)}/")
    if failed:
        print("Failed runs keep their processing/<slug>/ scratch dir for debugging.")
    return 1 if failed else 0


def cmd_status(_args) -> int:
    for name in (config.INPUT_DIR, config.PROCESSING_DIR, config.OUTPUT_DIR, config.ARCHIVE_DIR):
        d = _dir(name)
        entries = [p.name for p in sorted(d.iterdir()) if not p.name.startswith(".")]
        print(f"{d.name + '/':<12} {len(entries):>3} item(s)" + (f" — {', '.join(entries[:5])}" if entries else ""))
    print(f"Ollama: {'reachable' if _ollama_up() else 'NOT reachable'} ({config.OLLAMA_URL})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcript Pipeline — folder-based transcript enrichment")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")

    p_process = sub.add_parser("process", help="process everything in input/")
    p_process.add_argument("--no-llm", action="store_true", help="deterministic stages only (no Ollama needed)")
    p_process.add_argument(
        "--model", default=config.DEFAULT_MODEL, help=f"Ollama model (default {config.DEFAULT_MODEL})"
    )
    p_process.add_argument(
        "--diarize", action="store_true", help="speaker diarization for media inputs (needs TRANSCRIPT_HF_TOKEN)"
    )
    p_process.set_defaults(func=cmd_process)

    p_status = sub.add_parser("status", help="show folder counts and Ollama reachability")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
    )
    if not args.command:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
