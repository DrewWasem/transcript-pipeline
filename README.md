# Transcript Pipeline

Standalone toolkit that turns documentary transcripts (or raw audio/video) into
structured, archive-ready metadata: entities, themes, quotes, timestamps, an
episode profile, and standards-compliant **PBCore 2.1 XML** for MAM ingestion.

Everything runs locally: speech-to-text via faster-whisper, enrichment via a
local Ollama model, deterministic regex/NER safety nets, and a measurable
gold-standard evaluation harness.

> **Full step-by-step guide:** open [`docs/guide.html`](docs/guide.html) in any browser —
> setup, folder workflow, all seven pipeline stages, outputs, config, evaluation, troubleshooting.

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Enrichment uses a local Ollama model:
#   https://ollama.com  →  ollama pull qwen2.5:14b && ollama serve

python run.py status
```

### First run in 30 seconds

Uses the bundled sample transcript; `--no-llm` needs no Ollama:

```bash
cp docs/samples/sample-documentary-transcript.txt input/
python run.py process --no-llm
open output/sample-documentary-transcript/   # report.md, pbcore.xml, enriched.json
```

Once Ollama is running, drop `--no-llm` to get full entity/theme/quote enrichment
(a full episode on `qwen2.5:14b` takes a while on laptop hardware — use
`--model qwen2.5:7b` or smaller for quick runs).

## Folder workflow

```
input/        ← drop .txt/.md transcripts or .mp3/.mp4/.wav/.m4a/.mov/.flac media here
processing/   ← per-episode scratch space (auto-cleaned on success, kept on failure)
output/       ← results, one folder per episode
archive/      ← consumed inputs, timestamped
```

```bash
python run.py process              # full pipeline (needs Ollama running)
python run.py process --no-llm     # deterministic stages only — no LLM required
python run.py process --model qwen2.5:7b --diarize
```

### Outputs per episode (`output/<slug>/`)

| File              | Contents                                                    |
|-------------------|-------------------------------------------------------------|
| `enriched.json`   | Entities (9 categories), themes, summaries, stats           |
| `profile.json`    | Assembled episode profile                                   |
| `pbcore.xml`      | PBCore 2.1 metadata document                                |
| `quotes.json`     | Attributed, quotability-scored quotes                       |
| `timestamps.json` | Chunk → time alignment (media inputs)                       |
| `report.md`       | Human-readable summary                                      |

## Pipeline stages

1. **Ingest** (`pipeline/audio_ingest.py`) — ffmpeg → faster-whisper STT, optional
   pyannote speaker diarization, graceful degradation when extras are missing.
2. **Preprocess** (`pipeline/text_preprocessor.py`) — credit/sponsor stripping,
   speaker-turn parsing, embedding-based topic segmentation with keyword fallback.
3. **Extract & enrich** (`pipeline/transcript_enricher.py`, `entity_extractor.py`,
   `ner_guided.py`) — segment-level LLM extraction with NER prescans, gap-fill,
   self-review, adversarial recovery, hallucination filtering
   (`quality_scorer.py`), and cross-chunk dedup.
4. **Quotes** (`pipeline/quote_extractor.py`) — regex + LLM passes across the full
   episode, speaker attribution, quotability scoring.
5. **Align** (`pipeline/timestamp_aligner.py`) — anchor-word fuzzy alignment of
   enriched chunks back to whisper word timings.
6. **Profile & export** (`pipeline/episode_profiler.py`, `pbcore_exporter.py`) —
   per-episode profile assembly and PBCore 2.1 XML generation.
7. **Cross-episode search** (`pipeline/topic_matcher.py`, `segment_embedder.py`) —
   match trending topics against an enriched episode library.

Authority linking (`wikidata_linker.py`, `authority_mapper.py`, `lcsh_mapper.py`)
adds Wikidata QIDs and Library of Congress headings with confidence-scored
disambiguation, on-disk caching, and rate limiting.

## Configuration

All tunables are environment variables (see `pipeline/config.py`):

| Variable              | Default                                    |
|-----------------------|--------------------------------------------|
| `TRANSCRIPT_OLLAMA_URL`     | `http://localhost:11434/api/generate`      |
| `TRANSCRIPT_MODEL`          | `qwen2.5:14b`                              |
| `TRANSCRIPT_GAPFILL_MODEL`  | `qwen2.5:7b`                               |
| `TRANSCRIPT_LLM_MAX_TOKENS` | `2048`                                     |
| `TRANSCRIPT_LLM_RETRIES`    | `2`                                        |
| `TRANSCRIPT_WHISPER_MODEL`  | `large-v3`                                 |
| `TRANSCRIPT_HF_TOKEN`       | *(unset — required only for diarization)*  |
| `TRANSCRIPT_INPUT_DIR` etc. | `input`, `processing`, `output`, `archive` |

## Testing & evaluation

```bash
pytest tests/ -q                      # unit + behavior suite
python eval/gold_compare_full.py      # gold-standard recall/precision scoring
```

`eval/README.md` documents the gold-file format — label episodes of your own
content and the scorer reports per-category recall/precision/F1 so extraction
changes are measured, not vibed. A sample transcript lives in `docs/samples/` to try the workflow
immediately.

**Accuracy status (honest framing):** the eval harness is included but young —
extraction heuristics were originally tuned against a single aerospace
documentary (one augmentation pass retains aerospace-specific regexes), with a
second real document (a 2016 congressional science hearing) shipping as a
worked example with regression tests. Generated PBCore is validated against
the official 2.1 XSD (vendored; requires `lxml`). Measure on your own labeled
episodes before trusting aggregate numbers.

## Scope notes

This project is deliberately self-contained: no database, no web UI, no
external services beyond Ollama and the optional Wikidata/Library-of-Congress
lookups. Corpus-level clustering/taxonomy generation is out of scope for v1.

## License

[Apache-2.0](LICENSE).
