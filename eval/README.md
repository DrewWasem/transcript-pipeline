# Evaluation harness

`gold_compare_full.py` scores pipeline extraction output against a hand-labeled
gold-standard episode: per-category **recall / precision / F1** with fuzzy
matching (sequence similarity + word-overlap + alias resolution), so extraction
changes are measured rather than eyeballed.

No gold dataset ships with the repo — label your own content:

## Gold file format (`eval/gold_standard/<episode>-gold.json`)

```json
{
  "episode": "my-episode-slug",
  "entities": {
    "people":                      [{"name": "Dr. Ada Example", "aliases": ["Ada Example"]}],
    "organizations":               [{"name": "Example Institute"}],
    "locations":                   [{"name": "Southern Ocean"}],
    "technology":                  [{"name": "Autonomous Glider"}],
    "scientific_concepts":         [{"name": "Thermohaline Circulation"}],
    "events_and_milestones":       [{"name": "2021 — Benthic Array deployed"}],
    "dates_and_time_periods":      [{"name": "2019"}],
    "statistics_and_measurements": [{"name": "twenty million cubic meters per second"}],
    "themes":                      [{"name": "Climate Feedback Loops"}]
  }
}
```

Labeling rules that keep scores honest:

1. Label only what is **stated in the transcript** — no outside knowledge.
2. Add `aliases` for every surface form that should count as a match.
3. Exclude sponsor/funder names — the pipeline strips those deliberately.
4. Aim for ≥ 2 labeled episodes from different subject areas before trusting
   aggregate numbers; a single-episode gold set overfits quickly.

## Run

```bash
python eval/gold_compare_full.py \
    --gold eval/gold_standard/my-episode-gold.json \
    --enriched output/my-episode-slug/enriched.json
```
