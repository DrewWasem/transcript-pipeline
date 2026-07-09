# Worked example — U.S. House hearing on Astronomy, Astrophysics & Astrobiology

A complete, reproducible run of the pipeline on a real public document.

## Source & rights

- **Document:** "Astronomy, Astrophysics, and Astrobiology" — joint hearing of the
  Subcommittee on Space and Subcommittee on Research & Technology, House Committee
  on Science, Space, and Technology, 114th Congress, **July 12, 2016**.
- **Retrieved from:** <https://www.govinfo.gov/content/pkg/CHRG-114hhrg20916/html/CHRG-114hhrg20916.htm> (2026-07-09)
- **Rights:** Official work of the United States Government — **public domain**
  (17 U.S.C. § 105). The bundled copy (`docs/samples/house-hearing-astrobiology-2016.txt`)
  is the verbatim GPO text with only the HTML wrapper removed.
- Witnesses include the Director of NASA's Astrophysics Division and academic
  astronomers — dense real-world science content (exoplanets, JWST, WFIRST,
  the search for biosignatures).

## Reproduce

```bash
cp docs/samples/house-hearing-astrobiology-2016.txt input/

python run.py process --no-llm                  # deterministic stages, ~16s
python run.py process --model qwen2.5:7b        # full enrichment (local Ollama)
```

## What's here

| Folder     | Produced by                    | Notes                                        |
|------------|--------------------------------|----------------------------------------------|
| `no-llm/`  | `--no-llm` run (16.4s)         | 39 topic segments, quotes, profile, PBCore    |
| `enriched/`| full run on `qwen2.5:7b`       | 9-category entities, themes, LLM quote pass   |

The regression test `tests/test_public_hearing_sample.py` runs the deterministic
stages against this document on every test run — real content, no network, no LLM.
