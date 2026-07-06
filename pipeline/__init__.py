"""Transcript Pipeline — standalone transcript enrichment toolkit.

Stages: ingest (audio → transcript) → preprocess → LLM extraction/enrichment →
quote extraction → timestamp alignment → episode profile → PBCore XML export.

Folder workflow: drop transcripts or media into input/, run `python run.py process`,
collect results from output/<episode>/; consumed inputs move to archive/.
"""

__version__ = "1.0.0"
