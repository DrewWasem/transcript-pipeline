"""Central configuration — every tunable reads from TRANSCRIPT_* environment variables.

Override any value by exporting the variable before running, e.g.:
    export TRANSCRIPT_MODEL="qwen2.5:7b"
    export TRANSCRIPT_OLLAMA_URL="http://gpu-box:11434/api/generate"
"""

import os

# --- LLM (Ollama) ---
OLLAMA_URL = os.environ.get("TRANSCRIPT_OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_MODEL = os.environ.get("TRANSCRIPT_MODEL", "qwen2.5:14b")
GAPFILL_MODEL = os.environ.get("TRANSCRIPT_GAPFILL_MODEL", "qwen2.5:7b")
LLM_TIMEOUT_SECONDS = int(os.environ.get("TRANSCRIPT_LLM_TIMEOUT", "180"))
# Hard output cap per call (Ollama num_predict). Unbounded output = runaway cost.
LLM_MAX_TOKENS = int(os.environ.get("TRANSCRIPT_LLM_MAX_TOKENS", "2048"))
# Retries on connection failure / timeout, with exponential backoff.
LLM_RETRIES = int(os.environ.get("TRANSCRIPT_LLM_RETRIES", "2"))
LLM_BACKOFF_BASE_SECONDS = float(os.environ.get("TRANSCRIPT_LLM_BACKOFF_BASE", "2.0"))

# --- Embeddings ---
EMBEDDING_MODEL = os.environ.get("TRANSCRIPT_EMBEDDING_MODEL", "nomic-ai/nomic-embed-text-v1.5")

# --- Audio ingest ---
WHISPER_MODEL = os.environ.get("TRANSCRIPT_WHISPER_MODEL", "large-v3")
HF_TOKEN = os.environ.get("TRANSCRIPT_HF_TOKEN", "")  # pyannote diarization (optional)

# --- Folder workflow (relative to project root unless absolute) ---
INPUT_DIR = os.environ.get("TRANSCRIPT_INPUT_DIR", "input")
PROCESSING_DIR = os.environ.get("TRANSCRIPT_PROCESSING_DIR", "processing")
OUTPUT_DIR = os.environ.get("TRANSCRIPT_OUTPUT_DIR", "output")
ARCHIVE_DIR = os.environ.get("TRANSCRIPT_ARCHIVE_DIR", "archive")
