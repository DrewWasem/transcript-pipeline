"""LLM client for transcript enrichment — wraps Ollama HTTP API."""

import json as _json
import logging
import time
import urllib.error
import urllib.request

from pipeline.config import (
    DEFAULT_MODEL,
    GAPFILL_MODEL,
    LLM_BACKOFF_BASE_SECONDS,
    LLM_MAX_TOKENS,
    LLM_RETRIES,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_URL,
)

logger = logging.getLogger("transcript_enricher.llm_client")

# DEFAULT_MODEL and GAPFILL_MODEL are single-sourced from pipeline.config and
# re-exported here (via the import above and __all__ below) so existing
# callers can keep doing:
#   from pipeline.llm_client import DEFAULT_MODEL, GAPFILL_MODEL, GAPFILL_CATEGORIES, run_ollama
__all__ = ["DEFAULT_MODEL", "GAPFILL_MODEL", "GAPFILL_CATEGORIES", "run_ollama"]

# Categories where 7b gap-fill adds value (benchmark: +6-30pp recall)
GAPFILL_CATEGORIES = [
    "technology",
    "locations",
    "themes",
    "events_and_milestones",
    "statistics_and_measurements",
    "scientific_concepts",
]
DEFAULT_MAX_CHUNK = 4000
DEFAULT_MAX_EXTRACT_CHARS = 60000


def run_ollama(model: str, prompt: str, timeout: int = LLM_TIMEOUT_SECONDS) -> str:
    """Run a prompt through ollama and return the response text.

    Uses the HTTP streaming API with /api/generate for reliable context-size
    control (num_ctx=8192). Streaming prevents socket timeouts on long
    generations.

    Retries up to LLM_RETRIES times with exponential backoff
    (LLM_BACKOFF_BASE_SECONDS * 2**attempt) on connection errors and
    timeouts. A successful HTTP response is never retried.
    """
    payload = _json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "num_ctx": 8192,
                "temperature": 0.0,
                "num_predict": LLM_MAX_TOKENS,
            },
        }
    ).encode()

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    last_error: Exception = RuntimeError("ollama call failed")
    for attempt in range(LLM_RETRIES + 1):
        try:
            resp = urllib.request.urlopen(req, timeout=max(timeout, 120))
        except urllib.error.URLError as e:
            last_error = RuntimeError(f"Cannot reach ollama at {OLLAMA_URL}. Is it running? {e}")
        else:
            try:
                return _consume_stream(resp, timeout)
            except TimeoutError as e:
                last_error = RuntimeError(str(e))

        if attempt < LLM_RETRIES:
            backoff = LLM_BACKOFF_BASE_SECONDS * (2**attempt)
            logger.warning(
                "ollama call failed (attempt %d/%d), retrying in %.1fs: %s",
                attempt + 1,
                LLM_RETRIES + 1,
                backoff,
                last_error,
            )
            time.sleep(backoff)

    raise last_error


def _consume_stream(resp, timeout: int) -> str:
    """Accumulate streamed NDJSON tokens with a wall-clock timeout.

    Raises TimeoutError if the total elapsed time exceeds `timeout` seconds.
    `resp` is always closed, on both the success and error paths.
    """
    start = time.time()
    chunks = []
    try:
        for line in resp:
            if time.time() - start > timeout:
                raise TimeoutError(f"ollama timed out after {timeout}s.")
            line = line.strip()
            if not line:
                continue
            obj = _json.loads(line)
            chunks.append(obj.get("response", ""))
            if obj.get("done"):
                break
    finally:
        resp.close()

    return "".join(chunks).strip()
