"""
Tests for pipeline/llm_client.py

Covers run_ollama with mocked urllib.request.urlopen.
Tests successful streaming, timeout handling, connection errors, and retries.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

import json
from unittest.mock import MagicMock, patch

import pytest

from pipeline import config
from pipeline.llm_client import run_ollama


def _make_stream_response(tokens, done_at_last=True):
    """Build a mock HTTP response that yields NDJSON streaming lines.

    tokens: list of response strings to stream
    """
    lines = []
    for i, token in enumerate(tokens):
        is_done = done_at_last and (i == len(tokens) - 1)
        obj = {"response": token, "done": is_done}
        lines.append(json.dumps(obj).encode() + b"\n")

    mock_resp = MagicMock()
    mock_resp.__iter__ = MagicMock(return_value=iter(lines))
    mock_resp.close = MagicMock()
    return mock_resp


def test_run_ollama_concatenates_tokens():
    """run_ollama joins all streamed response tokens into one string."""
    mock_resp = _make_stream_response(["Hello", " ", "world"])

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = run_ollama("qwen2.5:7b", "Say hello", timeout=30)

    assert result == "Hello world"


def test_run_ollama_strips_whitespace():
    """Leading/trailing whitespace in the combined response is stripped."""
    mock_resp = _make_stream_response(["  result  "])

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = run_ollama("qwen2.5:7b", "prompt", timeout=30)

    assert result == "result"


def test_run_ollama_stops_at_done_flag():
    """Streaming stops when done=True is received, ignoring subsequent lines."""
    # First line sets done=True; second line should not be consumed
    lines = [
        json.dumps({"response": "first", "done": True}).encode() + b"\n",
        json.dumps({"response": "second", "done": False}).encode() + b"\n",
    ]
    mock_resp = MagicMock()
    mock_resp.__iter__ = MagicMock(return_value=iter(lines))
    mock_resp.close = MagicMock()

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = run_ollama("qwen2.5:7b", "prompt", timeout=30)

    assert result == "first"
    assert "second" not in result


def test_run_ollama_raises_on_connection_error():
    """URLError from urlopen is wrapped in RuntimeError (retries disabled here;
    retry behavior itself is covered by the dedicated retry tests below)."""
    import urllib.error

    with patch("pipeline.llm_client.LLM_RETRIES", 0):
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("Connection refused"),
        ):
            with pytest.raises(RuntimeError, match="ollama"):
                run_ollama("qwen2.5:7b", "prompt", timeout=30)


def test_run_ollama_close_called_on_success():
    """resp.close() is always called after successful streaming."""
    mock_resp = _make_stream_response(["answer"])

    with patch("urllib.request.urlopen", return_value=mock_resp):
        run_ollama("qwen2.5:7b", "prompt", timeout=30)

    mock_resp.close.assert_called()


def test_run_ollama_close_called_on_error():
    """resp.close() is called even when a RuntimeError is raised for timeout
    (retries disabled here; retry behavior itself is covered by the dedicated
    retry tests below)."""
    # Simulate timeout by making iteration slow — instead mock time.time
    lines = [json.dumps({"response": "tok", "done": False}).encode() + b"\n"]
    mock_resp = MagicMock()
    mock_resp.__iter__ = MagicMock(return_value=iter(lines))
    mock_resp.close = MagicMock()

    # Simulate time exceeding timeout
    import time

    call_count = 0
    original_time = time.time

    def fake_time():
        nonlocal call_count
        call_count += 1
        # After the first call (start), return a value far in the future
        if call_count <= 1:
            return 0.0
        return 999999.0

    with patch("pipeline.llm_client.LLM_RETRIES", 0):
        with patch("urllib.request.urlopen", return_value=mock_resp):
            with patch("pipeline.llm_client.time") as mock_time:
                mock_time.time.side_effect = fake_time
                with pytest.raises(RuntimeError, match="timed out"):
                    run_ollama("qwen2.5:7b", "prompt", timeout=5)

    mock_resp.close.assert_called()


def test_run_ollama_empty_response_lines_skipped():
    """Empty lines in the stream are silently skipped."""
    lines = [
        b"\n",
        b"   \n",
        json.dumps({"response": "content", "done": True}).encode() + b"\n",
    ]
    mock_resp = MagicMock()
    mock_resp.__iter__ = MagicMock(return_value=iter(lines))
    mock_resp.close = MagicMock()

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = run_ollama("qwen2.5:7b", "prompt", timeout=30)

    assert result == "content"


def test_run_ollama_missing_response_key_handled():
    """Lines with no 'response' key contribute empty string to result."""
    lines = [
        json.dumps({"done": False}).encode() + b"\n",
        json.dumps({"response": "ok", "done": True}).encode() + b"\n",
    ]
    mock_resp = MagicMock()
    mock_resp.__iter__ = MagicMock(return_value=iter(lines))
    mock_resp.close = MagicMock()

    with patch("urllib.request.urlopen", return_value=mock_resp):
        result = run_ollama("qwen2.5:7b", "prompt", timeout=30)

    assert result == "ok"


def test_run_ollama_payload_includes_num_predict():
    """The Ollama request payload sets num_predict from config.LLM_MAX_TOKENS
    (review finding: no output cap anywhere = runaway-output risk)."""
    mock_resp = _make_stream_response(["ok"])

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        run_ollama("qwen2.5:7b", "prompt", timeout=30)

    sent_request = mock_urlopen.call_args[0][0]
    sent_payload = json.loads(sent_request.data)
    assert sent_payload["options"]["num_predict"] == config.LLM_MAX_TOKENS
    # Unchanged review-exempt settings stay exactly as they were.
    assert sent_payload["options"]["temperature"] == 0.0
    assert sent_payload["options"]["num_ctx"] == 8192


def test_run_ollama_retries_after_connection_error_then_succeeds():
    """A connection error on the first attempt is retried; the retry's
    success is returned, and the backoff sleep is invoked exactly once."""
    import urllib.error

    mock_resp = _make_stream_response(["recovered"])

    with patch(
        "urllib.request.urlopen",
        side_effect=[urllib.error.URLError("Connection refused"), mock_resp],
    ):
        with patch("pipeline.llm_client.time.sleep") as mock_sleep:
            result = run_ollama("qwen2.5:7b", "prompt", timeout=30)

    assert result == "recovered"
    mock_sleep.assert_called_once()


def test_run_ollama_raises_after_retries_exhausted():
    """A persistent connection error raises the existing RuntimeError only
    after LLM_RETRIES retries (with exponential backoff) are exhausted."""
    import urllib.error

    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        with patch("pipeline.llm_client.time.sleep") as mock_sleep:
            with pytest.raises(RuntimeError, match="ollama"):
                run_ollama("qwen2.5:7b", "prompt", timeout=30)

    assert mock_sleep.call_count == config.LLM_RETRIES
    expected_calls = [((config.LLM_BACKOFF_BASE_SECONDS * (2**attempt),),) for attempt in range(config.LLM_RETRIES)]
    actual_calls = [(c.args,) for c in mock_sleep.call_args_list]
    assert actual_calls == expected_calls
