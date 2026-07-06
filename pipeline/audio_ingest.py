#!/usr/bin/env python3
"""
Audio Ingest Worker — Transcribe audio/video files to transcript + Whisper JSON.

Produces two output files per input:
    {slug}.txt          — Transcript in "SPEAKER: text" format (enricher-compatible)
    {slug}.whisper.json — Word-level timestamps in Whisper segment format

The .txt output is consumed by transcript_enricher.py unchanged.
The .whisper.json is consumed by timestamp_aligner.py in Phase 2.

Usage:
    python -m pipeline.audio_ingest --input episode.mp4 --output-dir ./outputs/
    python -m pipeline.audio_ingest --input episode.mp3 --output-dir ./out/ --model large-v3
    python -m pipeline.audio_ingest --input episode.wav --output-dir ./out/ --diarize --hf-token TOKEN

Supported input formats:
    Audio:  .mp3, .wav, .flac, .m4a, .ogg, .opus
    Video:  .mp4, .mkv, .mov, .avi, .webm

Requirements:
    pip install faster-whisper>=1.0.0
    System: ffmpeg (for video audio extraction and format conversion)

Optional (diarization):
    pip install pyannote.audio>=3.1
    HuggingFace token with access to pyannote/speaker-diarization-3.1
"""

import argparse
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger("audio_ingest")

# Supported input extensions
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
ALL_INPUT_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

# Default faster-whisper model. large-v3 gives best accuracy on documentary speech.
DEFAULT_WHISPER_MODEL = "large-v3"
DEFAULT_LANGUAGE = "en"

# Speaker label format matching enricher's _split_speaker_turns() regex:
#   r'^([A-Z][A-Z\s.\'-]+):(.*)$'
# Labels must be ALL-CAPS to match. Generic labels when diarization is absent.
NARRATOR_LABEL = "NARRATOR"
SPEAKER_LABEL_TEMPLATE = "SPEAKER_{n}"  # SPEAKER_1, SPEAKER_2, ...


def _check_ffmpeg() -> None:
    """Raise RuntimeError with install instructions if ffmpeg is not on PATH."""
    install_hint = (
        "ffmpeg not found on PATH. Install with:\n"
        "  macOS:  brew install ffmpeg\n"
        "  Ubuntu: sudo apt install ffmpeg\n"
        "  AWS:    sudo yum install ffmpeg  (or use Amazon Linux extras)"
    )
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(install_hint)
    if result.returncode != 0:
        raise RuntimeError(install_hint)


def _probe_media_metadata(input_path: Path) -> dict:
    """Extract technical metadata from a media file using ffprobe.

    Returns a dict with: duration_seconds, codec, bitrate, sample_rate,
    channels, file_size_bytes, and for video: width, height, frame_rate.
    Returns partial dict on failure (never raises).
    """
    result = {"file_size_bytes": input_path.stat().st_size}
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(input_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            logger.warning("ffprobe failed for %s", input_path.name)
            return result

        probe = json.loads(proc.stdout)
        fmt = probe.get("format", {})
        result["duration_seconds"] = round(float(fmt.get("duration", 0)), 2)
        result["bitrate"] = int(fmt.get("bit_rate", 0)) if fmt.get("bit_rate") else None
        result["format_name"] = fmt.get("format_long_name")

        for stream in probe.get("streams", []):
            if stream.get("codec_type") == "audio" and "audio_codec" not in result:
                result["audio_codec"] = stream.get("codec_name")
                result["sample_rate"] = int(stream["sample_rate"]) if stream.get("sample_rate") else None
                result["channels"] = stream.get("channels")
            elif stream.get("codec_type") == "video" and "video_codec" not in result:
                result["video_codec"] = stream.get("codec_name")
                result["width"] = stream.get("width")
                result["height"] = stream.get("height")
                # Parse frame rate from r_frame_rate "30000/1001"
                fr = stream.get("r_frame_rate", "")
                if "/" in fr:
                    num, den = fr.split("/")
                    if int(den) > 0:
                        result["frame_rate"] = round(int(num) / int(den), 2)

    except Exception as e:
        logger.warning("ffprobe metadata extraction failed: %s", e)

    return result


def _extract_audio(input_path: Path, tmp_dir: str) -> Path:
    """Extract or convert input to 16kHz mono WAV for faster-whisper.

    For .wav files already at 16kHz mono, returns a copy to ensure the
    temp path exists consistently. For all other formats, uses ffmpeg.

    Returns path to the WAV file inside tmp_dir.
    """
    out_wav = Path(tmp_dir) / (input_path.stem + "_16k.wav")
    cmd = [
        "ffmpeg",
        "-y",  # Overwrite without prompting
        "-i",
        str(input_path),  # Input file
        "-ac",
        "1",  # Mono
        "-ar",
        "16000",  # 16kHz sample rate
        "-vn",  # No video
        str(out_wav),
    ]
    logger.debug("ffmpeg command: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {input_path.name}:\n{result.stderr[-500:]}")
    logger.info("Extracted audio to %s (%.1f MB)", out_wav.name, out_wav.stat().st_size / 1024 / 1024)
    return out_wav


# Module-level cache: avoids reloading (up to ~3GB) Whisper model weights per
# file in batch runs. Keyed by the resolved (model_name, device, compute_type).
_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


def _get_whisper_model(model_name: str, device: str, compute_type: str):
    """Lazy-load and cache a WhisperModel instance, mirroring text_preprocessor.py's singleton pattern."""
    cache_key = (model_name, device, compute_type)
    if cache_key not in _WHISPER_MODEL_CACHE:
        from faster_whisper import WhisperModel

        logger.info("Loading Whisper model '%s' on %s (%s)", model_name, device, compute_type)
        _WHISPER_MODEL_CACHE[cache_key] = WhisperModel(model_name, device=device, compute_type=compute_type)
    return _WHISPER_MODEL_CACHE[cache_key]


def _transcribe_with_whisper(
    wav_path: Path,
    model_name: str = DEFAULT_WHISPER_MODEL,
    language: str = DEFAULT_LANGUAGE,
    device: str = "auto",
    compute_type: str = "auto",
) -> tuple[list[dict], str, str]:
    """Run faster-whisper transcription with word-level timestamps.

    Args:
        wav_path:     Path to 16kHz mono WAV.
        model_name:   faster-whisper model size (tiny, base, small, medium, large-v3).
        language:     ISO language code (e.g. "en"). None = auto-detect.
        device:       "cpu", "cuda", or "auto" (auto-selects GPU if available).
        compute_type: "int8", "float16", or "auto" (int8 on CPU, float16 on GPU).

    Returns:
        (segments, full_text, detected_language) where segments match the
        Whisper JSON format:
        [
            {
                "start": 0.0, "end": 5.2, "text": "Welcome to the program",
                "words": [{"start": 0.0, "end": 0.4, "word": "Welcome"}, ...]
            },
            ...
        ]
        detected_language is the ISO code faster-whisper actually detected
        (info.language), which may differ from the requested `language`.
    """
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        raise ImportError("faster-whisper not installed. Run: pip install faster-whisper>=1.0.0")

    # Auto-select device and precision
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    model = _get_whisper_model(model_name, device, compute_type)

    logger.info("Transcribing %s ...", wav_path.name)
    segments_iter, info = model.transcribe(
        str(wav_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,  # Skip silence — speeds up transcription
        vad_parameters={"min_silence_duration_ms": 500},
    )

    logger.info(
        "Detected language '%s' (probability %.2f), duration %.1fs",
        info.language,
        info.language_probability,
        info.duration,
    )

    segments = []
    text_parts = []
    for seg in segments_iter:
        words = []
        for w in seg.words or []:
            words.append(
                {
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "word": w.word,
                }
            )
        segments.append(
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "words": words,
            }
        )
        text_parts.append(seg.text.strip())

    full_text = " ".join(text_parts)
    logger.info("Transcribed %d segments, %d chars", len(segments), len(full_text))
    return segments, full_text, info.language


def _segments_to_transcript_txt(
    segments: list[dict],
    speaker_map: dict[tuple[float, float], str] | None = None,
) -> str:
    """Convert Whisper segments to SPEAKER: text transcript format.

    The enricher's _split_speaker_turns() uses the regex:
        r'^([A-Z][A-Z\\s.\\'\\-]+):(.*)$'
    so speaker labels MUST be all-caps.

    Args:
        segments:    Whisper segments with start/end/text.
        speaker_map: Optional dict mapping (start_sec, end_sec) spans
                     to speaker label strings (e.g. "SPEAKER_1").
                     If None, all segments are labeled as NARRATOR.

    Returns:
        Multi-line string in "SPEAKER_LABEL: text\\n" format.
    """
    lines = []
    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue

        if speaker_map:
            label = _find_speaker_for_segment(seg["start"], seg["end"], speaker_map)
        else:
            label = NARRATOR_LABEL

        lines.append(f"{label}: {text}")

    return "\n".join(lines)


def _find_speaker_for_segment(
    start: float,
    end: float,
    speaker_map: dict[tuple[float, float], str],
) -> str:
    """Find the dominant speaker label for a Whisper segment via overlap.

    speaker_map keys are (diarization_start, diarization_end) tuples.
    Returns the speaker label with maximum overlap with [start, end].
    Falls back to NARRATOR_LABEL if no overlap found.
    """
    best_label = NARRATOR_LABEL
    best_overlap = 0.0
    for (d_start, d_end), label in speaker_map.items():
        overlap = max(0.0, min(end, d_end) - max(start, d_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label
    return best_label


def save_outputs(
    slug: str,
    output_dir: Path,
    segments: list[dict],
    transcript_txt: str,
    technical_metadata: dict | None = None,
) -> tuple[Path, Path]:
    """Write .txt transcript and .whisper.json sidecar to output_dir.

    Returns (txt_path, whisper_json_path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / f"{slug}.txt"
    whisper_path = output_dir / f"{slug}.whisper.json"

    txt_path.write_text(transcript_txt, encoding="utf-8")
    logger.info("Wrote transcript: %s (%d chars)", txt_path.name, len(transcript_txt))

    whisper_data = {"segments": segments}
    if technical_metadata:
        whisper_data["technical_metadata"] = technical_metadata
    with open(whisper_path, "w", encoding="utf-8") as f:
        json.dump(whisper_data, f, indent=2, ensure_ascii=False)
    logger.info("Wrote Whisper JSON: %s (%d segments)", whisper_path.name, len(segments))

    return txt_path, whisper_path


def ingest_audio_file(
    input_path: Path,
    output_dir: Path,
    model: str = DEFAULT_WHISPER_MODEL,
    language: str = DEFAULT_LANGUAGE,
    diarize: bool = False,
    hf_token: str | None = None,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict:
    """Transcribe an audio/video file and write outputs to output_dir.

    Args:
        input_path:    Path to audio or video file.
        output_dir:    Directory to write {slug}.txt and {slug}.whisper.json.
        model:         faster-whisper model name.
        language:      ISO language code.
        diarize:       If True, run speaker diarization (requires pyannote.audio).
        hf_token:      HuggingFace token for pyannote model access.
        num_speakers:  Exact number of speakers (hint for diarization).
        min_speakers:  Minimum number of speakers (hint).
        max_speakers:  Maximum number of speakers (hint).

    Returns:
        Dict with keys: slug, txt_path, whisper_json_path, segment_count,
        transcript_chars, language_detected, diarized.
    """
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()
    if suffix not in ALL_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {suffix}. Supported: {sorted(ALL_INPUT_EXTENSIONS)}")

    _check_ffmpeg()
    slug = input_path.stem

    # Step 0: Probe technical metadata before any conversion
    technical_metadata = _probe_media_metadata(input_path)

    with tempfile.TemporaryDirectory(prefix="audio_ingest_") as tmp_dir:
        # Step 1: Extract/convert to 16kHz WAV
        wav_path = _extract_audio(input_path, tmp_dir)

        # Step 2: Transcribe with faster-whisper
        segments, full_text, detected_language = _transcribe_with_whisper(wav_path, model_name=model, language=language)

        # Step 3: Speaker diarization
        speaker_map = None
        if diarize:
            speaker_map = _run_diarization(
                wav_path,
                hf_token=hf_token,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )

        # Step 4: Format transcript text
        transcript_txt = _segments_to_transcript_txt(segments, speaker_map)

        # Step 5: Write outputs
        txt_path, whisper_path = save_outputs(slug, output_dir, segments, transcript_txt, technical_metadata)

    return {
        "slug": slug,
        "txt_path": str(txt_path),
        "whisper_json_path": str(whisper_path),
        "segment_count": len(segments),
        "transcript_chars": len(transcript_txt),
        "language_detected": detected_language or language,
        "diarized": diarize and speaker_map is not None,
        "technical_metadata": technical_metadata,
    }


# Module-level cache: avoids reloading the (multi-GB) pyannote diarization
# pipeline per file in batch runs. Keyed by (model_id, token).
_DIARIZATION_MODEL_ID = "pyannote/speaker-diarization-3.1"
_DIARIZATION_PIPELINE_CACHE: dict[tuple[str, str], object] = {}


def _get_diarization_pipeline(model_id: str, token: str):
    """Lazy-load and cache a pyannote diarization pipeline, mirroring text_preprocessor.py's singleton pattern."""
    cache_key = (model_id, token)
    if cache_key not in _DIARIZATION_PIPELINE_CACHE:
        from pyannote.audio import Pipeline as PyannotePipeline

        logger.info("Loading %s pipeline...", model_id)
        _DIARIZATION_PIPELINE_CACHE[cache_key] = PyannotePipeline.from_pretrained(
            model_id,
            use_auth_token=token,
        )
    return _DIARIZATION_PIPELINE_CACHE[cache_key]


def _run_diarization(
    wav_path: Path,
    hf_token: str | None = None,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict[tuple[float, float], str] | None:
    """Run pyannote.audio speaker diarization on a WAV file.

    Identifies speaker segments and returns a mapping of
    (start_sec, end_sec) -> "SPEAKER_N" label for use by
    _find_speaker_for_segment().

    Args:
        wav_path:      Path to 16kHz mono WAV.
        hf_token:      HuggingFace token. Required for pyannote model access.
        num_speakers:  Exact number of speakers (hint for accuracy).
        min_speakers:  Minimum number of speakers (hint).
        max_speakers:  Maximum number of speakers (hint).

    Returns:
        Dict mapping (start, end) float tuples to uppercase speaker labels
        like "SPEAKER_1", "SPEAKER_2", etc. Returns None if pyannote is
        unavailable or diarization fails (caller falls back to NARRATOR).
    """
    try:
        import pyannote.audio  # noqa: F401
    except ImportError:
        logger.warning(
            "pyannote.audio not installed. Falling back to NARRATOR labels. "
            "Install with: pip install pyannote.audio>=3.1"
        )
        return None

    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        logger.warning(
            "No HuggingFace token provided for pyannote diarization. "
            "Set HF_TOKEN env var or pass --hf-token. "
            "Falling back to NARRATOR labels."
        )
        return None

    try:
        pipeline = _get_diarization_pipeline(_DIARIZATION_MODEL_ID, token)

        logger.info("Running diarization on %s ...", wav_path.name)
        diarization_kwargs: dict = {}
        if num_speakers is not None:
            diarization_kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            diarization_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            diarization_kwargs["max_speakers"] = max_speakers

        diarization = pipeline(str(wav_path), **diarization_kwargs)

        # Build speaker_map: (start, end) -> "SPEAKER_N"
        # pyannote labels are like "SPEAKER_00", "SPEAKER_01". Normalize to
        # 1-indexed ALL-CAPS labels compatible with enricher regex.
        raw_labels = sorted({speaker for turn, _, speaker in diarization.itertracks(yield_label=True)})
        label_map = {raw: SPEAKER_LABEL_TEMPLATE.format(n=i + 1) for i, raw in enumerate(raw_labels)}

        speaker_map: dict[tuple[float, float], str] = {}
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            key = (round(turn.start, 3), round(turn.end, 3))
            speaker_map[key] = label_map[speaker]

        n_speakers = len(raw_labels)
        n_turns = len(speaker_map)
        logger.info("Diarization complete: %d speakers, %d turns", n_speakers, n_turns)
        return speaker_map

    except Exception as e:
        logger.warning("Diarization failed: %s. Falling back to NARRATOR labels.", e)
        return None


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio/video files to .txt + .whisper.json")
    parser.add_argument("--input", required=True, help="Path to audio or video file")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--model", default=DEFAULT_WHISPER_MODEL, help=f"faster-whisper model (default: {DEFAULT_WHISPER_MODEL})"
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help=f'ISO language code, or "auto" for Whisper auto-detect (default: {DEFAULT_LANGUAGE})',
    )
    parser.add_argument(
        "--diarize", action="store_true", help="Run speaker diarization (requires pyannote.audio + HF token)"
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="HuggingFace token for pyannote model (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--num-speakers", type=int, default=None, help="Exact number of speakers (hint for diarization accuracy)"
    )
    parser.add_argument("--min-speakers", type=int, default=None, help="Minimum number of speakers (hint)")
    parser.add_argument("--max-speakers", type=int, default=None, help="Maximum number of speakers (hint)")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    language = None if args.language == "auto" else args.language

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    result = ingest_audio_file(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        model=args.model,
        language=language,
        diarize=args.diarize,
        hf_token=args.hf_token,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
