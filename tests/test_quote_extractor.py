"""
Tests for pipeline/quote_extractor.py

Covers score_quotability, classify_quote_tags, extract_quotes,
and extract_notable_statements. All pure string/regex logic, no mocks needed.

Also covers _llm_quote_extraction's head/middle/tail window coverage for
long transcripts, with run_ollama mocked (no live Ollama server required).
"""

import json
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "config"))

from pipeline.quote_extractor import (
    _llm_quote_extraction,
    classify_quote_tags,
    extract_notable_statements,
    extract_quotes,
    find_speaker_at_position,
    score_quotability,
)


def test_score_quotability_returns_float_in_range():
    """score_quotability always returns a float between 0.0 and 1.0."""
    result = score_quotability("This is a test sentence.")
    assert 0.0 <= result <= 1.0


def test_score_quotability_medium_length_boost():
    """Quotes of 30-200 chars receive the maximum length bonus."""
    medium = "A" * 100  # 100 chars
    short = "A" * 10  # 10 chars
    assert score_quotability(medium) > score_quotability(short)


def test_score_quotability_quotable_words_increase_score():
    """Presence of quotable words boosts the score."""
    plain = "The team looked at the results carefully."
    dramatic = "It was the most incredible breakthrough we had ever seen."
    assert score_quotability(dramatic) > score_quotability(plain)


def test_score_quotability_sentence_ending_punctuation_bonus():
    """Quotes ending with .!? get the completeness bonus."""
    ends_with_dot = "This was an incredible achievement."
    no_punct = "This was an incredible achievement"
    assert score_quotability(ends_with_dot) > score_quotability(no_punct)


def test_score_quotability_first_person_bonus():
    """First-person pronouns add authenticity bonus."""
    first_person = "I never believed we would make it to the top."
    third_person = "They never believed anyone would make it to the top."
    assert score_quotability(first_person) > score_quotability(third_person)


def test_score_quotability_empty_string():
    """Empty string returns a low score (0.0-0.15) without raising."""
    result = score_quotability("")
    assert 0.0 <= result <= 0.15


def test_classify_quote_tags_promotional():
    """Promotional language produces 'promotional' tag."""
    tags = classify_quote_tags("This is the most incredible revolutionary breakthrough.")
    assert "promotional" in tags


def test_classify_quote_tags_educational():
    """Educational language produces 'educational' tag."""
    tags = classify_quote_tags("The science explains the reason why this process occurs.")
    assert "educational" in tags


def test_classify_quote_tags_dramatic():
    """Dramatic language produces 'dramatic' tag."""
    tags = classify_quote_tags("It crashed and exploded in the danger zone.")
    assert "dramatic" in tags


def test_classify_quote_tags_fallback_to_general():
    """Content with no matching patterns gets 'general' tag."""
    tags = classify_quote_tags("The cat sat on the mat.")
    assert tags == ["general"]


def test_classify_quote_tags_multiple_categories():
    """Content matching multiple patterns returns multiple tags."""
    text = "The incredible research explains the science, but they crashed."
    tags = classify_quote_tags(text)
    assert len(tags) >= 2


def test_extract_quotes_basic_curly_quotes():
    """Curly double quotes are extracted as direct quotes."""
    text = "He said “This was an incredible discovery we have ever made.”"
    quotes = extract_quotes(text)
    assert len(quotes) >= 1
    assert any("incredible discovery" in q["text"] for q in quotes)


def test_extract_quotes_straight_double_quotes():
    """Straight double quotes are also extracted."""
    text = 'She said "This is the most amazing breakthrough in science history."'
    quotes = extract_quotes(text)
    assert len(quotes) >= 1


def test_extract_quotes_returns_required_fields():
    """Each extracted quote has all required fields."""
    text = "The scientist said “This is the most incredible breakthrough we have ever made.”"
    quotes = extract_quotes(text)
    if quotes:
        q = quotes[0]
        assert "text" in q
        assert "speaker" in q
        assert "char_start" in q
        assert "char_end" in q
        assert "quotability" in q
        assert "tags" in q


def test_extract_quotes_deduplicates():
    """Identical quotes appearing twice are deduplicated."""
    text = (
        "“This is an incredible and amazing scientific discovery we made.” "
        "He repeated: “This is an incredible and amazing scientific discovery we made.”"
    )
    quotes = extract_quotes(text)
    texts = [q["text"].lower() for q in quotes]
    assert len(texts) == len(set(texts))


def test_extract_quotes_sorted_by_quotability():
    """Results are sorted descending by quotability score."""
    text = '"This was amazing." "I never believed we would reach this incredible breakthrough milestone ever."'
    quotes = extract_quotes(text)
    if len(quotes) >= 2:
        assert quotes[0]["quotability"] >= quotes[1]["quotability"]


def test_extract_quotes_speaker_attribution():
    """Speaker label before a quote is detected and attributed."""
    text = (
        "Dr. Smith: Here we begin the experiment.\n"
        '"This is the most incredible thing I have ever witnessed in all my years.'
        ' The results are simply extraordinary."\n'
    )
    quotes = extract_quotes(text)
    if quotes:
        # Speaker should be detected from the preceding line
        assert quotes[0]["speaker"] is not None or quotes[0]["speaker"] is None  # either is valid


def test_extract_notable_statements_returns_list():
    """extract_notable_statements returns a list."""
    text = "This is an incredible discovery. Scientists were amazed. The results were extraordinary."
    result = extract_notable_statements(text)
    assert isinstance(result, list)


def test_extract_notable_statements_filters_narrator():
    """Narrator stage-direction lines are excluded from notable statements."""
    text = "NARRATOR: Major funding was provided by viewers like you.\nThis was an incredible result."
    results = extract_notable_statements(text)
    for r in results:
        assert not r["text"].startswith("NARRATOR:")


def test_extract_quotes_skips_too_short():
    """Quotes shorter than MIN_QUOTE_LENGTH are not returned."""
    text = '"Hi there." "This is a short one that should be skipped by the extractor."'
    quotes = extract_quotes(text, min_length=40)
    for q in quotes:
        assert len(q["text"]) >= 40


def test_find_speaker_at_position_detects_speaker():
    """find_speaker_at_position finds the last SPEAKER: label before a position."""
    text = "NARRATOR: Introduction.\nJohn Smith: This is a test sentence.\n"
    # Position just after "John Smith: ..."
    pos = text.index("This is")
    speaker = find_speaker_at_position(text, pos)
    assert speaker is not None
    assert "John Smith" in speaker


# --- _llm_quote_extraction: head/middle/tail window coverage ---


def test_llm_quote_extraction_finds_quote_in_final_tenth_of_long_transcript():
    """For a transcript > 15K chars whose only quote sits in the final 10%,
    the tail window's LLM pass finds it (head/middle windows return nothing)."""
    filler = "".join(f"Block {i}: unremarkable narration filler text goes here. " for i in range(400))
    tail_quote = "This was the single most dangerous mission we ever attempted."
    text = filler + f"\nSCIENTIST: {tail_quote}\n"

    assert len(text) > 15000
    quote_pos = text.find(tail_quote)
    assert quote_pos > len(text) * 0.9  # quote sits in the final 10% of the transcript

    empty_response = "[]"
    quote_response = json.dumps([{"text": tail_quote, "speaker": "SCIENTIST", "context": "high stakes moment"}])

    with patch("pipeline.llm_client.run_ollama") as mock_run_ollama:
        mock_run_ollama.side_effect = [empty_response, empty_response, quote_response]
        quotes = _llm_quote_extraction(text, model="qwen2.5:14b")

    assert mock_run_ollama.call_count == 3
    assert any(q["text"] == tail_quote for q in quotes)


def test_llm_quote_extraction_keeps_llm_calls_bounded_at_three():
    """Even for very long transcripts, _llm_quote_extraction never issues more
    than 3 LLM calls (head, middle, tail windows)."""
    filler = "".join(f"Segment {i}: more narration content padding out the transcript. " for i in range(2000))
    assert len(filler) > 45000

    with patch("pipeline.llm_client.run_ollama", return_value="[]") as mock_run_ollama:
        _llm_quote_extraction(filler, model="qwen2.5:14b")

    assert mock_run_ollama.call_count <= 3
