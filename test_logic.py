#Unit Tests
import pytest
from unittest.mock import MagicMock
from logic import TextAnalyzer

@pytest.fixture
def analyzer():
    return TextAnalyzer()

#Test 1. Checks if system accepts valid text.
def test_valid_text(analyzer):
    assert analyzer.validate_text("This is a valid sentence.") is True

#Test 2. Check if the system rejects empty input.
def test_empty_text(analyzer):
    with pytest.raises(ValueError):
        analyzer.validate_text("")

#Test 3. Checks if the system rejects text containing only spaces.
def test_whitespace_text(analyzer):
    with pytest.raises(ValueError):
        analyzer.validate_text("     ")

#Test 4. Checks if the system rejects input that isnt a string.
def test_non_string_input(analyzer):
    with pytest.raises(TypeError):
        analyzer.validate_text(123)

#Test 5. Checks if the system handles missing input.
def test_none_input(analyzer):
    with pytest.raises(TypeError):
        analyzer.validate_text(None)

#Test 6. Checks if the system rejects text exceeding the max length.
def test_long_text(analyzer):
    text = "a" * 10001
    with pytest.raises(ValueError):
        analyzer.validate_text(text)

#Test 7. Checks if the system accepts exactly max length.
def test_maximum_length(analyzer):
    text = "a" * 10000
    assert analyzer.validate_text(text) is True

#Test 8. Checks if the summary function rejects too short text.
def test_short_summary_text(analyzer):
    with pytest.raises(ValueError):
        analyzer.summarize_text("This is a short sentence.")

#Test 9. Check if the sentiment analysis method exists and can be called.
def test_sentiment_method_exists(analyzer):
    assert callable(analyzer.analyze_sentiment)

#Test 10. Checks if the summery method exists.
def test_summary_method_exists(analyzer):
    assert callable(analyzer.summarize_text)

#Test 11. Checks if the sentiment method loading function exists.
def test_sentiment_model_loading_method_exists(analyzer):
    assert callable(analyzer.load_sentiment_model)

#Test 12. Checks if the summary model loading function exists.
def test_summary_model_loading_method_exists(analyzer):
    assert callable(analyzer.load_summary_model)

#Test 13. Checks if the sentiment model is initially unloaded.
def test_summary_tokenizer_initially_unloaded(analyzer):
    assert analyzer.summary_tokenizer is None

#Test 14. Checks if the summary tokenization is initially unloaded.
def test_summary_model_initially_unloaded(analyzer):
    assert analyzer.summary_model is None

#Test 15. Checks if the summary model is initially unloaded.
def test_sentiment_initially_unloaded(analyzer):
    assert analyzer.sentiment_pipeline is None

#Test 16. Checks if the summary function rejects non-string input.
def test_summary_with_non_string_input(analyzer):
    with pytest.raises(TypeError):
        analyzer.summarize_text(123)

#Test 17. Checks if the summary function rejects empty text.
def test_summary_with_empty_input(analyzer):
    with pytest.raises(ValueError):
        analyzer.summarize_text("")


#Test 18. Check sentiment output structure
def test_sentiment_output_structure(analyzer):
    analyzer.sentiment_pipeline = MagicMock(
        return_value=[
            {"label": "POSITIVE",
             "score": 0.98}
        ]
    )
    result = analyzer.analyze_sentiment(
        "This is an excellent and wonderful experience."
    )
    assert isinstance(result, dict)
    assert "Sentiment" in result
    assert "Confidence" in result
    assert result["Sentiment"] == "POSITIVE"


#Test 19. Check sentiment confidence range
def test_sentiment_confidence_range(analyzer):
    analyzer.sentiment_pipeline = MagicMock(
        return_value=[
            {"label": "NEGATIVE",
             "score": 0.85}
        ]
    )
    result = analyzer.analyze_sentiment(
        "This was a terrible experience."
    )
    assert 0 <= result["Confidence"] <= 1


#Test 20. Check summary output
def test_summary_output(analyzer):
    analyzer.summary_tokenizer = MagicMock()
    analyzer.summary_tokenizer.return_value = {"input_ids": MagicMock()}
    analyzer.summary_tokenizer.decode.return_value = ("Technology has improved education.")
    analyzer.summary_model = MagicMock()
    analyzer.summary_model.generate.return_value = [
        MagicMock()
    ]

    text = (
        "Technology has transformed education significantly. "
        "Students can access online learning resources from "
        "anywhere. Teachers can conduct virtual classes and "
        "provide recorded lectures. Digital platforms have "
        "made education more accessible and convenient. "
        "However, excessive screen time can affect students. "
        "Responsible use of technology is therefore important."
    )

    result = analyzer.summarize_text(text)
    assert isinstance(result, str)
    assert len(result.strip()) > 0
    assert result == "Technology has improved education."
