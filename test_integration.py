#Integration Testing
from unittest.mock import patch, MagicMock
from logic import TextAnalyzer

#Test 1. Sentiment analysis integration
def test_sentiment_integration():
    analyzer = TextAnalyzer()

    fake_pipeline = MagicMock(
        return_value=[
            {
                "label": "POSITIVE",
                "score": 0.97
            }
        ]
    )

    with patch("logic.pipeline", return_value=fake_pipeline) as mock_loader:
        result = analyzer.analyze_sentiment("This product is excellent and very useful.")

        #Check model loader was called
        mock_loader.assert_called_once()

        #Check sentiment result
        assert result["Sentiment"] == "POSITIVE"
        assert result["Confidence"] == 0.97


# TEST 2: Summarization integration
def test_summarization_integration():

    analyzer = TextAnalyzer()

    fake_tokenizer = MagicMock()

    fake_tokenizer.return_value = {
        "input_ids": MagicMock()
    }

    fake_tokenizer.decode.return_value = (
        "Technology has improved education."
    )

    fake_model = MagicMock()

    fake_model.generate.return_value = [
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

    with patch(
        "logic.AutoTokenizer.from_pretrained",
        return_value=fake_tokenizer
    ) as mock_tokenizer, patch(
        "logic.AutoModelForSeq2SeqLM.from_pretrained",
        return_value=fake_model
    ) as mock_model:

        result = analyzer.summarize_text(text)

        # Check both model components were loaded
        mock_tokenizer.assert_called_once()
        mock_model.assert_called_once()

        # Check summary output
        assert isinstance(result, str)
        assert result == "Technology has improved education."

        # Check model generation was executed
        fake_model.generate.assert_called_once()


# TEST 3: Both techniques integrated
def test_complete_text_analysis():

    analyzer = TextAnalyzer()

    # Mock sentiment model
    fake_sentiment = MagicMock(
        return_value=[
            {
                "label": "POSITIVE",
                "score": 0.95
            }
        ]
    )

    # Mock summarization tokenizer
    fake_tokenizer = MagicMock()

    fake_tokenizer.return_value = {
        "input_ids": MagicMock()
    }

    fake_tokenizer.decode.return_value = (
        "Technology makes learning accessible."
    )

    # Mock summarization model
    fake_summary_model = MagicMock()

    fake_summary_model.generate.return_value = [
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

    with patch(
        "logic.pipeline",
        return_value=fake_sentiment
    ), patch(
        "logic.AutoTokenizer.from_pretrained",
        return_value=fake_tokenizer
    ), patch(
        "logic.AutoModelForSeq2SeqLM.from_pretrained",
        return_value=fake_summary_model
    ):

        sentiment = analyzer.analyze_sentiment(text)
        summary = analyzer.summarize_text(text)

        # Verify both techniques produced outputs
        assert sentiment["Sentiment"] == "POSITIVE"
        assert sentiment["Confidence"] == 0.95

        assert isinstance(summary, str)
        assert len(summary) > 0
