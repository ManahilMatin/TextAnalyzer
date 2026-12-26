def check_text_preconditions(text, max_length, min_words=0):
    """
    PRECONDITIONS

    Checks whether input satisfies the requirements
    before sentiment analysis or summarization.

    Requirements:
    - Input must be a string.
    - Input must not be empty.
    - Input must not exceed maximum length.
    - Input must satisfy minimum word count.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    if len(text) > max_length:
        raise ValueError(
            f"Text cannot exceed {max_length} characters."
        )

    if len(text.split()) < min_words:
        raise ValueError(
            f"Text must contain at least {min_words} words."
        )

    return True


def check_analyzer_invariants(analyzer):
    """
    INVARIANTS

    Checks conditions that must always hold
    for a TextAnalyzer object.

    Requirements:
    - Device must be CPU or CUDA.
    - Maximum text length must be positive.
    - Summary tokenizer and model must be initialized together.
    """

    if analyzer.device not in ("cpu", "cuda"):
        raise AssertionError("Invalid processing device.")

    if analyzer.MAX_TEXT_LENGTH <= 0:
        raise AssertionError("Maximum text length must be positive.")

    tokenizer_loaded = analyzer.summary_tokenizer is not None
    model_loaded = analyzer.summary_model is not None

    if tokenizer_loaded != model_loaded:
        raise AssertionError(
            "Summary tokenizer and model must be loaded together."
        )

    if (
        analyzer.sentiment_pipeline is not None
        and not callable(analyzer.sentiment_pipeline)
    ):
        raise AssertionError(
            "Sentiment pipeline must be callable."
        )

    return True


def check_sentiment_postconditions(result):
    """
    POSTCONDITIONS

    Checks the output after sentiment analysis.

    Requirements:
    - Result must be a dictionary.
    - Sentiment label must be POSITIVE or NEGATIVE.
    - Confidence must be between 0 and 1.
    """

    if not isinstance(result, dict):
        raise AssertionError(
            "Sentiment result must be a dictionary."
        )

    if "sentiment" not in result or "confidence" not in result:
        raise AssertionError(
            "Sentiment result is missing required fields."
        )

    if result["sentiment"] not in ("POSITIVE", "NEGATIVE"):
        raise AssertionError("Invalid sentiment label.")

    confidence = result["confidence"]

    if not isinstance(confidence, (int, float)):
        raise AssertionError("Confidence must be numeric.")

    if not 0 <= confidence <= 1:
        raise AssertionError(
            "Confidence must be between 0 and 1."
        )

    return True


def check_summary_postconditions(summary):
    """
    POSTCONDITIONS

    Checks the output after text summarization.

    Requirements:
    - Summary must be a string.
    - Summary must not be empty.
    """

    if not isinstance(summary, str):
        raise AssertionError("Summary must be a string.")

    if not summary.strip():
        raise AssertionError("Summary cannot be empty.")

    return True
