import gradio as gr
from logic import TextAnalyzer

analyzer = TextAnalyzer()


def analyze_text(text):

    sentiment_output = ""
    summary_output = ""

    try:
        result = analyzer.analyze_sentiment(text)

        sentiment_output = (
            f"Sentiment: {result['sentiment']}\n"
            f"Confidence: {result['confidence'] * 100:.2f}%"
        )

    except Exception as error:
        print("SENTIMENT ERROR:", repr(error))
        sentiment_output = f"Sentiment Error: {error}"

    try:
        summary_output = analyzer.summarize_text(text)

    except Exception as error:
        print("SUMMARY ERROR:", repr(error))
        summary_output = f"Summary Error: {error}"

    return sentiment_output, summary_output


with gr.Blocks(
    title="AI Text Analyzer",
    theme=gr.themes.Soft()
) as app:

    gr.Markdown(
        """
        # AI TEXT ANALYZER
        Enter one paragraph and let AI analyze its meaning.
        """
    )

    text_input = gr.Textbox(
        label="Enter Your Paragraph",
        placeholder="Paste your paragraph here...",
        lines=10
    )

    analyze_button = gr.Button(
        "Analyze My Text",
        variant="primary"
    )

    gr.Markdown("## Analysis Results")

    sentiment_output = gr.Textbox(
        label="Sentiment Analysis",
        lines=3
    )

    summary_output = gr.Textbox(
        label="Generated Summary",
        lines=5
    )

    analyze_button.click(
        fn=analyze_text,
        inputs=text_input,
        outputs=[sentiment_output, summary_output]
    )


if __name__ == "__main__":
    app.launch()
