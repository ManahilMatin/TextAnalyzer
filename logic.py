import torch                #Runs deep learning models
from transformers import (
    pipeline,               #Provides a way to use pre-trained models
    AutoTokenizer,          #Converts text into numerical tokens 
    AutoModelForSeq2SeqLM   #Loads model for generating summaries
)
from specifications import (
    check_text_preconditions,
    check_analyzer_invariants,
    check_sentiment_postconditions,
    check_summary_postconditions
)

class TextAnalyzer:
    SENTIMENT_MODEL = ("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
    SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"
    MAX_TEXT_LENGTH = 10000     #User input max length

    def __init__(self):
        #Use GPU is cuda is available.
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.sentiment_pipeline = None
        self.summary_tokenizer = None
        self.summary_model = None

        check_analyzer_invariants(self)
    
    def validate_text(self, text):
        return check_text_preconditions(
            text,
            self.MAX_TEXT_LENGTH
        )

    def load_sentiment_model(self):
        if self.sentiment_pipeline is None:

            self.sentiment_pipeline = pipeline(
                "text-classification",
                model=self.SENTIMENT_MODEL,
                device=0 if self.device == "cuda" else -1
            )
        check_analyzer_invariants(self)

    def load_summary_model(self):
        if self.summary_model is None:
            self.summary_tokenizer = (
                AutoTokenizer.from_pretrained(
                    self.SUMMARY_MODEL
                )
            )
            self.summary_model = (
                AutoModelForSeq2SeqLM.from_pretrained(
                    self.SUMMARY_MODEL
                )
            )
            self.summary_model.to(self.device)
            self.summary_model.eval()
        check_analyzer_invariants(self)

    def analyze_sentiment(self, text):
        #Check preconditions
        self.validate_text(text)
    
        #Load the sentiment model
        self.load_sentiment_model()
    
        #Perform sentiment analysis
        result = self.sentiment_pipeline(
            text,
            truncation=True,
            max_length=512
        )[0]
    
        #Prepare the output
        output = {
            "Sentiment": result["label"],
            "Confidence": round(result["score"], 4)
        }
    
        #Check postconditions
        check_sentiment_postconditions({
            "sentiment": output["Sentiment"],
            "confidence": output["Confidence"]
        })
    
        #Return the result
        return output

    def summarize_text(self, text):
        self.validate_text(text)

        #Ensure the paragraph has at least 30 words.
        check_text_preconditions(
            text,
            self.MAX_TEXT_LENGTH,
            min_words=30
        )

        self.load_summary_model()

        #Tokenize the input.
        inputs = self.summary_tokenizer(
            text,
            return_tensors="pt",
            max_length=1024,
            truncation=True
        )

        #Move the tokens to the selected device.
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        #Generates the summary.
        with torch.inference_mode():
            summary_ids = self.summary_model.generate(
                **inputs,
                max_new_tokens=100,
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True
            )

        #Converts the generated token IDs back into readable English.
        summary = self.summary_tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        )
        
        check_summary_postconditions(summary)

        return summary
