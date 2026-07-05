from typing import Optional
from transformers import pipeline
import config

class SummarizerEngine:
    """Manages the Hugging Face BART summarization model with lazy-loading."""
    
    def __init__(self, model_name: str = config.SUMMARIZATION_MODEL_NAME):
        self.model_name = model_name
        self._pipeline = None

    @property
    def summarizer(self):
        """Lazy initialization of the Hugging Face summarization pipeline."""
        if self._pipeline is None:
            self._pipeline = pipeline(
                task="summarization",
                model=self.model_name
            )
        return self._pipeline

    def summarize(self, text: str, max_length: int = 120, min_length: int = 40) -> str:
        """Generates a summary of the provided research paper abstract/text."""
        if not text.strip():
            return "No text available to summarize."

        try:
            # Adjust max_length if input text is very short
            input_words = len(text.split())
            adjusted_max = min(max_length, max(30, int(input_words * 0.8)))
            adjusted_min = min(min_length, max(10, int(adjusted_max * 0.4)))

            summary_output = self.summarizer(
                text,
                max_length=adjusted_max,
                min_length=adjusted_min,
                do_sample=False
            )
            return summary_output[0]["summary_text"]
        except Exception as e:
            return f"Error during summarization: {str(e)}"
