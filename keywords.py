from typing import List, Tuple, Optional
from keybert import KeyBERT
import config

class KeywordEngine:
    """Manages KeyBERT keyword extraction with lazy-loading."""
    
    def __init__(self):
        self._model: Optional[KeyBERT] = None

    @property
    def model(self) -> KeyBERT:
        """Lazy initialization of KeyBERT."""
        if self._model is None:
            self._model = KeyBERT()
        return self._model

    def extract_keywords(self, text: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Extracts the top keywords or phrases from the provided text.
        Returns a list of tuples containing (keyword, score).
        """
        if not text.strip():
            return []

        try:
            keywords = self.model.extract_keywords(
                text,
                keyphrase_ngram_range=(1, 3),
                stop_words="english",
                top_n=top_n
            )
            return keywords
        except Exception as e:
            # Fallback to simple word frequency or message if KeyBERT fails
            return [("error_extracting_keywords", 0.0)]
