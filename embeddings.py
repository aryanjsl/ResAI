import os
import sys
import numpy as np
from typing import List, Dict, Any, Union
import config

# Try importing standard scientific libraries
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# Direct logs to stderr so that stdout contains only clean JSON data
def log(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

class EmbeddingEngine:
    def __init__(self):
        self.model = None
        self.tfidf_vectorizer = None
        self.mode = "none"

        if HAS_SENTENCE_TRANSFORMERS:
            try:
                log("Initializing SentenceTransformer model...")
                self.model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
                self.mode = "sentence_transformers"
                log("SentenceTransformer initialized successfully.")
                return
            except Exception as e:
                log(f"Warning: Failed to load SentenceTransformer ({e}). Falling back.")

        if HAS_SKLEARN:
            try:
                log("Initializing Scikit-Learn TF-IDF Vectorizer as fallback...")
                self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
                self.mode = "tfidf"
                log("TF-IDF Vectorizer fallback ready.")
                return
            except Exception as e:
                log(f"Warning: Failed to initialize TF-IDF Vectorizer ({e}).")

        # Basic text overlapping fallback if nothing else is available
        log("Using basic keyword overlap search mode.")
        self.mode = "keyword_overlap"

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if self.mode == "sentence_transformers" and self.model is not None:
            embeddings = self.model.encode(texts, show_progress_bar=False)
            return np.array(embeddings, dtype=np.float32)

        elif self.mode == "tfidf" and self.tfidf_vectorizer is not None:
            # For tfidf, we fit on the existing abstracts and return a dense array
            # Note: To search, the vectorizer needs to be fit on the corpus of abstracts
            # We will handle fitting outside or inside
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            return np.array(tfidf_matrix.toarray(), dtype=np.float32)

        else:
            # Dumb character frequencies as vectors of length 26
            vectors = []
            for text in texts:
                text_lower = text.lower()
                vec = [text_lower.count(chr(97 + i)) for i in range(26)]
                total = sum(vec) + 1e-9
                vec = [v / total for v in vec]
                vectors.append(vec)
            return np.array(vectors, dtype=np.float32)

    def generate_query_embedding(self, query: str) -> np.ndarray:
        if self.mode == "sentence_transformers" and self.model is not None:
            emb = self.model.encode([query], show_progress_bar=False)[0]
            return np.array(emb, dtype=np.float32)

        elif self.mode == "tfidf" and self.tfidf_vectorizer is not None:
            try:
                emb = self.tfidf_vectorizer.transform([query]).toarray()[0]
                return np.array(emb, dtype=np.float32)
            except Exception:
                # If vectorizer is not fitted yet, return dummy
                return np.zeros(26, dtype=np.float32)

        else:
            query_lower = query.lower()
            vec = [query_lower.count(chr(97 + i)) for i in range(26)]
            total = sum(vec) + 1e-9
            vec = [v / total for v in vec]
            return np.array(vec, dtype=np.float32)

_engine = None

def get_embedding_engine() -> EmbeddingEngine:
    global _engine
    if _engine is None:
        _engine = EmbeddingEngine()
    return _engine

def load_or_create_embeddings(papers: List[Dict[str, Any]]) -> np.ndarray:
    engine = get_embedding_engine()
    
    # Check cache
    if os.path.exists(config.EMBEDDINGS_CACHE_PATH):
        try:
            embeddings = np.load(config.EMBEDDINGS_CACHE_PATH)
            # Verify shape matches paper count
            if embeddings.shape[0] == len(papers):
                log(f"Loaded {embeddings.shape[0]} embeddings from cache.")
                # If TF-IDF mode, we still need to fit the vectorizer
                if engine.mode == "tfidf" and engine.tfidf_vectorizer is not None:
                    texts = [f"{p['title']} {p['abstract']}" for p in papers]
                    engine.tfidf_vectorizer.fit(texts)
                return embeddings
            else:
                log("Cached embeddings shape mismatch, recalculating...")
        except Exception as e:
            log(f"Error loading cached embeddings: {e}, recalculating...")

    # Generate new
    log(f"Generating new embeddings for {len(papers)} papers using mode: {engine.mode}...")
    texts = [f"{p['title']} {p['abstract']}" for p in papers]
    embeddings = engine.generate_embeddings(texts)
    
    # Save cache
    try:
        np.save(config.EMBEDDINGS_CACHE_PATH, embeddings)
        log("Embeddings cached successfully.")
    except Exception as e:
        log(f"Failed to cache embeddings: {e}")
        
    return embeddings
