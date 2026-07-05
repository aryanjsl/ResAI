import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

DATASET_PATH = os.path.join(DATA_DIR, "papers.json")
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.index")
EMBEDDINGS_CACHE_PATH = os.path.join(DATA_DIR, "embeddings_cache.npy")

# Models
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SUMMARIZER_MODEL_NAME = "facebook/bart-large-cnn"

# App configuration
TOP_K = 5
MAX_ABSTRACT_CHAR = 250
