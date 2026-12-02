"""Central settings. Change here, not scattered through the code."""
import os

from dotenv import load_dotenv
load_dotenv(override=True)
# must run BEFORE we read any environment variables below

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = os.getenv("DOCUMIND_DB_PATH", "chroma_db")
DATA_DIR = os.getenv("DOCUMIND_DATA_DIR", "data")
DEFAULT_COLLECTION = os.getenv("DOCUMIND_COLLECTION", "documind")

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".csv")

# Chunking defaults (in characters) tuned for both dense prose and slides.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval & thresholding
TOP_K = 6
# Cosine distance = 1 - cosine_similarity (lower = closer).
# Safe floor: if even the best chunk is farther than MAX_DISTANCE, refuse to guess.
MAX_DISTANCE = float(os.getenv("DOCUMIND_MAX_DISTANCE", "0.78"))
# Relative score drop-off: prune weak tail chunks farther than best_distance + delta.
MAX_DISTANCE_DELTA = float(os.getenv("DOCUMIND_MAX_DISTANCE_DELTA", "0.25"))

DEFAULT_HYBRID = os.getenv("DOCUMIND_HYBRID", "1") == "1"
DEFAULT_REWRITE = os.getenv("DOCUMIND_REWRITE", "0") == "1"

# Groq LLM configuration (reads GROQ_MODEL from .env)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
