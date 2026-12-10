import os
import tempfile
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Runtime environment
IS_VERCEL = bool(os.getenv("VERCEL"))
_RUNTIME_DIR = os.path.join(tempfile.gettempdir(), "self-healing-rag") if IS_VERCEL else "."

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Models
LLM_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"

# Retrieval Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_K = 4

# Pipeline Settings
MAX_RETRIES = 1
RATE_LIMIT_DELAY = 0.25 if IS_VERCEL else 2.0

# Paths (use writable /tmp on Vercel serverless)
CHROMA_PATH = os.path.join(_RUNTIME_DIR, "chroma_db") if IS_VERCEL else "./chroma_db"
DATA_PATH = os.path.join(_RUNTIME_DIR, "data") if IS_VERCEL else "./data"
STATE_DB_PATH = os.path.join(_RUNTIME_DIR, "rag_state.db") if IS_VERCEL else "./rag_state.db"
GRAPH_PATH = os.path.join(_RUNTIME_DIR, "knowledge_graph.json") if IS_VERCEL else "./knowledge_graph.json"
