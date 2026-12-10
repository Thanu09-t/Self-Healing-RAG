import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Models
LLM_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Retrieval Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_K = 4

# Pipeline Settings
MAX_RETRIES = 1

# Paths
CHROMA_PATH = "./chroma_db"
DATA_PATH = "./data"
STATE_DB_PATH = "./rag_state.db"
GRAPH_PATH = "./knowledge_graph.json"
