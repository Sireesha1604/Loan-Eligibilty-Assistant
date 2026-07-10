"""Central configuration loaded from environment variables (.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _abs(path: str) -> str:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path)
    return str(p if p.is_absolute() else BASE_DIR / p)


# --- LLM (OpenAI-compatible gateway serving Claude models) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "global.anthropic.claude-sonnet-4-6")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# --- Embeddings (local HuggingFace model) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Paths ---
POLICY_DIR = _abs(os.getenv("POLICY_DIR", "data/policies"))
VECTORSTORE_DIR = _abs(os.getenv("VECTORSTORE_DIR", "vectorstore"))
UPLOAD_DIR = _abs("data/uploads")

# --- Business rules (single source of truth) ---
RULES = {
    "min_age": 21,
    "min_salary": 30000,          # monthly salary
    "min_credit_score": 700,
    "loan_to_salary_multiple": 10,  # max loan = 10 x MONTHLY salary
}
