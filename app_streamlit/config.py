from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
ENAHO_TABULAR_DIR = DATA_DIR / "enaho_tabular"
VECTORSTORE_DIR = ROOT_DIR / "vectorstore" / "chroma"
REPORTS_DIR = ROOT_DIR / "reports"
UPLOADS_DIR = DATA_DIR / "uploads"

PDF_FILES = [
    ROOT_DIR / "Diccionario_2025.pdf",
    ROOT_DIR / "Sumaria_2025-12g.pdf",
]

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_MODELS = [DEFAULT_EMBEDDING_MODEL, E5_EMBEDDING_MODEL]

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150
DEFAULT_TOP_K = 5

OPENCODE_BASE_URL = "https://opencode.ai/zen/go/v1"
DEFAULT_LLM_MODELS = ["deepseek-v4-flash", "kimi-k2.7-code", "glm-5.1"]


def load_environment() -> None:
    load_dotenv(ROOT_DIR / ".env")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def get_opencode_api_key() -> str | None:
    load_environment()
    return os.getenv("OPENCODE_API_KEY") or None


def get_opencode_base_url() -> str:
    load_environment()
    return os.getenv("OPENCODE_BASE_URL", OPENCODE_BASE_URL)


def ensure_dirs() -> None:
    for path in (PROCESSED_DIR, ENAHO_TABULAR_DIR, VECTORSTORE_DIR, REPORTS_DIR, UPLOADS_DIR):
        path.mkdir(parents=True, exist_ok=True)
