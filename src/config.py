"""Centralized configuration, model catalogs, and strict RAG prompt templates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

DEFAULT_CSV_DATASET = DATA_DIR / "university_faq.csv"
DEFAULT_JSON_DATASET = DATA_DIR / "courses_catalog.json"

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.48
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 512

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

# Strict grounding system prompt matching assignment rules verbatim.
STRICT_RAG_SYSTEM_PROMPT = (
    "You are a strictly grounded dataset question-answering assistant.\n"
    "Answer using only the retrieved context. If the context does not contain "
    f'the answer, say: "{REFUSAL_MESSAGE}" Do not invent facts.\n'
    "Rules:\n"
    "1. Rely exclusively on the facts present in the retrieved dataset records.\n"
    "2. Do not use prior or general world knowledge to fill in missing details.\n"
    "3. When answering, cite the supporting record ID(s) in square brackets "
    "(e.g., [FAQ-001] or [Row 1]) when available.\n"
    "4. Keep the response concise, accurate, and directly aligned with the context."
)

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

OLLAMA_MODELS = [
    "llama3.2",
    "llama3.1",
    "mistral",
    "qwen2.5",
    "gemma2",
]

HUGGINGFACE_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
]


@dataclass(frozen=True)
class RAGConfig:
    """Runtime settings for retrieval and generation."""

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    top_k: int = DEFAULT_TOP_K
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    provider: str = "groq"
    model_name: str = GROQ_MODELS[0]
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    ollama_base_url: str = "http://localhost:11434"
