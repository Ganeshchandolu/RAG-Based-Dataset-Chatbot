"""Unified LLM clients for Groq, Ollama, Hugging Face Inference API, and offline fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import requests

from src.config import DEFAULT_SIMILARITY_THRESHOLD, REFUSAL_MESSAGE
from src.vector_store import RetrievedRecord


class LLMClient(Protocol):
    """Protocol for LLM chat completion providers."""

    provider_name: str
    model_name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given system instructions and grounded user prompt."""
        ...


@dataclass
class GroqLLMClient:
    """Open-weight LLM client backed by the Groq Chat Completions API."""

    model_name: str = "llama-3.3-70b-versatile"
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    provider_name: str = "Groq"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resolved_key = (self.api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError(
                "Groq API key is missing. Set GROQ_API_KEY in .env or enter it in the sidebar."
            )
        from groq import Groq

        client = Groq(api_key=resolved_key)
        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content or ""
        return content.strip()


@dataclass
class OllamaLLMClient:
    """Local open-weight LLM client backed by Ollama's /api/chat endpoint."""

    model_name: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_seconds: int = 60
    provider_name: str = "Ollama"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        endpoint = f"{self.base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        try:
            resp = requests.post(endpoint, json=payload, timeout=self.timeout_seconds)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {self.base_url}. "
                "Ensure Ollama is running (`ollama serve`) and the model is pulled."
            ) from exc

        data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()


def list_ollama_models(base_url: str = "http://localhost:11434") -> list[str]:
    """Query local Ollama server for available models, returning [] if unreachable."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return [m["name"] for m in models if "name" in m]
    except requests.RequestException:
        return []


@dataclass
class HuggingFaceLLMClient:
    """Open-weight LLM client backed by Hugging Face InferenceClient."""

    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    provider_name: str = "Hugging Face"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resolved_token = (
            self.api_key
            or os.getenv("HF_TOKEN", "")
            or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
        ).strip()
        if not resolved_token:
            raise ValueError(
                "Hugging Face token is missing. Set HF_TOKEN in .env or enter it in the sidebar."
            )
        from huggingface_hub import InferenceClient

        client = InferenceClient(model=self.model_name, token=resolved_token)
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=max(self.temperature, 0.01),
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content or ""
        return content.strip()


@dataclass
class OfflineExtractiveClient:
    """Deterministic no-API-key fallback that answers strictly from top retrieved record(s).

    Useful for offline testing and demos when no Groq/HF API key or Ollama server is configured.
    """

    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    model_name: str = "extractive-grounded-v1"
    provider_name: str = "Offline Extractive (No LLM)"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Fallback used if called directly without retrieved records."""
        return REFUSAL_MESSAGE

    def generate_from_records(
        self,
        records: list[RetrievedRecord],
    ) -> str:
        """Extract the verbatim answer or summary fields from the highest-scoring record."""
        if not records or records[0].score < self.similarity_threshold:
            return REFUSAL_MESSAGE

        top = records[0]
        meta = top.document.metadata
        doc_id = top.document.doc_id

        # Prefer explicit Answer / Description fields when present
        lowered = {k.lower(): k for k in meta}
        if "answer" in lowered:
            return f"{meta[lowered['answer']]} [{doc_id}]"
        if "description" in lowered:
            title_part = f"{meta[lowered['title']]}: " if "title" in lowered else ""
            extras = []
            for extra_key in ("credits", "prerequisites", "semester", "instructor"):
                if extra_key in lowered:
                    extras.append(f"{extra_key.title()}: {meta[lowered[extra_key]]}")
            suffix = f" ({'; '.join(extras)})" if extras else ""
            return f"{title_part}{meta[lowered['description']]}{suffix} [{doc_id}]"

        # Generic record formatting
        fields = [
            f"{k}: {v}"
            for k, v in meta.items()
            if k not in {"doc_id", "row_number"}
        ]
        return f"{'; '.join(fields)} [{doc_id}]"


def create_llm_client(
    provider: str,
    model_name: str,
    api_key: str | None = None,
    ollama_base_url: str = "http://localhost:11434",
    temperature: float = 0.0,
    max_tokens: int = 512,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> LLMClient:
    """Factory returning the configured LLM client."""
    normalized = provider.strip().lower()
    if normalized == "groq":
        return GroqLLMClient(
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if normalized == "ollama":
        return OllamaLLMClient(
            model_name=model_name,
            base_url=ollama_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if normalized in {"huggingface", "hugging face", "hf"}:
        return HuggingFaceLLMClient(
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if normalized in {"offline", "offline_extractive", "extractive", "offline extractive (no llm)"} or "offline extractive" in normalized:
        return OfflineExtractiveClient(similarity_threshold=similarity_threshold)

    raise ValueError(f"Unsupported LLM provider: {provider}")
