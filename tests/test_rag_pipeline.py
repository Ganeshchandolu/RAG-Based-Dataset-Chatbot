"""Unit tests for strict RAG grounding, prompt rules, citations, and refusal behavior."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import REFUSAL_MESSAGE, STRICT_RAG_SYSTEM_PROMPT
from src.document_builder import DocumentChunk
from src.llm_client import create_llm_client
from src.rag_pipeline import RAGPipeline
from src.vector_store import FaissVectorStore
from tests.test_vector_store import KeywordBagEmbedder


@dataclass
class CapturingMockLLM:
    """Test double that records prompts sent to the LLM and returns a preset answer."""

    canned_response: str
    provider_name: str = "MockLLM"
    model_name: str = "mock-llama"
    last_system_prompt: str = ""
    last_user_prompt: str = ""
    call_count: int = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.canned_response


def _build_store() -> FaissVectorStore:
    docs = [
        DocumentChunk(
            doc_id="FAQ-001",
            row_index=0,
            text="Record ID: FAQ-001\nQuestion: What are the library hours?\nAnswer: Open 7:30 AM to 12:00 AM.",
            metadata={"doc_id": "FAQ-001", "answer": "Open 7:30 AM to 12:00 AM."},
        ),
        DocumentChunk(
            doc_id="FAQ-002",
            row_index=1,
            text="Record ID: FAQ-002\nQuestion: What is the tuition fee?\nAnswer: Full-time tuition is $38,400.",
            metadata={"doc_id": "FAQ-002", "answer": "Full-time tuition is $38,400."},
        ),
    ]
    store = FaissVectorStore(embedding_model_name="mock-bag", embedder=KeywordBagEmbedder())
    store.build_index(docs)
    return store


def test_strict_system_prompt_contains_required_refusal_rule() -> None:
    assert "Answer using only the retrieved context." in STRICT_RAG_SYSTEM_PROMPT
    assert REFUSAL_MESSAGE in STRICT_RAG_SYSTEM_PROMPT
    assert "Do not invent facts." in STRICT_RAG_SYSTEM_PROMPT


def test_in_dataset_question_sends_only_context_and_extracts_citations() -> None:
    store = _build_store()
    mock_llm = CapturingMockLLM(canned_response="The library is open 7:30 AM to 12:00 AM. [FAQ-001]")
    pipeline = RAGPipeline(vector_store=store, llm_client=mock_llm, top_k=2, similarity_threshold=0.3)

    resp = pipeline.answer_question("What are the library hours?")
    assert mock_llm.call_count == 1
    assert "FAQ-001" in mock_llm.last_user_prompt
    assert not resp.abstained
    assert resp.citations == ["FAQ-001"]
    assert "7:30 AM" in resp.answer


def test_low_similarity_question_abstains_without_calling_llm() -> None:
    store = _build_store()
    mock_llm = CapturingMockLLM(canned_response="Argentina won the 2022 World Cup.")
    pipeline = RAGPipeline(vector_store=store, llm_client=mock_llm, top_k=2, similarity_threshold=0.5)

    resp = pipeline.answer_question("Who won the 2022 FIFA World Cup?")
    assert mock_llm.call_count == 0
    assert resp.abstained
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.citations == []


def test_llm_refusal_is_flagged_as_abstained() -> None:
    store = _build_store()
    mock_llm = CapturingMockLLM(canned_response=REFUSAL_MESSAGE)
    pipeline = RAGPipeline(vector_store=store, llm_client=mock_llm, top_k=2, similarity_threshold=0.0)

    resp = pipeline.answer_question("What is the library's secret basement code?")
    assert resp.abstained
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.citations == []


def test_create_llm_client_accepts_all_ui_provider_labels() -> None:
    for label, model in (
        ("Groq", "llama-3.3-70b-versatile"),
        ("Ollama", "llama3.2"),
        ("Hugging Face", "meta-llama/Llama-3.1-8B-Instruct"),
        ("Offline Extractive (No LLM)", "extractive-grounded-v1"),
    ):
        client = create_llm_client(provider=label, model_name=model)
        assert client is not None
