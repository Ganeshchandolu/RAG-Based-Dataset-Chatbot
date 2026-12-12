"""End-to-end Retrieval-Augmented Generation (RAG) pipeline with strict grounding."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    REFUSAL_MESSAGE,
    STRICT_RAG_SYSTEM_PROMPT,
)
from src.llm_client import LLMClient, OfflineExtractiveClient
from src.vector_store import FaissVectorStore, RetrievedRecord

CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_-]+)\]")


@dataclass
class RAGResponse:
    """Structured output returned for each user question."""

    question: str
    answer: str
    retrieved_records: list[RetrievedRecord]
    citations: list[str]
    top_score: float
    abstained: bool
    provider: str
    model_name: str
    context_prompt: str = ""
    warnings: list[str] = field(default_factory=list)


def format_retrieved_context(records: list[RetrievedRecord]) -> str:
    """Format top-k retrieved dataset rows into a numbered context block for the LLM."""
    if not records:
        return "No relevant records retrieved from the dataset."

    blocks: list[str] = []
    for rec in records:
        header = f"--- Context #{rec.rank} | Record ID: {rec.document.doc_id} | Similarity: {rec.score:.4f} ---"
        blocks.append(f"{header}\n{rec.document.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, context: str) -> str:
    """Construct the grounded user prompt containing only retrieved context and question."""
    return (
        f"Retrieved Dataset Context:\n{context}\n\n"
        f"User Question: {question.strip()}\n\n"
        "Answer strictly from the Retrieved Dataset Context above. "
        f'If the context does not contain the answer, respond exactly with: "{REFUSAL_MESSAGE}"'
    )


def _is_refusal(answer: str) -> bool:
    """Detect whether the model returned the standard out-of-dataset refusal."""
    normalized = answer.strip().lower()
    target = REFUSAL_MESSAGE.lower().rstrip(".")
    return target in normalized


def _extract_citations(answer: str, records: list[RetrievedRecord]) -> list[str]:
    """Extract valid record citations mentioned in the generated answer."""
    valid_ids = {rec.document.doc_id for rec in records}
    found = [match for match in CITATION_PATTERN.findall(answer) if match in valid_ids]
    # Preserve order while deduplicating
    return list(dict.fromkeys(found))


class RAGPipeline:
    """Orchestrates retrieval from FAISS and strictly grounded LLM generation."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        llm_client: LLMClient,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        system_prompt: str = STRICT_RAG_SYSTEM_PROMPT,
    ) -> None:
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.system_prompt = system_prompt

    def answer_question(self, question: str) -> RAGResponse:
        """Retrieve top-k context records and generate a strictly grounded answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return RAGResponse(
                question=question,
                answer="Please enter a question to search the dataset.",
                retrieved_records=[],
                citations=[],
                top_score=0.0,
                abstained=True,
                provider=self.llm_client.provider_name,
                model_name=self.llm_client.model_name,
            )

        retrieved = self.vector_store.search(cleaned_question, top_k=self.top_k)
        top_score = retrieved[0].score if retrieved else 0.0
        context_text = format_retrieved_context(retrieved)
        user_prompt = build_user_prompt(cleaned_question, context_text)

        # Low-similarity guardrail prevents hallucination on out-of-domain queries.
        if not retrieved or top_score < self.similarity_threshold:
            return RAGResponse(
                question=cleaned_question,
                answer=REFUSAL_MESSAGE,
                retrieved_records=retrieved,
                citations=[],
                top_score=top_score,
                abstained=True,
                provider=self.llm_client.provider_name,
                model_name=self.llm_client.model_name,
                context_prompt=user_prompt,
                warnings=[
                    f"Top similarity score ({top_score:.3f}) is below threshold ({self.similarity_threshold:.2f})."
                ],
            )

        if isinstance(self.llm_client, OfflineExtractiveClient):
            raw_answer = self.llm_client.generate_from_records(retrieved)
        else:
            raw_answer = self.llm_client.generate(self.system_prompt, user_prompt)

        answer = raw_answer.strip() if raw_answer and raw_answer.strip() else REFUSAL_MESSAGE
        abstained = _is_refusal(answer)
        citations = [] if abstained else _extract_citations(answer, retrieved)

        # If grounded answer didn't include explicit bracketed citation, attach top retrieved ID for UI clarity
        if not abstained and not citations and retrieved:
            citations = [retrieved[0].document.doc_id]

        return RAGResponse(
            question=cleaned_question,
            answer=answer,
            retrieved_records=retrieved,
            citations=citations,
            top_score=top_score,
            abstained=abstained,
            provider=self.llm_client.provider_name,
            model_name=self.llm_client.model_name,
            context_prompt=user_prompt,
        )
