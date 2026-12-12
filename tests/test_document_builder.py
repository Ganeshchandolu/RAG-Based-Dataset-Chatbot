"""Unit tests for document chunk creation and metadata preservation."""

from __future__ import annotations

import pandas as pd

from src.document_builder import build_documents


def test_build_documents_qa_schema() -> None:
    df = pd.DataFrame(
        [
            {
                "faq_id": "FAQ-010",
                "category": "Financial Aid",
                "question": "Are merit scholarships automatic?",
                "answer": "Yes, all admitted students are considered automatically.",
            }
        ]
    )
    docs = build_documents(df)
    assert len(docs) == 1
    assert docs[0].doc_id == "FAQ-010"
    assert "Question: Are merit scholarships automatic?" in docs[0].text
    assert "Answer: Yes, all admitted students are considered automatically." in docs[0].text
    assert docs[0].metadata["category"] == "Financial Aid"


def test_build_documents_generic_schema_fallback_id() -> None:
    df = pd.DataFrame([{"topic": "Parking", "details": "Permits cost $240 per year."}])
    docs = build_documents(df)
    assert len(docs) == 1
    assert docs[0].doc_id == "Row-1"
    assert "Topic: Parking" in docs[0].text
    assert "Details: Permits cost $240 per year." in docs[0].text
