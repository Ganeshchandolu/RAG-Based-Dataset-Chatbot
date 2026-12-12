"""Convert cleaned tabular records into searchable text documents with citation metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DocumentChunk:
    """A single searchable document derived from a dataset row."""

    doc_id: str
    row_index: int
    text: str
    metadata: dict[str, Any]


def _pick_doc_id(row: pd.Series, row_index: int) -> str:
    """Select a human-friendly record ID for citations."""
    for candidate in ("faq_id", "course_code", "id", "record_id", "code"):
        for col in row.index:
            if col.lower() == candidate and str(row[col]).strip():
                return str(row[col]).strip()
    return f"Row-{row_index + 1}"


def build_documents(df: pd.DataFrame) -> list[DocumentChunk]:
    """Convert each cleaned DataFrame row into a structured searchable text chunk.

    Preserves all column key-value pairs in metadata so the UI can render source rows
    and exact citations alongside similarity scores.
    """
    if df.empty:
        return []

    documents: list[DocumentChunk] = []
    lowered_cols = {col.lower(): col for col in df.columns}
    has_qa = "question" in lowered_cols and "answer" in lowered_cols

    for idx, row in df.iterrows():
        row_idx = int(idx) if isinstance(idx, (int, float)) else len(documents)
        doc_id = _pick_doc_id(row, row_idx)
        metadata = {col: str(row[col]) for col in df.columns if str(row[col]).strip()}
        metadata["doc_id"] = doc_id
        metadata["row_number"] = row_idx + 1

        lines: list[str] = [f"Record ID: {doc_id}"]
        if has_qa:
            q_col = lowered_cols["question"]
            a_col = lowered_cols["answer"]
            if "category" in lowered_cols and str(row[lowered_cols["category"]]).strip():
                lines.append(f"Category: {row[lowered_cols['category']]}")
            lines.append(f"Question: {row[q_col]}")
            lines.append(f"Answer: {row[a_col]}")
            for col in df.columns:
                if col not in {q_col, a_col, lowered_cols.get("category")} and str(row[col]).strip():
                    lines.append(f"{col.replace('_', ' ').title()}: {row[col]}")
        else:
            for col in df.columns:
                val = str(row[col]).strip()
                if val:
                    lines.append(f"{col.replace('_', ' ').title()}: {val}")

        documents.append(
            DocumentChunk(
                doc_id=doc_id,
                row_index=row_idx,
                text="\n".join(lines),
                metadata=metadata,
            )
        )

    return documents
