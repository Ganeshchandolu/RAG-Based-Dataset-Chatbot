"""Dataset loading, validation, cleaning, and summary reporting for CSV and JSON files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Union

import pandas as pd


@dataclass(frozen=True)
class DatasetStats:
    """Audit metrics describing how a raw dataset was cleaned."""

    source_name: str
    file_format: str
    raw_rows: int
    empty_rows_removed: int
    missing_required_rows_removed: int
    duplicate_rows_removed: int
    clean_rows: int
    columns: list[str]
    text_columns: list[str]


@dataclass
class LoadedDataset:
    """Cleaned DataFrame paired with its cleaning audit stats."""

    dataframe: pd.DataFrame
    stats: DatasetStats


def _normalize_cell(value: Any) -> str:
    """Convert cell values to clean strings while collapsing redundant whitespace."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "n/a"}:
        return ""
    return " ".join(text.split())


def _read_json_records(source: Union[str, Path, IO[bytes], IO[str]]) -> pd.DataFrame:
    """Load JSON content supporting list-of-dicts, single dict with nested list, or JSONL."""
    if isinstance(source, (str, Path)):
        raw_text = Path(source).read_text(encoding="utf-8")
    else:
        raw_bytes = source.read()
        raw_text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else raw_bytes

    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Uploaded JSON file is empty.")

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        # Fallback for newline-delimited JSON (JSONL)
        records = [json.loads(line) for line in stripped.splitlines() if line.strip()]
        return pd.DataFrame(records)

    if isinstance(parsed, list):
        return pd.DataFrame(parsed)
    if isinstance(parsed, dict):
        # Support wrapper objects like {"records": [...]} or {"faqs": [...]}
        for value in parsed.values():
            if isinstance(value, list):
                return pd.DataFrame(value)
        return pd.DataFrame([parsed])

    raise ValueError("Unsupported JSON structure: expected an array of objects or a record object.")


def _infer_required_columns(df: pd.DataFrame) -> list[str]:
    """Identify key columns that must be non-empty for a row to be useful."""
    lowered = {col.lower(): col for col in df.columns}
    if "question" in lowered and "answer" in lowered:
        return [lowered["question"], lowered["answer"]]
    for pair in (("title", "description"), ("prompt", "response"), ("term", "definition")):
        if pair[0] in lowered and pair[1] in lowered:
            return [lowered[pair[0]], lowered[pair[1]]]
    return []


def _infer_dedup_subset(df: pd.DataFrame) -> list[str]:
    """Choose columns for semantic/content deduplication (ignoring surrogate IDs when possible)."""
    lowered = {col.lower(): col for col in df.columns}
    if "question" in lowered and "answer" in lowered:
        return [lowered["question"], lowered["answer"]]
    non_id_cols = [
        col for col in df.columns
        if col.lower() not in {"id", "faq_id", "row_id", "index"}
    ]
    return non_id_cols if non_id_cols else list(df.columns)


def load_and_clean_dataset(
    source: Union[str, Path, IO[bytes], IO[str]],
    source_name: str | None = None,
    file_format: str | None = None,
) -> LoadedDataset:
    """Load a CSV or JSON dataset, clean missing/duplicate records, and return audit metrics.

    Args:
        source: File path or file-like object containing CSV or JSON records.
        source_name: Optional human-readable name for display and stats.
        file_format: Optional explicit format ('csv' or 'json'). Inferred from filename if omitted.

    Returns:
        LoadedDataset with cleaned DataFrame and DatasetStats.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        resolved_name = source_name or path.name
        resolved_fmt = (file_format or path.suffix.lstrip(".")).lower()
    else:
        resolved_name = source_name or getattr(source, "name", "uploaded_dataset")
        resolved_fmt = (file_format or Path(resolved_name).suffix.lstrip(".")).lower()

    if resolved_fmt == "csv":
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    elif resolved_fmt in {"json", "jsonl"}:
        df = _read_json_records(source)
        resolved_fmt = "json"
    else:
        raise ValueError(f"Unsupported dataset format '{resolved_fmt}'. Please use CSV or JSON.")

    if df.empty:
        raise ValueError(f"Dataset '{resolved_name}' contains no records.")

    df.columns = [str(col).strip() for col in df.columns]
    raw_rows = len(df)

    # Normalize every cell to clean strings.
    for col in df.columns:
        df[col] = df[col].map(_normalize_cell)

    # 1. Remove rows where every column is empty.
    non_empty_mask = df.apply(lambda row: any(bool(val) for val in row), axis=1)
    empty_rows_removed = int((~non_empty_mask).sum())
    df = df[non_empty_mask].copy()

    # 2. Remove rows missing essential text content (e.g., missing question or answer).
    required_cols = _infer_required_columns(df)
    if required_cols:
        valid_required_mask = df[required_cols].apply(
            lambda row: all(bool(val) for val in row), axis=1
        )
    else:
        # Generic fallback: require at least 2 non-empty fields if >=2 columns exist, else >=1.
        min_fields = 2 if len(df.columns) >= 2 else 1
        valid_required_mask = df.apply(
            lambda row: sum(1 for val in row if bool(val)) >= min_fields, axis=1
        )

    missing_required_rows_removed = int((~valid_required_mask).sum())
    df = df[valid_required_mask].copy()

    # 3. Remove exact or content-duplicate rows while preserving first occurrence.
    dedup_cols = _infer_dedup_subset(df)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    duplicate_rows_removed = before_dedup - len(df)

    if df.empty:
        raise ValueError(
            f"All rows in '{resolved_name}' were filtered out during cleaning. "
            "Check that required fields are populated."
        )

    stats = DatasetStats(
        source_name=resolved_name,
        file_format=resolved_fmt,
        raw_rows=raw_rows,
        empty_rows_removed=empty_rows_removed,
        missing_required_rows_removed=missing_required_rows_removed,
        duplicate_rows_removed=duplicate_rows_removed,
        clean_rows=len(df),
        columns=list(df.columns),
        text_columns=required_cols if required_cols else list(df.columns),
    )
    return LoadedDataset(dataframe=df, stats=stats)
