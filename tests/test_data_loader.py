"""Unit tests for CSV/JSON loading, missing-value filtering, and deduplication."""

from __future__ import annotations

from io import StringIO

import pytest

from src.config import DEFAULT_CSV_DATASET, DEFAULT_JSON_DATASET
from src.data_loader import load_and_clean_dataset


def test_load_default_university_faq_csv_cleans_messy_rows() -> None:
    loaded = load_and_clean_dataset(DEFAULT_CSV_DATASET)
    # university_faq.csv has 46 raw rows: 44 unique valid, 1 duplicate (FAQ-045), 1 missing answer (FAQ-046)
    assert loaded.stats.raw_rows == 46
    assert loaded.stats.missing_required_rows_removed == 1
    assert loaded.stats.duplicate_rows_removed == 1
    assert loaded.stats.clean_rows == 44
    assert "question" in loaded.dataframe.columns
    assert "answer" in loaded.dataframe.columns


def test_load_default_courses_json() -> None:
    loaded = load_and_clean_dataset(DEFAULT_JSON_DATASET)
    assert loaded.stats.file_format == "json"
    assert loaded.stats.clean_rows == 8
    assert "course_code" in loaded.dataframe.columns


def test_load_csv_removes_empty_and_duplicate_rows() -> None:
    csv_data = StringIO(
        "faq_id,question,answer\n"
        "1,What is the fee?,  $50 per semester  \n"
        "2,What is the fee?,$50 per semester\n"
        "3,Missing answer row,\n"
        ",,\n"
    )
    loaded = load_and_clean_dataset(csv_data, source_name="test.csv", file_format="csv")
    assert loaded.stats.raw_rows == 4
    assert loaded.stats.empty_rows_removed == 1
    assert loaded.stats.missing_required_rows_removed == 1
    assert loaded.stats.duplicate_rows_removed == 1
    assert loaded.stats.clean_rows == 1
    assert loaded.dataframe.iloc[0]["answer"] == "$50 per semester"


def test_load_json_wrapper_object_and_jsonl() -> None:
    wrapper_json = StringIO('{"records": [{"title": "A", "description": "Desc A"}, {"title": "B", "description": ""}]}')
    loaded = load_and_clean_dataset(wrapper_json, source_name="wrapped.json", file_format="json")
    assert loaded.stats.clean_rows == 1

    jsonl = StringIO('{"title": "X", "description": "First"}\n{"title": "Y", "description": "Second"}\n')
    loaded_jsonl = load_and_clean_dataset(jsonl, source_name="items.jsonl", file_format="json")
    assert loaded_jsonl.stats.clean_rows == 2


def test_unsupported_format_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported dataset format"):
        load_and_clean_dataset(StringIO("hello"), source_name="bad.txt", file_format="txt")
