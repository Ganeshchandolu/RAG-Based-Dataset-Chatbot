"""CLI runner to execute the 12-question RAG benchmark and export reports/test_report.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_CSV_DATASET,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    GROQ_MODELS,
    HUGGINGFACE_MODELS,
    OLLAMA_MODELS,
    REPORTS_DIR,
)
from src.data_loader import load_and_clean_dataset
from src.document_builder import build_documents
from src.evaluator import evaluate_pipeline, format_markdown_report
from src.llm_client import create_llm_client
from src.rag_pipeline import RAGPipeline
from src.vector_store import FaissVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG evaluation benchmark and export report.")
    parser.add_argument(
        "--provider",
        choices=["groq", "ollama", "huggingface", "offline_extractive"],
        default="offline_extractive",
        help="LLM backend to evaluate.",
    )
    parser.add_argument("--model", default=None, help="Model name for the selected provider.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k documents to retrieve.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Minimum similarity threshold for answering.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / "test_report.md",
        help="Output Markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    default_models = {
        "groq": GROQ_MODELS[0],
        "ollama": OLLAMA_MODELS[0],
        "huggingface": HUGGINGFACE_MODELS[0],
        "offline_extractive": "extractive-grounded-v1",
    }
    model_name = args.model or default_models[args.provider]

    loaded = load_and_clean_dataset(DEFAULT_CSV_DATASET)
    docs = build_documents(loaded.dataframe)
    store = FaissVectorStore(embedding_model_name=DEFAULT_EMBEDDING_MODEL)
    store.build_index(docs)

    client = create_llm_client(
        provider=args.provider,
        model_name=model_name,
        similarity_threshold=args.threshold,
    )
    pipeline = RAGPipeline(
        vector_store=store,
        llm_client=client,
        top_k=args.top_k,
        similarity_threshold=args.threshold,
    )
    summary = evaluate_pipeline(pipeline)
    report_md = format_markdown_report(
        summary=summary,
        dataset_name=loaded.stats.source_name,
        top_k=args.top_k,
        threshold=args.threshold,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report_md, encoding="utf-8")

    print(f"Dataset: {loaded.stats.source_name} ({loaded.stats.raw_rows} raw -> {loaded.stats.clean_rows} clean)")
    print(f"Provider: {summary.provider} ({summary.model_name})")
    print(f"Hit@{args.top_k}: {summary.hit_at_k_rate * 100:.1f}% | MRR: {summary.mrr:.3f}")
    print(f"Grounded Accuracy: {summary.grounded_accuracy * 100:.1f}% | Refusal Accuracy: {summary.refusal_accuracy * 100:.1f}%")
    print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
