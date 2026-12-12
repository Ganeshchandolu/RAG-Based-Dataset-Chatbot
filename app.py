"""Streamlit UI for the RAG-Based Dataset Chatbot."""

from __future__ import annotations

import hashlib
import os
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import (
    DEFAULT_CSV_DATASET,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_JSON_DATASET,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    GROQ_MODELS,
    HUGGINGFACE_MODELS,
    OLLAMA_MODELS,
    REFUSAL_MESSAGE,
)
from src.data_loader import LoadedDataset, load_and_clean_dataset
from src.document_builder import build_documents
from src.evaluator import DEFAULT_BENCHMARK_CASES, evaluate_pipeline, format_markdown_report
from src.llm_client import create_llm_client, list_ollama_models
from src.rag_pipeline import RAGPipeline, RAGResponse
from src.vector_store import FaissVectorStore

load_dotenv()

st.set_page_config(
    page_title="RAG Dataset Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBEDDING_OPTIONS = [
    DEFAULT_EMBEDDING_MODEL,
    "BAAI/bge-small-en-v1.5",
    "paraphrase-MiniLM-L6-v2",
]


@st.cache_resource(show_spinner="Loading embedding model and building FAISS index...")
def build_cached_store(
    dataset_signature: str,
    df_json: str,
    embedding_model_name: str,
) -> FaissVectorStore:
    """Build and cache the FAISS vector index for a dataset + embedding model pair."""
    df = pd.read_json(BytesIO(df_json.encode("utf-8")), orient="split", dtype=False)
    # Ensure string consistency after JSON round-trip
    for col in df.columns:
        df[col] = df[col].astype(str)
    documents = build_documents(df)
    store = FaissVectorStore(embedding_model_name=embedding_model_name)
    store.build_index(documents)
    return store


def _load_selected_dataset(
    dataset_choice: str,
    uploaded_file,
) -> tuple[LoadedDataset | None, str]:
    """Load the active dataset from built-in presets or user upload."""
    if dataset_choice == "Northbridge University FAQ (CSV)":
        loaded = load_and_clean_dataset(DEFAULT_CSV_DATASET)
        sig = f"builtin_csv:{DEFAULT_CSV_DATASET.stat().st_mtime_ns}"
        return loaded, sig

    if dataset_choice == "University Courses Catalog (JSON)":
        loaded = load_and_clean_dataset(DEFAULT_JSON_DATASET)
        sig = f"builtin_json:{DEFAULT_JSON_DATASET.stat().st_mtime_ns}"
        return loaded, sig

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else "csv"
        loaded = load_and_clean_dataset(
            BytesIO(raw_bytes),
            source_name=uploaded_file.name,
            file_format=ext,
        )
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        return loaded, f"upload:{uploaded_file.name}:{digest}"

    return None, ""


def _render_retrieved_sources(resp: RAGResponse) -> None:
    """Render retrieved dataset rows, similarity scores, and citations."""
    if resp.citations:
        st.caption("**Citations:** " + " · ".join(f"`{cid}`" for cid in resp.citations))

    if not resp.retrieved_records:
        return

    with st.expander(f"Retrieved Context ({len(resp.retrieved_records)} records | Top Similarity: {resp.top_score:.3f})"):
        for rec in resp.retrieved_records:
            score_clamped = max(0.0, min(1.0, rec.score))
            col_left, col_right = st.columns([3, 1])
            with col_left:
                st.markdown(f"**#{rec.rank} · `{rec.document.doc_id}`**")
            with col_right:
                st.markdown(f"Similarity: **`{rec.score:.4f}`**")
            st.progress(score_clamped)
            meta_display = {
                k: v
                for k, v in rec.document.metadata.items()
                if k not in {"doc_id", "row_number"}
            }
            st.json(meta_display, expanded=False)


def _render_assistant_message(msg: dict) -> None:
    """Display an assistant turn with grounding badge and expandable sources."""
    resp: RAGResponse | None = msg.get("rag_response")
    if resp is not None:
        if resp.abstained:
            st.warning("Out-of-Dataset / Unsupported — Strictly Refused", icon="🛡️")
        else:
            st.success(f"Grounded Answer · {resp.provider} ({resp.model_name})", icon="✅")
    st.markdown(msg["content"])
    if resp is not None:
        _render_retrieved_sources(resp)


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    st.title("🎓 RAG-Based Dataset Chatbot")
    st.caption(
        "Answers user questions **strictly** from the active CSV/JSON dataset using "
        "Sentence-Transformers embeddings, FAISS vector search, and grounded open-weight LLMs."
    )

    with st.sidebar:
        st.header("1. Dataset Configuration")
        dataset_choice = st.selectbox(
            "Select Dataset Source",
            options=[
                "Northbridge University FAQ (CSV)",
                "University Courses Catalog (JSON)",
                "Upload Your Own CSV / JSON",
            ],
        )
        uploaded_file = None
        if dataset_choice == "Upload Your Own CSV / JSON":
            uploaded_file = st.file_uploader(
                "Upload CSV or JSON file",
                type=["csv", "json", "jsonl"],
                help="Empty and duplicate rows are automatically cleaned before indexing.",
            )

        try:
            loaded_dataset, dataset_sig = _load_selected_dataset(dataset_choice, uploaded_file)
        except Exception as exc:
            st.error(f"Failed to load dataset: {exc}")
            loaded_dataset, dataset_sig = None, ""

        if loaded_dataset is not None:
            stats = loaded_dataset.stats
            with st.expander("Dataset Cleaning Report", expanded=True):
                c1, c2 = st.columns(2)
                c1.metric("Raw Rows", stats.raw_rows)
                c2.metric("Clean Rows", stats.clean_rows)
                c3, c4 = st.columns(2)
                c3.metric("Duplicates Removed", stats.duplicate_rows_removed)
                c4.metric(
                    "Missing/Empty Removed",
                    stats.empty_rows_removed + stats.missing_required_rows_removed,
                )

        st.divider()
        st.header("2. Embeddings & Retrieval")
        embedding_model = st.selectbox("Embedding Model", options=EMBEDDING_OPTIONS, index=0)
        top_k = st.slider("Top-k Retrieved Records", min_value=1, max_value=8, value=DEFAULT_TOP_K)
        similarity_threshold = st.slider(
            "Min Similarity Threshold",
            min_value=0.0,
            max_value=0.80,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.05,
            help="Queries whose best match scores below this threshold are refused without calling the LLM.",
        )

        st.divider()
        st.header("3. LLM Provider")
        default_provider_idx = 0 if os.getenv("GROQ_API_KEY") else 3
        provider = st.selectbox(
            "Provider",
            options=["Groq", "Ollama", "Hugging Face", "Offline Extractive (No LLM)"],
            index=default_provider_idx,
            help="Use Groq, Ollama, or Hugging Face for open-weight LLM generation, or Offline Extractive for no-key testing.",
        )

        api_key = None
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        if provider == "Groq":
            model_name = st.selectbox("Groq Model", options=GROQ_MODELS, index=0)
            env_groq = os.getenv("GROQ_API_KEY", "")
            api_key = st.text_input(
                "Groq API Key",
                value=env_groq,
                type="password",
                placeholder="gsk_...",
                help="Reads GROQ_API_KEY from .env automatically if configured.",
            )
        elif provider == "Ollama":
            ollama_url = st.text_input("Ollama Base URL", value=ollama_url)
            detected_models = list_ollama_models(ollama_url)
            model_options = detected_models if detected_models else OLLAMA_MODELS
            model_name = st.selectbox("Ollama Model", options=model_options, index=0)
            if not detected_models:
                st.caption("Ollama server not detected locally; start with `ollama serve`.")
        elif provider == "Hugging Face":
            model_name = st.selectbox("Hugging Face Model", options=HUGGINGFACE_MODELS, index=0)
            env_hf = os.getenv("HF_TOKEN", "") or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
            api_key = st.text_input(
                "Hugging Face Token",
                value=env_hf,
                type="password",
                placeholder="hf_...",
            )
        else:
            model_name = "extractive-grounded-v1"
            st.info(
                "Running in **Offline Extractive Mode** (no external API key required). "
                "Switch to Groq, Ollama, or Hugging Face for full LLM generation."
            )

        temperature = st.slider("LLM Temperature", min_value=0.0, max_value=0.5, value=0.0, step=0.05)

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if loaded_dataset is None:
        st.info("Upload a CSV or JSON file in the sidebar to build the vector index and start chatting.")
        return

    df_json = loaded_dataset.dataframe.to_json(orient="split")
    vector_store = build_cached_store(dataset_sig, df_json, embedding_model)

    llm_client = create_llm_client(
        provider=provider,
        model_name=model_name,
        api_key=api_key,
        ollama_base_url=ollama_url,
        temperature=temperature,
        similarity_threshold=similarity_threshold,
    )
    pipeline = RAGPipeline(
        vector_store=vector_store,
        llm_client=llm_client,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )

    tab_chat, tab_explorer, tab_eval = st.tabs(
        ["💬 Chatbot", "📊 Dataset Explorer", "🧪 Evaluation Lab"]
    )

    with tab_chat:
        if dataset_choice == "Northbridge University FAQ (CSV)":
            st.markdown("**Quick Test Prompts** *(click to test factual, paraphrased, and out-of-dataset behavior)*:")
            q_cols = st.columns(3)
            sample_prompts = [
                ("Factual: Fall deadlines", "What are the undergraduate application deadlines for Fall admission?"),
                ("Paraphrased: Drop refund", "If I withdraw in Week 2 of classes, what percentage of tuition is refunded?"),
                ("Out-of-dataset: World Cup", "Who won the 2022 FIFA World Cup?"),
            ]
            for col, (label, prompt_text) in zip(q_cols, sample_prompts):
                if col.button(label, use_container_width=True):
                    st.session_state.pending_question = prompt_text

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    _render_assistant_message(msg)
                else:
                    st.markdown(msg["content"])

        typed_input = st.chat_input("Ask a question about the loaded dataset...")
        active_question = typed_input or st.session_state.pending_question
        if active_question:
            st.session_state.pending_question = None
            st.session_state.messages.append({"role": "user", "content": active_question})
            with st.chat_message("user"):
                st.markdown(active_question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving context and generating grounded response..."):
                    try:
                        rag_resp = pipeline.answer_question(active_question)
                        assistant_msg = {
                            "role": "assistant",
                            "content": rag_resp.answer,
                            "rag_response": rag_resp,
                        }
                        _render_assistant_message(assistant_msg)
                        st.session_state.messages.append(assistant_msg)
                    except Exception as exc:
                        err_text = f"LLM request failed: {exc}"
                        st.error(err_text)
                        st.session_state.messages.append({"role": "assistant", "content": err_text})

    with tab_explorer:
        stats = loaded_dataset.stats
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Active Records", stats.clean_rows)
        m2.metric("Columns", len(stats.columns))
        m3.metric("FAISS Index Vectors", vector_store.size)
        m4.metric("Embedding Dimension", vector_store.dimension)

        search_filter = st.text_input("Filter records by keyword", placeholder="e.g., FAFSA, library, parking...")
        view_df = loaded_dataset.dataframe
        if search_filter.strip():
            mask = view_df.apply(
                lambda r: r.str.contains(search_filter.strip(), case=False, na=False).any(),
                axis=1,
            )
            view_df = view_df[mask]

        st.dataframe(view_df, use_container_width=True, hide_index=True)

        if "category" in loaded_dataset.dataframe.columns:
            st.subheader("Records by Category")
            cat_counts = loaded_dataset.dataframe["category"].value_counts()
            st.bar_chart(cat_counts)
        elif "department" in loaded_dataset.dataframe.columns:
            st.subheader("Records by Department")
            dept_counts = loaded_dataset.dataframe["department"].value_counts()
            st.bar_chart(dept_counts)

    with tab_eval:
        st.subheader("Retrieval & Groundedness Benchmark")
        st.markdown(
            f"Runs **{len(DEFAULT_BENCHMARK_CASES)} curated questions** (factual, paraphrased, and out-of-dataset) "
            "against the active retrieval + LLM configuration and verifies strict no-hallucination behavior."
        )
        if dataset_choice != "Northbridge University FAQ (CSV)":
            st.warning("Switch the dataset selector to **Northbridge University FAQ (CSV)** to run the built-in benchmark.")
        else:
            if st.button("Run Evaluation Suite", type="primary"):
                with st.spinner("Running 12-question RAG evaluation..."):
                    try:
                        summary = evaluate_pipeline(pipeline)
                        st.session_state["last_eval_summary"] = summary
                    except Exception as exc:
                        st.error(f"Evaluation failed: {exc}")

            summary = st.session_state.get("last_eval_summary")
            if summary is not None:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric(f"Retrieval Hit@{top_k}", f"{summary.hit_at_k_rate * 100:.1f}%")
                k2.metric("MRR", f"{summary.mrr:.3f}")
                k3.metric("Grounded Accuracy", f"{summary.grounded_accuracy * 100:.1f}%")
                k4.metric("Out-of-Dataset Refusal", f"{summary.refusal_accuracy * 100:.1f}%")

                rows = [
                    {
                        "ID": r.case.case_id,
                        "Category": r.case.category,
                        "Question": r.case.question,
                        "Top Score": round(r.top_score, 3),
                        "Retrieval Hit": "N/A" if r.case.should_refuse else ("Yes" if r.retrieval_hit else "No"),
                        "Grounded?": "Pass" if r.grounded_correct else "Fail",
                        "Actual Answer": r.actual_answer,
                        "Notes": r.notes,
                    }
                    for r in summary.results
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                report_md = format_markdown_report(
                    summary,
                    dataset_name=loaded_dataset.stats.source_name,
                    top_k=top_k,
                    threshold=similarity_threshold,
                )
                st.download_button(
                    "Download Markdown Test Report",
                    data=report_md,
                    file_name="test_report.md",
                    mime="text/markdown",
                )


if __name__ == "__main__":
    main()
