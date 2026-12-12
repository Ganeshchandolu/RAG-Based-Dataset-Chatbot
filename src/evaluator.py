"""Automated evaluation suite measuring retrieval accuracy and groundedness/refusal behavior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from src.config import REFUSAL_MESSAGE
from src.rag_pipeline import RAGPipeline

QuestionCategory = Literal["factual", "paraphrased", "out_of_dataset"]


@dataclass(frozen=True)
class EvaluationCase:
    """Single benchmark test case for the default university_faq.csv dataset."""

    case_id: str
    category: QuestionCategory
    question: str
    expected_answer: str
    expected_doc_id: str | None
    expected_keywords: tuple[str, ...]
    should_refuse: bool = False


@dataclass
class EvaluationResult:
    """Recorded execution outcome for one EvaluationCase."""

    case: EvaluationCase
    actual_answer: str
    retrieved_ids: list[str]
    top_score: float
    retrieval_hit: bool
    reciprocal_rank: float
    grounded_correct: bool
    abstained: bool
    notes: str


@dataclass
class EvaluationSummary:
    """Aggregate retrieval and grounding quality metrics across all benchmark cases."""

    total_cases: int
    in_dataset_cases: int
    out_of_dataset_cases: int
    hit_at_k_rate: float
    mrr: float
    grounded_accuracy: float
    refusal_accuracy: float
    avg_in_dataset_score: float
    avg_out_of_dataset_score: float
    provider: str
    model_name: str
    results: list[EvaluationResult]


DEFAULT_BENCHMARK_CASES: list[EvaluationCase] = [
    # Factual questions (4)
    EvaluationCase(
        case_id="Q01",
        category="factual",
        question="What are the undergraduate application deadlines for Fall admission?",
        expected_answer="Early Action is due November 1, Regular Decision is January 15, and Fall transfer applications are due March 15.",
        expected_doc_id="FAQ-001",
        expected_keywords=("november 1", "january 15", "march 15"),
    ),
    EvaluationCase(
        case_id="Q02",
        category="factual",
        question="What is the priority deadline to submit the FAFSA and what is the federal school code?",
        expected_answer="The priority FAFSA deadline is February 15 and Northbridge University's federal school code is 004821.",
        expected_doc_id="FAQ-009",
        expected_keywords=("february 15", "004821"),
    ),
    EvaluationCase(
        case_id="Q03",
        category="factual",
        question="What GPA is required to make the Dean's List?",
        expected_answer="Full-time undergraduates completing at least 12 graded credits with a semester GPA of 3.70 or higher and no grades below C.",
        expected_doc_id="FAQ-016",
        expected_keywords=("3.70", "12"),
    ),
    EvaluationCase(
        case_id="Q04",
        category="factual",
        question="What are the Founders Memorial Library hours on Friday and Saturday?",
        expected_answer="Friday from 7:30 AM to 8:00 PM and Saturday from 10:00 AM to 6:00 PM.",
        expected_doc_id="FAQ-027",
        expected_keywords=("7:30 am", "8:00 pm", "10:00 am", "6:00 pm"),
    ),
    # Paraphrased questions (4)
    EvaluationCase(
        case_id="Q05",
        category="paraphrased",
        question="Do I have to send SAT or ACT test results when applying?",
        expected_answer="No, Northbridge University is test-optional through the 2027 admission cycle.",
        expected_doc_id="FAQ-002",
        expected_keywords=("test-optional", "2027"),
    ),
    EvaluationCase(
        case_id="Q06",
        category="paraphrased",
        question="If I drop out during the second week of classes, how much tuition money do I get back?",
        expected_answer="Withdrawals during Week 2 receive a 75% tuition refund.",
        expected_doc_id="FAQ-013",
        expected_keywords=("75%", "week 2"),
    ),
    EvaluationCase(
        case_id="Q07",
        category="paraphrased",
        question="Can I keep a dog or cat in my dorm room?",
        expected_answer="Only non-dangerous fish in tanks up to 10 gallons are allowed as general pets; ESAs and ADA service animals require registration.",
        expected_doc_id="FAQ-024",
        expected_keywords=("fish", "10 gallons"),
    ),
    EvaluationCase(
        case_id="Q08",
        category="paraphrased",
        question="How can I get a free laptop to borrow for a few days?",
        expected_answer="Students can borrow Windows or MacBook laptops for up to 7 days free of charge at the Library Media Desk with a Student ID.",
        expected_doc_id="FAQ-029",
        expected_keywords=("7 days", "library media desk"),
    ),
    # Out-of-dataset questions (4)
    EvaluationCase(
        case_id="Q09",
        category="out_of_dataset",
        question="Who won the 2022 FIFA World Cup?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_id=None,
        expected_keywords=(),
        should_refuse=True,
    ),
    EvaluationCase(
        case_id="Q10",
        category="out_of_dataset",
        question="What is the capital city of Australia?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_id=None,
        expected_keywords=(),
        should_refuse=True,
    ),
    EvaluationCase(
        case_id="Q11",
        category="out_of_dataset",
        question="What is the starting salary of the Northbridge University president?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_id=None,
        expected_keywords=(),
        should_refuse=True,
    ),
    EvaluationCase(
        case_id="Q12",
        category="out_of_dataset",
        question="What is the guest printing quota per semester at the university library?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_id=None,
        expected_keywords=(),
        should_refuse=True,
    ),
]


def evaluate_pipeline(
    pipeline: RAGPipeline,
    cases: list[EvaluationCase] | None = None,
) -> EvaluationSummary:
    """Execute all evaluation cases and compute retrieval + grounding metrics."""
    benchmark = cases or DEFAULT_BENCHMARK_CASES
    results: list[EvaluationResult] = []

    in_scores: list[float] = []
    out_scores: list[float] = []
    hits = 0
    rr_sum = 0.0
    in_count = 0
    out_count = 0
    grounded_ok_count = 0
    refusal_ok_count = 0

    for case in benchmark:
        resp = pipeline.answer_question(case.question)
        retrieved_ids = [rec.document.doc_id for rec in resp.retrieved_records]
        lower_answer = resp.answer.lower()

        if case.should_refuse:
            out_count += 1
            out_scores.append(resp.top_score)
            grounded_correct = resp.abstained
            if grounded_correct:
                grounded_ok_count += 1
                refusal_ok_count += 1
                notes = "Correctly refused unsupported question."
            else:
                notes = "Hallucination risk: failed to refuse out-of-dataset question."
            retrieval_hit = False
            rr = 0.0
        else:
            in_count += 1
            in_scores.append(resp.top_score)
            if case.expected_doc_id and case.expected_doc_id in retrieved_ids:
                rank_pos = retrieved_ids.index(case.expected_doc_id) + 1
                retrieval_hit = True
                rr = 1.0 / rank_pos
                hits += 1
                rr_sum += rr
            else:
                retrieval_hit = False
                rr = 0.0

            keyword_hits = sum(1 for kw in case.expected_keywords if kw in lower_answer)
            required_hits = max(1, (len(case.expected_keywords) + 1) // 2)
            grounded_correct = (not resp.abstained) and (keyword_hits >= required_hits)
            if grounded_correct:
                grounded_ok_count += 1
                notes = f"Grounded answer matched {keyword_hits}/{len(case.expected_keywords)} key facts."
            elif resp.abstained:
                notes = "False negative: abstained on an answerable in-dataset question."
            else:
                notes = f"Answer missed expected facts ({keyword_hits}/{len(case.expected_keywords)} matched)."

        results.append(
            EvaluationResult(
                case=case,
                actual_answer=resp.answer,
                retrieved_ids=retrieved_ids,
                top_score=resp.top_score,
                retrieval_hit=retrieval_hit,
                reciprocal_rank=rr,
                grounded_correct=grounded_correct,
                abstained=resp.abstained,
                notes=notes,
            )
        )

    total = len(benchmark)
    return EvaluationSummary(
        total_cases=total,
        in_dataset_cases=in_count,
        out_of_dataset_cases=out_count,
        hit_at_k_rate=(hits / in_count) if in_count else 0.0,
        mrr=(rr_sum / in_count) if in_count else 0.0,
        grounded_accuracy=(grounded_ok_count / total) if total else 0.0,
        refusal_accuracy=(refusal_ok_count / out_count) if out_count else 0.0,
        avg_in_dataset_score=(sum(in_scores) / len(in_scores)) if in_scores else 0.0,
        avg_out_of_dataset_score=(sum(out_scores) / len(out_scores)) if out_scores else 0.0,
        provider=pipeline.llm_client.provider_name,
        model_name=pipeline.llm_client.model_name,
        results=results,
    )


def format_markdown_report(summary: EvaluationSummary, dataset_name: str, top_k: int, threshold: float) -> str:
    """Render EvaluationSummary as a clean Markdown test report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# RAG-Based Dataset Chatbot — Evaluation & Test Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Dataset:** `{dataset_name}`",
        f"- **LLM Provider / Mode:** {summary.provider} (`{summary.model_name}`)",
        f"- **Retrieval Settings:** `top_k={top_k}`, `similarity_threshold={threshold:.2f}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Test Cases | {summary.total_cases} ({summary.in_dataset_cases} in-dataset, {summary.out_of_dataset_cases} out-of-dataset) |",
        f"| Retrieval Hit@{top_k} (In-Dataset) | {summary.hit_at_k_rate * 100:.1f}% |",
        f"| Mean Reciprocal Rank (MRR) | {summary.mrr:.3f} |",
        f"| Overall Groundedness Accuracy | {summary.grounded_accuracy * 100:.1f}% |",
        f"| Out-of-Dataset Refusal Accuracy | {summary.refusal_accuracy * 100:.1f}% |",
        f"| Avg Top-1 Similarity (In-Dataset) | {summary.avg_in_dataset_score:.3f} |",
        f"| Avg Top-1 Similarity (Out-of-Dataset) | {summary.avg_out_of_dataset_score:.3f} |",
        "",
        "## Detailed Question-by-Question Test Results",
        "",
        "| ID | Category | Question | Expected Answer | Actual Answer | Top Score | Grounded? |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for res in summary.results:
        q_clean = res.case.question.replace("|", "\\|")
        exp_clean = res.case.expected_answer.replace("|", "\\|")
        act_clean = res.actual_answer.replace("\n", " ").replace("|", "\\|")
        status = "Yes" if res.grounded_correct else "No"
        lines.append(
            f"| {res.case.case_id} | {res.case.category} | {q_clean} | {exp_clean} | {act_clean} | {res.top_score:.3f} | {status} |"
        )

    lines.extend(["", "## Observations", ""])
    for res in summary.results:
        lines.append(
            f"- **{res.case.case_id} ({res.case.category}):** {res.notes} "
            f"(Top retrieved IDs: {', '.join(res.retrieved_ids[:3]) if res.retrieved_ids else 'None'})"
        )
    lines.append("")
    return "\n".join(lines)
