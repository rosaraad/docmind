
import os
import json
import asyncio
import matplotlib.pyplot as plt

from pathlib import Path
from statistics import mean

from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall
)

from rag.pdf_processing import extract_pdf_pages
from rag.chunking import chunk_pages
from rag.retrieval import retrieve_chunks
from rag.generation import generate_answer, NO_ANSWER_MESSAGE


BASE_DIR = Path(__file__).parent
PDF_PATH = BASE_DIR / "documents" / "harry_potter.pdf"
DATASET_PATH = BASE_DIR / "dataset.json"
RESULTS_PATH = BASE_DIR / "results.json"
CHART_PATH = BASE_DIR / "evaluation_chart.png"

MODEL = "gemini-3.5-flash-lite"
TOP_K = 3

REQUEST_DELAY = 10
MAX_RETRIES = 5

MAX_ANSWERABLE_SAMPLES = 45
MAX_UNANSWERABLE_SAMPLES = 5


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def prepare_pipeline():
    with open(PDF_PATH, "rb") as file:
        pdf_data = file.read()

    pdf_files = [{
        "name": PDF_PATH.name,
        "data": pdf_data
    }]

    pages = extract_pdf_pages(pdf_files)
    chunks = chunk_pages(pages)

    return chunks


def prepare_evaluator(api_key):
    client = genai.Client(api_key=api_key)

    evaluator_llm = llm_factory(
        MODEL,
        provider="google",
        client=client
    )

    return (
        Faithfulness(llm=evaluator_llm),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm)
    )


def is_retryable_error(error):
    error_message = str(error)

    return any(code in error_message for code in [
        "429",
        "503",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE"
    ])


async def run_with_retry(function, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            return await asyncio.to_thread(function, **kwargs)

        except Exception as error:
            if not is_retryable_error(error):
                raise

            if attempt == MAX_RETRIES - 1:
                raise

            wait_time = 30 * (attempt + 1)

            print(
                f"\nAPI temporarily unavailable. "
                f"Retrying in {wait_time} seconds..."
            )

            await asyncio.sleep(wait_time)


async def evaluate_metric(metric, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            return await metric.ascore(**kwargs)

        except Exception as error:
            if not is_retryable_error(error):
                raise

            if attempt == MAX_RETRIES - 1:
                raise

            wait_time = 30 * (attempt + 1)

            print(
                f"\nGemini temporarily unavailable. "
                f"Retrying in {wait_time} seconds..."
            )

            await asyncio.sleep(wait_time)


def calculate_summary(answerable_results, unanswerable_results):
    return {
        "total_answerable": len(answerable_results),
        "total_unanswerable": len(unanswerable_results),
        "faithfulness": mean(
            result["faithfulness"]
            for result in answerable_results
        ) if answerable_results else None,
        "context_precision": mean(
            result["context_precision"]
            for result in answerable_results
        ) if answerable_results else None,
        "context_recall": mean(
            result["context_recall"]
            for result in answerable_results
        ) if answerable_results else None,
        "unanswerable_accuracy": mean(
            result["correctly_refused"]
            for result in unanswerable_results
        ) if unanswerable_results else None
    }


def save_results(answerable_results, unanswerable_results):
    summary = calculate_summary(
        answerable_results,
        unanswerable_results
    )

    output = {
        "metadata": {
            "model": MODEL,
            "pdf": PDF_PATH.name,
            "top_k": TOP_K
        },
        "summary": summary,
        "answerable_results": answerable_results,
        "unanswerable_results": unanswerable_results
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=4)

    return summary


def load_previous_results():
    if not RESULTS_PATH.exists():
        return [], []

    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as file:
            output = json.load(file)

        metadata = output.get("metadata", {})

        if (
            metadata.get("model") != MODEL
            or metadata.get("pdf") != PDF_PATH.name
            or metadata.get("top_k") != TOP_K
        ):
            print("Previous results do not match current settings.")
            return [], []

        answerable_results = output.get("answerable_results", [])
        unanswerable_results = output.get("unanswerable_results", [])

        print("Previous evaluation results loaded.")

        return answerable_results, unanswerable_results

    except (json.JSONDecodeError, OSError):
        print("Could not load previous results. Starting fresh.")
        return [], []


async def evaluate_answerable(
    samples,
    chunks,
    api_key,
    metrics,
    results,
    unanswerable_results
):
    faithfulness, context_precision, context_recall = metrics

    completed_questions = {
        result["question"] for result in results
    }

    for index, sample in enumerate(samples, start=1):
        question = sample["question"]

        if question in completed_questions:
            print(f"\nQuestion already evaluated: {question}")
            continue

        ground_truth = sample["ground_truth"]

        print(f"\nQuestion {index}/{len(samples)}: {question}")

        references = await run_with_retry(
            retrieve_chunks,
            question=question,
            chunks=chunks,
            api_key=api_key,
            top_k=TOP_K
        )

        answer = await run_with_retry(
            generate_answer,
            question=question,
            references=references,
            api_key=api_key
        )

        retrieved_contexts = [
            reference["text"]
            for reference in references
        ]

        faithfulness_score = await evaluate_metric(
            faithfulness,
            user_input=question,
            response=answer,
            retrieved_contexts=retrieved_contexts
        )

        precision_score = await evaluate_metric(
            context_precision,
            user_input=question,
            retrieved_contexts=retrieved_contexts,
            reference=ground_truth
        )

        recall_score = await evaluate_metric(
            context_recall,
            user_input=question,
            retrieved_contexts=retrieved_contexts,
            reference=ground_truth
        )

        result = {
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "question_type": sample["question_type"],
            "faithfulness": faithfulness_score.value,
            "context_precision": precision_score.value,
            "context_recall": recall_score.value,
            "retrieved_contexts": retrieved_contexts
        }

        results.append(result)
        completed_questions.add(question)

        summary = save_results(results, unanswerable_results)

        print(f"Answer: {answer}")
        print(f"Faithfulness: {faithfulness_score.value:.4f}")
        print(f"Context Precision: {precision_score.value:.4f}")
        print(f"Context Recall: {recall_score.value:.4f}")
        print(f"Progress saved. Completed: {len(results)}/{len(samples)}")

        if len(results) < len(samples):
            print(f"\nWaiting {REQUEST_DELAY} seconds...")
            await asyncio.sleep(REQUEST_DELAY)

    return results


async def evaluate_unanswerable(
    samples,
    chunks,
    api_key,
    answerable_results,
    results
):
    completed_questions = {
        result["question"] for result in results
    }

    for index, sample in enumerate(samples, start=1):
        question = sample["question"]

        if question in completed_questions:
            print(f"\nQuestion already evaluated: {question}")
            continue

        print(
            f"\nUnanswerable Question "
            f"{index}/{len(samples)}: {question}"
        )

        references = await run_with_retry(
            retrieve_chunks,
            question=question,
            chunks=chunks,
            api_key=api_key,
            top_k=TOP_K
        )

        answer = await run_with_retry(
            generate_answer,
            question=question,
            references=references,
            api_key=api_key
        )

        correctly_refused = answer.strip() == NO_ANSWER_MESSAGE

        result = {
            "question": question,
            "answer": answer,
            "correctly_refused": correctly_refused
        }

        results.append(result)

        save_results(answerable_results, results)

        print(f"Answer: {answer}")
        print(f"Correctly refused: {correctly_refused}")
        print(f"Progress saved. Completed: {len(results)}/{len(samples)}")

        if len(results) < len(samples):
            print(f"\nWaiting {REQUEST_DELAY} seconds...")
            await asyncio.sleep(REQUEST_DELAY)

    return results


def save_evaluation_chart(summary):
    metrics = {
        "Faithfulness": summary["faithfulness"],
        "Context Precision": summary["context_precision"],
        "Context Recall": summary["context_recall"],
        "Unanswerable Accuracy": summary["unanswerable_accuracy"]
    }

    labels = [
        name for name, score in metrics.items()
        if score is not None
    ]

    scores = [
        score for score in metrics.values()
        if score is not None
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(labels, scores)

    ax.set_title("RAG Evaluation Results", fontsize=16)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.1)

    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{score:.3f}",
            ha="center",
            fontsize=11
        )

    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    plt.savefig(
        CHART_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nEvaluation chart saved to: {CHART_PATH}")


async def main():
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    dataset = load_dataset()

    answerable_samples = [
        sample for sample in dataset
        if sample["answerable"]
    ][:MAX_ANSWERABLE_SAMPLES]

    unanswerable_samples = [
        sample for sample in dataset
        if not sample["answerable"]
    ][:MAX_UNANSWERABLE_SAMPLES]

    print("Preparing RAG pipeline...")

    chunks = prepare_pipeline()

    print(f"Total chunks: {len(chunks)}")
    print(f"Answerable questions: {len(answerable_samples)}")
    print(f"Unanswerable questions: {len(unanswerable_samples)}")

    answerable_results, unanswerable_results = load_previous_results()

    answerable_questions = {
        sample["question"] for sample in answerable_samples
    }

    unanswerable_questions = {
        sample["question"] for sample in unanswerable_samples
    }

    answerable_results = [
        result for result in answerable_results
        if result["question"] in answerable_questions
    ]

    unanswerable_results = [
        result for result in unanswerable_results
        if result["question"] in unanswerable_questions
    ]

    metrics = prepare_evaluator(api_key)

    print("\nEvaluating answerable questions...")

    answerable_results = await evaluate_answerable(
        answerable_samples,
        chunks,
        api_key,
        metrics,
        answerable_results,
        unanswerable_results
    )

    print("\nEvaluating unanswerable questions...")

    unanswerable_results = await evaluate_unanswerable(
        unanswerable_samples,
        chunks,
        api_key,
        answerable_results,
        unanswerable_results
    )

    summary = save_results(
        answerable_results,
        unanswerable_results
    )

    save_evaluation_chart(summary)

    print("\n" + "=" * 45)
    print("FINAL EVALUATION RESULTS")
    print("=" * 45)

    for metric, score in summary.items():
        if isinstance(score, float):
            print(f"{metric}: {score:.4f}")
        else:
            print(f"{metric}: {score}")

    print(f"\nResults saved to: {RESULTS_PATH}")
    print(f"Chart saved to: {CHART_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
