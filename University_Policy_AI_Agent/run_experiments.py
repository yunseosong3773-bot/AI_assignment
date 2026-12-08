from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from policy_rag import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    ask_ollama_policy_agent,
    build_vector_store,
    extract_pdf_pages,
    retrieve_relevant_chunks,
    split_into_chunks,
)

TEST_QUESTIONS = [
    {"id": "Q1", "in_pdf": True, "question": "What is the attendance policy and maximum allowed absence percentage?"},
    {"id": "Q2", "in_pdf": True, "question": "What happens if a student misses 50% or more of classes even with extenuating circumstances?"},
    {"id": "Q3", "in_pdf": True, "question": "How can a student withdraw from a course and what is the first-week deadline?"},
    {"id": "Q4", "in_pdf": True, "question": "What grade is given when a withdrawal is approved versus stopping attendance without approval?"},
    {"id": "Q5", "in_pdf": True, "question": "Can a student appeal a grading decision, and what is the deadline to file an appeal?"},
    {"id": "Q6", "in_pdf": True, "question": "Who must students notify when they will miss a class, and what documentation is required for illness?"},
    {"id": "Q7", "in_pdf": True, "question": "Who decides on replacement work, extensions, or missed exams after an absence?"},
    {"id": "Q8", "in_pdf": True, "question": "Can students continue attending classes while waiting for a grade appeal outcome?"},
    {"id": "Q9", "in_pdf": False, "question": "What is the university's policy on keeping pets in student dormitories?"},
    {"id": "Q10", "in_pdf": False, "question": "How much does a campus parking permit cost per semester?"},
]


def run_experiment_1(pdf_path: str | Path, out_csv: str = "exp1_accuracy.csv") -> pd.DataFrame:
    pages = extract_pdf_pages(pdf_path)
    chunks = split_into_chunks(pages, chunk_size=180, chunk_overlap=35, unit="words")
    store, _ = build_vector_store(
        chunks=chunks,
        embed_model=DEFAULT_EMBED_MODEL,
        persist_directory="./chroma_exp1",
        collection_name="exp1_col",
        rebuild=True,
    )

    records = []
    for item in TEST_QUESTIONS:
        docs, _ = retrieve_relevant_chunks(store, item["question"], top_k=3)
        res = ask_ollama_policy_agent(item["question"], docs, llm_model=DEFAULT_LLM_MODEL)
        records.append(
            {
                "id": item["id"],
                "in_pdf": item["in_pdf"],
                "question": item["question"],
                "retrieved_pages": ", ".join(str(p) for p in res["pages"]),
                "response_time_sec": round(res["response_time_sec"], 2),
                "llm_answer": res["answer"],
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved Experiment 1 results -> {out_csv}")
    return df


def run_experiment_2(pdf_path: str | Path, out_csv: str = "exp2_chunk_size.csv") -> pd.DataFrame:
    pages = extract_pdf_pages(pdf_path)
    subset = [q["question"] for q in TEST_QUESTIONS[:5]]
    rows = []

    for c_size, c_overlap in [(100, 20), (200, 40)]:
        chunks = split_into_chunks(pages, chunk_size=c_size, chunk_overlap=c_overlap, unit="words")
        store, build_sec = build_vector_store(
            chunks=chunks,
            embed_model=DEFAULT_EMBED_MODEL,
            persist_directory=f"./chroma_exp2_{c_size}",
            collection_name=f"exp2_{c_size}",
            rebuild=True,
        )

        latencies = []
        for q in subset:
            t0 = time.perf_counter()
            docs, _ = retrieve_relevant_chunks(store, q, top_k=3)
            _ = ask_ollama_policy_agent(q, docs, llm_model=DEFAULT_LLM_MODEL)
            latencies.append(time.perf_counter() - t0)

        rows.append(
            {
                "chunk_size": c_size,
                "chunk_overlap": c_overlap,
                "num_chunks": len(chunks),
                "build_time_sec": round(build_sec, 2),
                "avg_response_time_sec": round(sum(latencies) / len(latencies), 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved Experiment 2 results -> {out_csv}")
    print(df.to_string(index=False))
    return df


def run_experiment_3(pdf_path: str | Path, out_csv: str = "exp3_top_k.csv") -> pd.DataFrame:
    pages = extract_pdf_pages(pdf_path)
    chunks = split_into_chunks(pages, chunk_size=180, chunk_overlap=35, unit="words")
    store, _ = build_vector_store(
        chunks=chunks,
        embed_model=DEFAULT_EMBED_MODEL,
        persist_directory="./chroma_exp3",
        collection_name="exp3_col",
        rebuild=True,
    )

    rows = []
    for k in [2, 5]:
        for item in TEST_QUESTIONS[:5]:
            docs, _ = retrieve_relevant_chunks(store, item["question"], top_k=k)
            res = ask_ollama_policy_agent(item["question"], docs, llm_model=DEFAULT_LLM_MODEL)
            rows.append(
                {
                    "top_k": k,
                    "id": item["id"],
                    "question": item["question"],
                    "retrieved_pages": ", ".join(str(p) for p in res["pages"]),
                    "response_time_sec": round(res["response_time_sec"], 2),
                    "answer": res["answer"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved Experiment 3 results -> {out_csv}")
    return df


if __name__ == "__main__":
    sample_pdf = "luc-shb.pdf"
    if Path(sample_pdf).exists():
        run_experiment_1(sample_pdf)
        run_experiment_2(sample_pdf)
        run_experiment_3(sample_pdf)
    else:
        print(f"'{sample_pdf}' not found. Place your policy PDF in the working directory first.")