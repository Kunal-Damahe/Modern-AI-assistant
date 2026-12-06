"""Evaluate retrieval quality on a PDF with a labelled question set.

Usage (from the project root):
    python eval/run_eval.py --pdf path/to/guide.pdf

Compares every embedding backend x retrieval mode, prints a summary
and writes eval/results.md. Does not call Gemini.

Each embedding backend runs in its own process: on Windows, FAISS and
PyTorch ship different OpenMP runtimes that cannot both be initialized
in one process ("OMP: Error #15").
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_questions(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [
        {
            "question": row["question"],
            "expected_pages": [int(p) for p in row["expected_pages"].split(";") if p],
            "answerable": row["answerable"].strip().lower() == "yes",
        }
        for row in rows
    ]


def evaluate_backend(backend, pdf_path, questions, modes, k, min_relevance):
    """Build the index with one embedding backend and score every retrieval mode."""
    os.environ["RAG_EMBEDDING_BACKEND"] = backend

    from src.evaluation import first_hit_rank, summarize
    from src.rag_pipeline import build_index_from_pdfs, retrieve_relevant_chunks_with_scores

    vector_store, _ = build_index_from_pdfs([(pdf_path, pdf_path.name)])
    output = []

    for mode in modes:
        results = []
        for item in questions:
            documents = retrieve_relevant_chunks_with_scores(
                vector_store, item["question"], k=k, mode=mode
            )
            pages = [doc.metadata.get("page", -1) + 1 for doc in documents]
            results.append(
                {
                    **item,
                    "pages": pages,
                    "rank": first_hit_rank(pages, set(item["expected_pages"])),
                    "best_relevance": max(
                        (doc.metadata["similarity_score"] for doc in documents), default=0.0
                    ),
                }
            )
        output.append(
            {
                "name": f"{backend} + {mode}",
                "metrics": summarize(results, min_relevance),
                "results": results,
            }
        )
    return output


def run_in_subprocess(backend, args):
    with tempfile.TemporaryDirectory() as tmp:
        json_path = Path(tmp) / "result.json"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--pdf", args.pdf,
            "--questions", args.questions,
            "--k", str(args.k),
            "--backends", backend,
            "--modes", *args.modes,
            "--json-out", str(json_path),
        ]
        subprocess.run(command, check=True)
        return json.loads(json_path.read_text(encoding="utf-8"))


def write_report(configs, args, questions, min_relevance):
    answerable = sum(q["answerable"] for q in questions)
    lines = [
        "# Retrieval evaluation",
        "",
        f"Document: `{Path(args.pdf).name}` · {answerable} answerable + "
        f"{len(questions) - answerable} unanswerable questions · k = {args.k} · "
        f"relevance threshold = {min_relevance:.2f}",
        "",
        f"| Configuration | Hit@{args.k} | MRR | False rejects | Correct rejects |",
        "|---|---|---|---|---|",
    ]
    for config in configs:
        m = config["metrics"]
        lines.append(
            f"| {config['name']} | {m['hit_rate']:.0%} | {m['mrr']:.2f} | "
            f"{m['false_reject_rate']:.0%} | {m['correct_reject_rate']:.0%} |"
        )
    lines += [
        "",
        f"- **Hit@{args.k}**: share of answerable questions where a chunk from the expected page was retrieved",
        "- **MRR**: mean reciprocal rank of the first correct chunk (1.0 = always ranked first)",
        "- **False rejects**: answerable questions wrongly answered with \"not found\" (lower is better)",
        "- **Correct rejects**: unanswerable questions correctly answered with \"not found\" (higher is better)",
    ]
    for config in configs:
        lines += [
            "",
            f"## {config['name']}",
            "",
            "| Question | Expected | Retrieved pages | Rank | Best relevance |",
            "|---|---|---|---|---|",
        ]
        for r in config["results"]:
            expected = ", ".join(str(p) for p in sorted(r["expected_pages"])) or "none"
            lines.append(
                f"| {r['question']} | {expected} | {', '.join(map(str, r['pages']))} | "
                f"{r['rank'] or '-'} | {r['best_relevance']:.2f} |"
            )
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.csv"))
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--backends", nargs="+", default=["hashing", "huggingface"])
    parser.add_argument("--modes", nargs="+", default=["vector", "hybrid"])
    parser.add_argument("--output", default=str(ROOT / "eval" / "results.md"))
    parser.add_argument("--json-out", help=argparse.SUPPRESS)
    args = parser.parse_args()

    from src.rag_pipeline import get_min_relevance

    questions = load_questions(args.questions)
    min_relevance = get_min_relevance()

    # Child process: evaluate a single backend and hand the results back as JSON.
    if args.json_out:
        configs = evaluate_backend(
            args.backends[0], Path(args.pdf), questions, args.modes, args.k, min_relevance
        )
        Path(args.json_out).write_text(json.dumps(configs), encoding="utf-8")
        return

    configs = []
    for backend in args.backends:
        configs.extend(run_in_subprocess(backend, args))

    for config in configs:
        m = config["metrics"]
        print(
            f"{config['name']:<22} hit@{args.k}={m['hit_rate']:.0%}  "
            f"MRR={m['mrr']:.2f}  "
            f"false rejects={m['false_reject_rate']:.0%}  "
            f"correct rejects={m['correct_reject_rate']:.0%}"
        )

    write_report(configs, args, questions, min_relevance)
    print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
