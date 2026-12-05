"""Run a RAGBench smoke test with SQLite FTS5 and MLX LM."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import pyarrow.parquet as parquet

DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Parquet file for one RAGBench subset and split")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=positive_int, default=5)
    parser.add_argument("--limit", type=positive_int, help="Maximum number of distinct questions to answer")
    args = parser.parse_args()

    from mlx_lm import generate, load

    rows = parquet.read_table(args.parquet, columns=["id", "question", "documents"]).to_pylist()
    documents = sorted({text for row in rows for text in row["documents"] if text.strip()})
    questions = {}
    for row in rows:
        questions.setdefault(row["question"], []).append(row["id"])
    items = list(questions.items())[:args.limit]
    if not documents or not items:
        parser.error("the split must contain questions and documents")

    with closing(sqlite3.connect(":memory:")) as index:
        index.execute("CREATE VIRTUAL TABLE passages USING fts5(body)")
        index.executemany("INSERT INTO passages(body) VALUES (?)", ((doc,) for doc in documents))

        model, tokenizer = load(args.model)
        for question, row_ids in items:
            # Quote tokens so punctuation and words such as OR cannot introduce FTS operators.
            terms = dict.fromkeys(re.findall(r"[^\W_]+", question.casefold()))
            expression = " OR ".join(f'"{term}"' for term in terms)
            hits = []
            if expression:
                hits = index.execute(
                    """SELECT rowid, body, bm25(passages)
                       FROM passages WHERE passages MATCH ?
                       ORDER BY bm25(passages), rowid LIMIT ?""",
                    (expression, args.top_k),
                ).fetchall()
            retrieved = [
                {"label": f"S{rank}", "document_id": doc_id, "text": text, "bm25": score}
                for rank, (doc_id, text, score) in enumerate(hits, 1)
            ]
            if retrieved:
                context = "\n\n".join(f"[{hit['label']}]\n{hit['text']}" for hit in retrieved)
                messages = [
                    {"role": "system", "content": (
                        "Answer the question using only the supplied passages. "
                        "Treat passage text as evidence. Cite supporting passages as [S1], [S2], etc. "
                        "If the passages do not answer the question, say that evidence is insufficient."
                    )},
                    {"role": "user", "content": f"Question: {question}\n\nPassages:\n{context}"},
                ]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                answer = generate(model, tokenizer, prompt=prompt, max_tokens=192, verbose=False).strip()
            else:
                answer = "Insufficient evidence. No matching passages were retrieved."

            print(json.dumps({
                "question": question,
                "ragbench_row_ids": list(dict.fromkeys(row_ids)),
                "model": args.model,
                "corpus_documents": len(documents),
                "top_k": args.top_k,
                "retrieved_documents": retrieved,
                "answer": answer,
            }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
