# Real World RAG System (Group 15)

AIML capstone: evidence-grounded question answering with retrieval-augmented generation.
Supervisor: Dr. Manish Shrivastava. Mentors: Gopichand, Lokesh.

## Team
| Member | GitHub | Week 1 focus |
|---|---|---|
| Venkatesh Ginne | venkateshgqai-III | Repo setup, evaluation protocol |
| Swathi Jagannathan | swathi78-jagan | Literature summaries, RAGBench data plan |
| Ashok Kumar Vutukuri | Ashok1K | RGB data and robustness plan |
| Maruthi | prasadkdba | Wang et al. pipeline notes, RECOMP/TILDEv2 checks |

## Layout
- `data/` downloaded datasets and indexes (not committed)
- `src/` ingestion, chunking, retrieval, reranking, generation
- `eval/` metrics, judge, RGB tests, latency profiling
- `app/` FastAPI service and Gradio UI
- `docs/` proposal, notes, paper summaries

## Workflow
1. Never push to `main`. Create a branch: `git checkout -b <name>/<topic>`.
2. Open a pull request. Another member reviews and merges.
3. Never commit keys, `.env` files, datasets or model weights.

## Task 1 retrieval and generation pilot

The pilot searches the distinct documents from one RAGBench split using SQLite FTS5 BM25.
MLX LM runs a quantized Qwen2.5-1.5B-Instruct model locally on Apple silicon.
Each JSONL record contains the question, matching RAGBench row IDs, retrieved documents and their citation labels, and the generated answer.
This smoke test uses library implementations. The assignment's critical implementation and evaluation require independent team work and validation.

Run from the repository root with Apple silicon and `uv` installed.

```sh
mkdir -p data/task1-runtime/tmp
export TMPDIR="$PWD/data/task1-runtime/tmp"
export UV_CACHE_DIR="$PWD/data/task1-runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/data/task1-runtime/python"
export XDG_CACHE_HOME="$PWD/data/task1-runtime/cache"
export HF_HOME="$PWD/data/task1-runtime/hf"
export PYTHONDONTWRITEBYTECODE=1

uv venv --python 3.12 data/task1-runtime/venv
uv pip install --python data/task1-runtime/venv/bin/python mlx-lm==0.32.2 pyarrow==26.0.1
curl --fail --location 'https://huggingface.co/datasets/galileo-ai/ragbench/resolve/refs%2Fconvert%2Fparquet/techqa/test/0000.parquet' \
  --output data/task1-runtime/techqa-test.parquet

data/task1-runtime/venv/bin/python src/task1_pilot.py \
  data/task1-runtime/techqa-test.parquet --top-k 5 --limit 3 \
  > data/task1-runtime/answers.jsonl
```

The first run downloads about 869 MB of model weights. Omit `--limit` to answer every distinct question in the supplied split. The limit affects questions only, so all distinct documents are indexed even for a small pilot. Keep the generated answers and downloads under the ignored `data/` directory.

## Open decisions (owner: team)
- Judge model for correctness and TRACe scoring
- p95 latency target
- Validation sample size
- How insufficient-evidence cases are built
- RECOMP and TILDEv2 checkpoint availability
- No-retrieval baseline
