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

## Open decisions (owner: team)
- Judge model for correctness and TRACe scoring
- p95 latency target
- Validation sample size
- How insufficient-evidence cases are built
- RECOMP and TILDEv2 checkpoint availability
- No-retrieval baseline
