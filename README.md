# EvidenceOps

**Answers questions about factory procedures and inspection records, and refuses when the evidence is not there.** Runs on one computer, in English and Traditional Chinese.

[![Checks](https://github.com/manideepreddyyanala4-svg/LLM-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/manideepreddyyanala4-svg/LLM-RAG/actions/workflows/ci.yml)

A learning and portfolio project, built with AI assistance. It is not used in a real factory.

![Searching in Chinese](docs/dashboard.png)

## The problem

A camera line starts to reject more parts after a new model is installed. The answer is spread over procedures in two languages, inspection counts and deployment records. A chatbot that guesses one threshold can send the investigation the wrong way. So here:

1. Every claim needs a source and an exact quote. Python checks both, and every number.
2. A second model call checks that the source supports the claim. If any check fails, the answer is withheld.
3. The agent may use four tools. Python decides which step is allowed, not the model.
4. Only a person can approve an incident ticket, and never their own.

## How it works

```mermaid
flowchart LR
    D[dashboard.html] --> A[api.py<br/>login, roles, limits]
    A --> S[search.py<br/>BM25 + vectors, merged]
    A --> L[llm.py<br/>answer and checks]
    A --> G[agent.py<br/>6 steps at most]
    G -->|MCP, separate process| T[agent.py<br/>4 tools]
    T --> S
    L --> S
    S --> O[Ollama on 127.0.0.1]
    L --> O
    S --> B[db.py<br/>5 SQLite files]
    S -.optional.-> P[(PostgreSQL<br/>pgvector)]
    I[ingest.py<br/>text, PDF, CSV] --> B
```

| File | What it does |
|---|---|
| `config.py` | Every setting |
| `main.py` | The command line |
| `evaluate.py` | Recall@5, MRR, nDCG, answer groups, filter test, load test |
| `agent.py` | The four tools and the bounded agent |
| `llm.py` | Filter for hidden orders, prompt, checks, refusal |
| `db.py` | SQLite, backup, optional pgvector |
| `search.py` | Terms, BM25, vectors, merging, reranking |
| `ingest.py` | Files to passages, calculations, UCI data |
| `api.py` | Web API, login, roles, limits |
| `test_core.py`, `test_api_agent.py`, `test_ui.py` | Tests |

No two files import each other, so you can read them one at a time, starting at the top of this list.

## Run it

You need Python 3.14. On Linux and macOS write `.venv/bin/python` instead of `.venv\Scripts\python`.

```powershell
git clone https://github.com/manideepreddyyanala4-svg/LLM-RAG.git
cd LLM-RAG
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                          # no setup needed
.venv\Scripts\python main.py demo                       # made-up demo files
.venv\Scripts\python main.py add-user olga operator     # asks for a password
.venv\Scripts\python main.py add-user anna approver
.venv\Scripts\python main.py serve                      # http://127.0.0.1:8000
```

Search, documents, tickets and the calculated report work without AI.

**With AI.** Install [Ollama](https://ollama.com) 0.31.2 or newer, then:

```powershell
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
$env:EVIDENCEOPS_AI_ENABLED = "1"
.venv\Scripts\python main.py eval
.venv\Scripts\python main.py serve
```

The two downloads are about 4 GB and were chosen to fit together in 8 GB of GPU memory.

**With Docker:** `docker compose up --build`. The image runs as a normal user, on 127.0.0.1 only.

**Reranking (optional):** start `llama-server -hf ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF --reranking --port 8012` from llama.cpp and set `EVIDENCEOPS_RERANK_MODEL=qwen3-reranker`. Ollama has no reranking endpoint.

All settings are in [.env.example](.env.example). In development the API is documented at `/docs`.

## Who may do what

| Role | Read, search, ask | Upload, prepare tickets | Decide on tickets | Create users |
|---|---|---|---|---|
| viewer | yes | | | |
| operator | yes | yes | | |
| approver | yes | | yes, but not on their own | |
| admin | yes | | | yes |

Passwords are hashed with scrypt. A login gives a random token, and only its hash is stored. The token is checked in the database on every request, so logging out or changing a role works at once. That is also why it is not a JWT.

## Measured results

Measured on 25 December 2026 on a laptop (Ryzen 7 260, Windows 11, Python 3.14.4).

| What | Result |
|---|---|
| Tests | 250 pass and 3 are skipped on a fresh clone. All 253 pass with PostgreSQL and the UCI files present |
| Coverage, lines and branches | 95% |
| BM25 search on 22 questions | Recall@5 0.652, MRR 0.830, nDCG@5 0.673 |
| Filter for hidden orders | 30 of 32 attacks found, 0 of 28 normal passages blocked. Before I fixed one rule on this same set: 1 of 28 blocked |
| Search API, 1 / 10 / 50 users at once | p95 14.5 / 73.1 / 267.5 ms, no errors. Client and server shared the laptop |

**Not measured yet:** vector and hybrid search, reranking, and every answer score. They need a running Ollama. The tests use a fake model server, which shows that the code works around a model. It says nothing about how good the answers are.

The questions and labels were written by an AI assistant and have not been checked by a person. The corpus has 23 passages. Read these numbers as "the measuring works", not as a benchmark. BM25 and plain keyword search score the same here, because the set is too small to separate them.

## What this does not do

- **The filter for hidden orders can be avoided** by rephrasing. Two such texts are kept as a test. The quote check, the limits on tools and human approval still apply.
- **A false document is still evidence.** If an operator uploads a wrong rule, it can be quoted, with its source.
- **The Python checks do not understand meaning.** "Must not use 0.50" passes them when the quote contains 0.50. Only the second model can catch that, and it can be wrong. By default it is the same model that wrote the answer; set `EVIDENCEOPS_JUDGE_MODEL` to use another one.
- **The tool process has no secrets and no approval function**, but it runs as the same user of the computer. It is a limit on tools, not a sandbox.
- **No OCR.** A scanned PDF is refused with a message.
- **One computer.** The request counter lives in memory, and SQLite allows one writer at a time.

## Data

The demo files are made up. The UCI data is real: Buscema, M., Terzi, S., & Tastle, W. (2010). *Steel Plates Faults*. UCI Machine Learning Repository. https://doi.org/10.24432/C5J88N (CC BY 4.0). `python main.py steel` downloads it, checks fixed hashes and counts the faults. It has no fault-free plates, so it cannot give a fault rate.

Version 2 keeps its data in `var/` and does not open databases from version 1. Code: [MIT](LICENSE).
