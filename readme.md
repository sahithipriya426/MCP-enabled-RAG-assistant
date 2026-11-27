# MCP-Enabled RAG Assistant

A modular, dual-stage **Retrieval-Augmented Generation (RAG)** system over technical PDF literature exposed as a local **Model Context Protocol (FastMCP)** server over **STDIO** (zero network exposure for local tool access).

## Architecture

```text
data/*.pdf
  └─► PyPDFLoader (source + page metadata)
        └─► RecursiveCharacterTextSplitter (chunk_size=1500, overlap=250)
              └─► BAAI/bge-small-en-v1.5 (384-dim, CPU, L2-normalized)
                    └─► ChromaDB (./chroma_db, deterministic 12-char MD5 IDs)

User Query ──► FastMCP Server (STDIO) ──► Regex Router (is_math_or_symbolic)
                                             ├── Bypass ──► Dense Top-K (~139 ms) ─────────────┐
                                             └── Rerank ──► Dense Top-20 ──► BAAI/bge-reranker-base
                                                                                 └── Top-3 ────┤
                                                                                               ▼
                                                                             Qwen3.8-27B (Groq API)
                                                                             Grounded Answer + Citations
```

## Key Engineering Highlights

- **Dual-Stage Retrieval (`rag/retrieval.py`, `rag/reranker.py`):** Retrieves `initial_k=20` dense candidates via `BAAI/bge-small-en-v1.5` + ChromaDB HNSW, then reranks with lazy-loaded `BAAI/bge-reranker-base` (`batch_size=16`) to return the top `final_k=3` chunks.
- **Fast Regex Dynamic Router (`is_math_or_symbolic`):** Bypasses CPU cross-encoder reranking (~16.3 s) for simple/symbolic queries, cutting retrieval latency to ~139 ms (~117x–140x speedup) while avoiding rank-1 MRR drops on direct lookups.
- **Deterministic MD5 Chunk IDs (`rag/vectorstore.py`):** Hashes normalized chunk text (`{source}_{md5[:12]}`) for idempotent ChromaDB indexing and stable chunk-level evaluation matching.
- **Grounded Synthesis (`rag/generation.py`):** Couples `qwen/qwen3.8-27b` via Groq (`temperature=0.2`, `max_tokens=600`) with strict `[Source: <file> | Page: <n>]` citation and refusal instructions.
- **Local FastMCP Server (`server.py`):** Exposes 4 typed MCP tools over JSON-RPC `STDIO` so local MCP hosts can query or re-index PDFs with zero local port exposure.

## Exposed MCP Tools

| Tool | Description |
| :--- | :--- |
| `search_documents(query, top_k=3)` | Runs dense search + conditional cross-encoder reranking and returns cited context blocks. |
| `ask_document_question(query, top_k=3)` | Retrieves grounded context and synthesizes an answer via `qwen/qwen3.8-27b` with page citations. |
| `index_documents()` | Idempotently ingests all PDFs in `data/` into persistent ChromaDB using MD5 chunk IDs. |
| `list_available_documents()` | Lists all PDF files currently available in `data/`. |

## Retrieval Evaluation (50-Query Benchmark)

Initial page-level evaluation (`unique_source_pages`) introduced boundary noise and masked reranker gains. Switching to **deterministic MD5 chunk IDs** with **`Qwen3.8-27B` as LLM-as-Judge** across the 50-query benchmark (47 queries with positive ground-truth chunks in the candidate pool; see `evaluation/results/final_retrieval_results.json`) established the true retrieval lift:

| Metric | Dense Only (`bge-small-en-v1.5`) | Dense + Reranker (`bge-reranker-base`) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@3** | 82.98% | **89.36%** | **+6.38%** |
| **Recall@5** | 91.49% | **95.74%** | **+4.25%** |
| **NDCG@10** | 0.6816 | **0.7354** | **+0.0538 (+5.38%)** |
| **MRR** | **0.7256** | 0.7206 | -0.0050 |
| **Avg Latency / Query (CPU)** | **139.28 ms** | 16,270.65 ms | ~117x slower |

- **Query breakdown:** Reranking improved **12** queries, left **25** unchanged, and degraded **10** (primarily direct factual lookups where dense search already hit Rank 1)—directly motivating the fast regex router.

## Project Structure

```text
├── server.py                  # FastMCP server (4 tools over STDIO)
├── rag/
│   ├── ingestion.py           # PDF loading & text splitting utilities
│   ├── embeddings.py          # BAAI/bge-small-en-v1.5 (CPU, L2-normalized)
│   ├── vectorstore.py         # Persistent ChromaDB + MD5 chunk ID ingestion
│   ├── reranker.py            # BAAI/bge-reranker-base CrossEncoder wrapper
│   ├── retrieval.py           # Regex router, lazy reranker & context builder
│   └── generation.py          # Groq Qwen3.8-27B grounded synthesis
├── evaluation/                # Ground-truth builder, LLM-as-Judge & metric scripts
├── data/                      # Technical PDF corpus (PINNs, Combinatorics, ML, MCP)
├── Dockerfile
└── requirements.txt
```

## Quickstart

```bash
git clone https://github.com/sahithipriya426/MCP-enabled-RAG-assistant.git
cd MCP-enabled-RAG-assistant
pip install -r requirements.txt
```

Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Run the FastMCP server locally over STDIO:
```bash
python server.py
```

Run the retrieval evaluation suite:
```bash
python evaluation/metric_evaluation.py
```
