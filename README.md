# RAG-Forge

A Retrieval-Augmented Generation (RAG) system that answers questions about NLP research papers, using only what those papers say and citing the passages it used.

I built it one technique at a time, starting from a plain chunk-embed-retrieve baseline, to understand what each stage of a RAG pipeline does and why it is needed.

## The problem

A large language model on its own answers from what it learned in training. It can be out of date, it can state wrong things confidently, and it cannot show where an answer came from. RAG retrieves relevant text first and asks the model to answer from that text.

The hard part is retrieval. If the wrong passages come back, a good model still gives a bad answer. Most of this project is about getting the right passages.

| Weakness of basic RAG | What RAG-Forge does |
|---|---|
| Small chunks match well but lack context; large chunks have context but match poorly | **Parent-document retrieval**: search small chunks, send their larger parents to the LLM |
| Embeddings can miss exact terms (dataset names, acronyms, metrics) | **Hybrid search**: dense vectors plus BM25 keyword search |
| Dense and BM25 scores are on different scales | **Reciprocal Rank Fusion**: merge by rank position, not raw score |
| One phrasing of a question can miss relevant text | **Multi-query expansion**: the LLM writes 3 rephrasings |
| First-pass ranking is approximate | **Cross-encoder reranking** of the top candidates |
| The model may answer from memory | **Grounded prompt**: sources only, `[Source N]` citations, explicit refusal, temperature 0.1 |

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[PDF papers] --> B[Extract and clean text]
        B --> C[Parent chunks, 2000 chars]
        C --> D[Child chunks, 200 chars]
        D --> E[(ChromaDB: child embeddings)]
        D --> F[BM25 index]
        C --> G[Parent store, in memory]
    end

    subgraph Query
        Q[Question] --> M[Multi-query expansion]
        M --> H[Dense search, top 20]
        M --> K[BM25 search, top 20]
        H --> R[Reciprocal Rank Fusion]
        K --> R
        R --> X[Cross-encoder rerank, top 5]
        X --> P[Swap children for parents]
        P --> L[LLM writes cited answer]
    end

    E --> H
    F --> K
    G --> P
```

## Tech stack

| Layer | Choice |
|---|---|
| LLM | Llama 3.1 8B Instant, served by Groq |
| Embeddings | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector database | ChromaDB (cosine distance) |
| Keyword search | `rank-bm25` (BM25 Okapi) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| PDF parsing | `pypdf` |
| API | FastAPI |

The retrieval pipeline (fusion, reranking, parent lookup) is written directly in Python rather than assembled from a framework's prebuilt chain.

## Papers indexed

| Paper | arXiv |
|---|---|
| Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | [2005.11401](https://arxiv.org/abs/2005.11401) |
| Dense Passage Retrieval for Open-Domain Question Answering | [2004.04906](https://arxiv.org/abs/2004.04906) |
| Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE) | [2212.10496](https://arxiv.org/abs/2212.10496) |
| Lost in the Middle: How Language Models Use Long Contexts | [2307.03172](https://arxiv.org/abs/2307.03172) |
| Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | [2310.11511](https://arxiv.org/abs/2310.11511) |

## Getting started

You need Python 3.10 and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Sathvik-Shetty-1569/Rag-Forge.git
cd Rag-Forge

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install fastapi uvicorn groq python-dotenv chromadb sentence-transformers rank-bm25 pypdf langchain-text-splitters
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

Run all commands from the project root, because the data paths are relative. The first run downloads the embedding and reranker models.

**Run the demo questions**

```bash
python src/pipeline.py
```

**Run the API**

```bash
uvicorn api:app
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /` | Status and techniques used |
| `POST /query` | Ask a question; returns the answer and source passages |
| `POST /ingest` | Re-index the PDFs in `data/papers/` |

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is HyDE and how does it improve retrieval?", "use_multiquery": true}'
```

## Evaluation

### Retrieval results

14 questions across all 5 papers. A question counts as a hit if the retrieved context contains the expected evidence terms. Runs locally with no API key: `python src/evaluate.py`

![Retrieval results across five setups: parent-document retrieval finds evidence for all 14 questions, the dense-only baseline for 9](assets/retrieval_results.png)

| Setup | Hits (of 14) | Avg context (chars) |
|---|---|---|
| Dense only (baseline) | 9 | 742 |
| Dense + parents | 14 | 8307 |
| Hybrid + parents | 14 | 8720 |
| Hybrid + rerank | 13 | 822 |
| Hybrid + rerank + parents | 14 | 8012 |

Parent-document retrieval recovers all the baseline's misses, at about 11 times the context size. Hybrid search with reranking gets 13 of 14 while keeping context small. This test is too small and easy to separate the setups that use parents, and it does not measure multi-query expansion or answer quality.

### Answer quality

I wrote a golden dataset of 8 question and answer pairs on the original RAG paper, and implemented four RAGAS-style metrics by hand, using the LLM as the judge:

| Metric | Question it answers |
|---|---|
| Faithfulness | Is every claim in the answer supported by the retrieved context? |
| Answer relevancy | Does the answer address the question? |
| Context precision | Are the retrieved chunks relevant? |
| Context recall | Does the context contain what is needed for the correct answer? |

These metrics have so far been run on a **baseline** pipeline (500-character chunks, dense top-3). Scoring the full pipeline against that baseline is the next step.

## Project structure

```
Rag-Forge/
├── api.py              # FastAPI app
├── src/
│   ├── ingest.py       # PDF loading, cleaning, chunking, embedding
│   ├── retriever.py    # Hybrid search, RRF, reranking, parent lookup
│   ├── generator.py    # Grounded prompt and LLM call
│   └── pipeline.py     # Connects the stages
├── data/
│   ├── papers/         # Source PDFs
    └── golden_dataset.json
```

## Limitations and next steps

- Build a harder test set, and evaluate answer quality and multi-query expansion.
- Persist the parent store. It is rebuilt, and the papers re-embedded, at every startup.
- Return paper title and page number with each citation. Sources are currently the passage text.
- Improve BM25 tokenization (punctuation, stop words, stemming).
- Add tests and a `requirements.txt`.

## Author

**Sathvik Shetty**, [GitHub](https://github.com/Sathvik-Shetty-1569)
