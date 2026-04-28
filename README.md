# Paper RAG — Academic Paper QA System

A minimal, production-oriented RAG system built from scratch (no LangChain).  
Fetches 300 high-citation papers (LLM / CV / NLP) and builds a vector-search-powered Q&A pipeline.

## Architecture

```
┌─────────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐
│ Semantic     │───>│ Recursive│───>│ Sentence │───>│ FAISS     │
│ Scholar API  │    │ Chunker  │    │ Transform│    │ IndexFlat │
└─────────────┘    └──────────┘    └──────────┘    └─────┬─────┘
                                                         │
┌─────────────┐    ┌──────────┐    ┌──────────┐         │
│ Claude API  │<───│ Reranker │<───│ Retriever│<────────┘
│ (Generator) │    │ (stage 2)│    │ (stage 1)│
└─────────────┘    └──────────┘    └──────────┘
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Set API key for LLM generation
export ANTHROPIC_API_KEY="sk-ant-..."

# 3. Run the basic RAG demo with sample data
python rag_demo.py

# 4. Fetch 300 real papers and build index
python fetch_papers.py --count 100 --build-rag

# 5. Full pipeline: papers + PDF full text + RAG
python fetch_papers.py --count 100 --full-text --build-rag
```

## Files

| File | Description |
|---|---|
| `rag_demo.py` | Core RAG pipeline: Chunker, Embedder, FAISS Store, Reranker, Generator |
| `fetch_papers.py` | Paper fetcher (Semantic Scholar + arXiv) with PDF download and RAG integration |
| `requirements.txt` | Python dependencies |

## Component Details

### Chunker (`RecursiveChunker`)
- Recursive splitting: paragraphs → sentences → characters
- Configurable `chunk_size` and `chunk_overlap`
- Overlap prevents information loss at split boundaries

### Embedder
- Default: `all-MiniLM-L6-v2` (384-dim, fast)
- Upgrade path: `bge-large-en-v1.5` (1024-dim, higher recall)
- L2-normalized so Inner Product == Cosine Similarity

### Vector Store (`FAISSStore`)
- `IndexFlatIP` for exact search (suitable for <100k chunks)
- Swap to `IndexIVFFlat` or `IndexHNSW` for larger corpora

### Reranker
- Demo: keyword-overlap boost
- Production: use `cross-encoder/ms-marco-MiniLM-L-6-v2`

### Generator
- Claude API with low temperature (0.1) and grounding prompt
- Falls back to template mode if no API key is set

## Upgrade Roadmap

1. **Hybrid Search** — Add BM25 (via `rank_bm25`) and fuse scores with dense retrieval
2. **Cross-Encoder Reranker** — Replace keyword reranker with a proper cross-encoder
3. **HyDE** — Generate a hypothetical answer first, use it as the retrieval query
4. **Eval Pipeline** — Measure faithfulness, context relevance, and recall@k
5. **Streaming** — Stream generation tokens for better UX
6. **Metadata Filtering** — Filter by year, category, citation count before retrieval
