"""
Minimal Production-Grade RAG System (No LangChain)
===================================================
Every component is hand-written for full transparency.
Runs on Colab T4 / local CPU / Apple Silicon.

Install:
    pip install faiss-cpu sentence-transformers anthropic rich numpy

Architecture:
    Document -> Chunker -> Embedder -> VectorStore (FAISS)
                                           |
                            Query -> Retriever -> Reranker -> Generator (Claude)
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()


# =============================================================================
# 1. DATA MODELS
# =============================================================================
@dataclass
class Chunk:
    """Smallest retrieval unit."""
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.md5(self.text.encode()).hexdigest()[:12]


@dataclass
class RetrievalResult:
    """Retrieval result with similarity score."""
    chunk: Chunk
    score: float  # cosine similarity or L2 distance


# =============================================================================
# 2. CHUNKER — The first gate of RAG quality
# =============================================================================
class RecursiveChunker:
    """
    Recursive chunking strategy:
    - Split by paragraphs first; if too long, split by sentences; then by chars.
    - Preserve overlap to prevent context breakage at split boundaries.
    - This step has HUGE impact on final RAG quality in production.

    Interview talking points:
    - Why overlap? Prevents key information from being cut at split boundaries.
    - Why not chunk too large? Embedding gets diluted, retrieval precision drops.
    - Why not chunk too small? Loses context, generation quality degrades.
    """
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Separators ordered by priority (coarse -> fine)
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        metadata = metadata or {}
        raw_chunks = self._recursive_split(text, self.separators)

        # Merge short chunks + add overlap
        merged = self._merge_with_overlap(raw_chunks)

        return [
            Chunk(text=c.strip(), metadata={**metadata, "chunk_index": i})
            for i, c in enumerate(merged)
            if c.strip()
        ]

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if not text or not separators:
            return [text] if text else []

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # Last resort: hard character split
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        parts = text.split(sep)
        result = []
        for part in parts:
            if len(part) <= self.chunk_size:
                result.append(part)
            else:
                # Current separator can't split fine enough, recurse with next separator
                result.extend(self._recursive_split(part, remaining_seps))

        return result

    def _merge_with_overlap(self, chunks: list[str]) -> list[str]:
        """Merge short chunks and preserve overlap between adjacent chunks."""
        if not chunks:
            return []

        merged = []
        current = chunks[0]

        for i in range(1, len(chunks)):
            candidate = current + " " + chunks[i]
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                merged.append(current)
                # Overlap: prepend the tail of previous chunk to the current one
                overlap_text = current[-self.chunk_overlap:] if len(current) > self.chunk_overlap else current
                current = overlap_text + " " + chunks[i]

        merged.append(current)
        return merged


# =============================================================================
# 3. EMBEDDER — Vectorization engine
# =============================================================================
class Embedder:
    """
    Embedding model selection guide (common interview question):
    - all-MiniLM-L6-v2: Fast, 384-dim, good for demos / low-resource setups
    - bge-base-en-v1.5: High MTEB rank, 768-dim, solid for EN/ZH
    - text-embedding-3-small (OpenAI API): Saves GPU but costs money
    - GTE-large / E5-large: Higher precision, 1024-dim

    Production tip: Start with a small model to validate pipeline, then swap
    in a larger model and compare recall@k.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        console.print(f"[dim]Loading embedding model: {model_name}...[/dim]")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        console.print(f"[green]✓ Embedding model loaded. dim={self.dim}[/green]")

    def encode(self, texts: list[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """Batch encode texts. Returns L2-normalized vectors."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # Key: after normalization, IP == cosine similarity
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string."""
        return self.encode([query], show_progress=False)


# =============================================================================
# 4. VECTOR STORE — FAISS index
# =============================================================================
class FAISSStore:
    """
    FAISS vector retrieval:
    - IndexFlatIP: Brute-force inner product, exact but slow (suitable for <100k docs)
    - IndexIVFFlat: Inverted index, approximate but fast (suitable for >100k docs)
    - IndexHNSW: Graph index, best recall-speed tradeoff

    Interview talking points:
    - Why Inner Product instead of L2? After L2-normalization, IP == cosine similarity.
    - How to tune IVF's nprobe? Higher = more accurate but slower. Rule of thumb: nprobe ≈ sqrt(nlist).
    - When to upgrade to Pinecone/Weaviate/Qdrant? When you need persistence, filtering, or multi-tenancy.
    """
    def __init__(self, dim: int):
        self.dim = dim
        # Use Flat for small scale; swap to IVF or HNSW for large scale
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], embeddings: np.ndarray):
        """Add documents to the index."""
        assert len(chunks) == embeddings.shape[0]
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve top-k most similar chunks."""
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS returns -1 for missing results
                continue
            results.append(RetrievalResult(chunk=self.chunks[idx], score=float(score)))

        return results

    @property
    def size(self) -> int:
        return self.index.ntotal


# =============================================================================
# 5. RERANKER — Second-stage ranking (optional but critical in production)
# =============================================================================
class SimpleReranker:
    """
    Simple keyword-based reranker (demo only).
    Production systems should use:
    - cross-encoder/ms-marco-MiniLM-L-6-v2 (Hugging Face cross-encoder)
    - Cohere Rerank API
    - bge-reranker-v2-m3

    Interview talking points: Why do we need a reranker?
    - Bi-encoder (embedding) is fast but limited in precision (encodes query & doc independently).
    - Cross-encoder is precise but slow (encodes query + doc jointly).
    - Standard two-stage architecture: bi-encoder retrieves top-50 -> cross-encoder reranks to top-5.
    """
    def rerank(self, query: str, results: list[RetrievalResult], top_k: int = 3) -> list[RetrievalResult]:
        query_terms = set(query.lower().split())
        scored = []
        for r in results:
            chunk_terms = set(r.chunk.text.lower().split())
            # Simple term-overlap boost (replace with cross-encoder in production)
            keyword_boost = len(query_terms & chunk_terms) / max(len(query_terms), 1)
            combined_score = r.score * 0.7 + keyword_boost * 0.3
            scored.append(RetrievalResult(chunk=r.chunk, score=combined_score))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


# =============================================================================
# 6. GENERATOR — LLM generation
# =============================================================================
class Generator:
    """
    RAG prompt engineering essentials:
    1. Explicitly instruct the model to "answer ONLY based on the provided context."
    2. Allow the model to say "I cannot find relevant information in the context." (reduces hallucination)
    3. Require source citations by chunk.
    4. Use low temperature (RAG scenarios typically use temperature 0.0-0.2).
    """
    def __init__(self, api_key: Optional[str] = None):
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
            self.backend = "anthropic"
            console.print("[green]✓ Using Anthropic Claude as generator[/green]")
        except Exception:
            self.client = None
            self.backend = "template"
            console.print("[yellow]⚠ No Anthropic API key found. Using template-based fallback.[/yellow]")
            console.print("[dim]  Set ANTHROPIC_API_KEY env var to enable Claude generation.[/dim]")

    def generate(self, query: str, context_chunks: list[RetrievalResult]) -> str:
        # Build context string from retrieved chunks
        context_parts = []
        for i, r in enumerate(context_chunks):
            source = r.chunk.metadata.get("source", "unknown")
            context_parts.append(
                f"[Source {i+1} | score={r.score:.3f} | file={source}]\n{r.chunk.text}"
            )
        context = "\n\n---\n\n".join(context_parts)

        system_prompt = """You are a precise Q&A assistant. Answer the user's question based ONLY on the provided context.

Rules:
1. If the context doesn't contain enough information, say "Based on the provided documents, I cannot find sufficient information to answer this question."
2. Cite your sources using [Source N] notation.
3. Be concise and factual.
4. Never make up information not present in the context."""

        user_prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        if self.backend == "anthropic":
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                temperature=0.1,  # Low temperature for RAG scenarios
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        else:
            # Fallback: return raw retrieved context
            return (
                f"[Template Mode — set ANTHROPIC_API_KEY for LLM generation]\n\n"
                f"Query: {query}\n\n"
                f"Retrieved context:\n{context}"
            )


# =============================================================================
# 7. RAG PIPELINE — Wire everything together
# =============================================================================
class RAGPipeline:
    """
    Complete RAG pipeline. Production systems also need:
    - Hybrid search (BM25 + dense retrieval)
    - Query expansion / HyDE (Hypothetical Document Embedding)
    - Metadata filtering (by time, source, category)
    - Streaming generation
    - Caching (hit cache for identical queries)
    - Observability (latency tracking, retrieval quality logging)
    """
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = Embedder(model_name=embedding_model)
        self.store = FAISSStore(dim=self.embedder.dim)
        self.reranker = SimpleReranker()
        self.generator = Generator()

    def ingest(self, documents: list[dict]):
        """
        Batch ingest documents.
        documents: [{"text": "...", "source": "file.txt"}, ...]
        """
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk(
                doc["text"],
                metadata={"source": doc.get("source", "unknown")},
            )
            all_chunks.extend(chunks)

        console.print(f"[dim]Chunked {len(documents)} docs into {len(all_chunks)} chunks[/dim]")

        # Batch embedding
        texts = [c.text for c in all_chunks]
        embeddings = self.embedder.encode(texts)

        # Index
        self.store.add(all_chunks, embeddings)
        console.print(f"[green]✓ Indexed {self.store.size} chunks[/green]")

    def query(self, question: str, top_k: int = 5, rerank_top_k: int = 3) -> str:
        """Full RAG query pipeline."""
        t0 = time.time()

        # Step 1: Encode query
        q_emb = self.embedder.encode_query(question)

        # Step 2: Retrieve
        results = self.store.search(q_emb, top_k=top_k)

        # Step 3: Rerank
        reranked = self.reranker.rerank(question, results, top_k=rerank_top_k)

        # Step 4: Generate
        answer = self.generator.generate(question, reranked)

        elapsed = time.time() - t0

        # Print retrieval diagnostics
        self._print_retrieval_info(question, reranked, elapsed)

        return answer

    def _print_retrieval_info(self, query: str, results: list[RetrievalResult], elapsed: float):
        table = Table(title=f"Retrieval Results ({elapsed:.2f}s)")
        table.add_column("Rank", width=5)
        table.add_column("Score", width=8)
        table.add_column("Source", width=15)
        table.add_column("Preview", width=60)

        for i, r in enumerate(results):
            preview = r.chunk.text[:80].replace("\n", " ") + "..."
            table.add_row(
                str(i + 1),
                f"{r.score:.4f}",
                r.chunk.metadata.get("source", "?"),
                preview,
            )

        console.print(table)


# =============================================================================
# 8. DEMO — Run with sample data
# =============================================================================
def create_sample_documents() -> list[dict]:
    """Create sample documents (replace with your own data in practice)."""
    return [
        {
            "source": "transformer_basics.txt",
            "text": """
The Transformer architecture was introduced in the paper "Attention Is All You Need" 
by Vaswani et al. in 2017. It relies entirely on self-attention mechanisms, dispensing 
with recurrence and convolutions. The key innovation is the multi-head attention mechanism,
which allows the model to attend to information from different representation subspaces
at different positions.

The architecture consists of an encoder and decoder, each composed of stacked layers. 
Each encoder layer has two sub-layers: multi-head self-attention and a position-wise 
feed-forward network. Each decoder layer adds a third sub-layer for cross-attention 
over the encoder output. Residual connections and layer normalization are used throughout.

Positional encoding is added to the input embeddings since the model has no built-in 
notion of sequence order. The original paper uses sinusoidal positional encodings, 
though learned positional embeddings work equally well.
""",
        },
        {
            "source": "scaling_laws.txt",
            "text": """
Scaling laws for neural language models describe how model performance (measured by 
cross-entropy loss) improves as a power law with increases in model size (N), dataset 
size (D), and compute budget (C). The Kaplan et al. (2020) paper found that loss scales 
as L ~ N^(-0.076) with model parameters, suggesting that larger models are more 
sample-efficient.

The Chinchilla paper (Hoffmann et al., 2022) challenged some of these findings, showing
that many large language models were significantly undertrained. For compute-optimal 
training, the number of training tokens should scale roughly linearly with model size.
Specifically, for every doubling of model parameters, the training data should also 
roughly double. This led to Chinchilla (70B params, 1.4T tokens) outperforming the 
much larger Gopher (280B params, 300B tokens).

The IsoFLOP methodology involves training multiple models of different sizes with a 
fixed compute budget and finding the optimal model size for that budget. This produces 
IsoFLOP curves where each curve represents a fixed FLOP budget.
""",
        },
        {
            "source": "kv_cache.txt",
            "text": """
KV Cache is a critical optimization for autoregressive inference in Transformer models.
During generation, each new token attends to all previous tokens. Without caching, this
requires recomputing the key and value projections for all previous positions at every 
step, resulting in O(n^2) complexity per generated sequence.

With KV Cache, the key and value tensors from previous positions are stored and reused.
Only the new token's query, key, and value need to be computed. This reduces the per-step 
computation from O(n) to O(1) for the attention computation, though memory usage grows 
linearly with sequence length.

Multi-Query Attention (MQA) reduces KV cache size by sharing key and value heads across 
all query heads. Grouped-Query Attention (GQA) is a middle ground where key-value heads 
are shared within groups of query heads. For example, Llama 2 70B uses GQA with 8 KV 
heads shared across 64 query heads, reducing KV cache by 8x compared to standard MHA.

The memory footprint of KV cache can be calculated as:
KV cache size = 2 x num_layers x num_kv_heads x head_dim x seq_len x batch_size x dtype_bytes
""",
        },
        {
            "source": "rag_overview.txt",
            "text": """
Retrieval-Augmented Generation (RAG) combines information retrieval with text generation
to produce responses grounded in external knowledge. The basic RAG pipeline consists of:
indexing (chunking documents and creating embeddings), retrieval (finding relevant chunks
for a query), and generation (using retrieved context to produce an answer).

Key challenges in RAG systems include: chunk size optimization (too large dilutes embedding
quality, too small loses context), the "lost in the middle" problem (LLMs tend to focus on
the beginning and end of the context window), handling multi-hop reasoning (where the answer
requires combining information from multiple chunks), and evaluating retrieval quality 
separately from generation quality.

Advanced RAG techniques include: HyDE (Hypothetical Document Embeddings), where the LLM
first generates a hypothetical answer that is then used as the retrieval query; query 
expansion, where multiple reformulations of the query are used; and hybrid search, combining
dense retrieval (embeddings) with sparse retrieval (BM25/TF-IDF) for better recall.

Popular evaluation metrics for RAG include: context relevance (are retrieved chunks relevant),
faithfulness (does the answer stick to the context), answer relevance (does it address the
question), and recall@k (how many relevant documents are in the top-k results).
""",
        },
    ]


def main():
    console.print(Panel.fit(
        "[bold]Minimal RAG System Demo[/bold]\n"
        "No LangChain. Every component hand-written.",
        border_style="blue",
    ))

    # Initialize pipeline
    rag = RAGPipeline(
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=512,
        chunk_overlap=64,
    )

    # Ingest documents
    docs = create_sample_documents()
    rag.ingest(docs)

    # Sample queries
    questions = [
        "What is KV cache and how does GQA reduce its memory footprint?",
        "What did the Chinchilla paper find about scaling laws?",
        "What are the main challenges in building RAG systems?",
    ]

    for q in questions:
        console.print(f"\n[bold cyan]Q: {q}[/bold cyan]")
        answer = rag.query(q)
        console.print(Panel(answer, title="Answer", border_style="green"))
        console.print("─" * 80)


if __name__ == "__main__":
    main()
