"""
arXiv Paper Fetcher + RAG Integration
======================================
Fetch high-citation frontier papers and build an academic Paper QA system.

Two data sources:
  1. Semantic Scholar API — sorted by citation count (recommended)
  2. arXiv API — sorted by relevance (fallback)

Two indexing modes:
  - abstract-only: Fast, suitable for demo / low storage (default)
  - full-text: Downloads PDFs and extracts full text, better quality but slow

Install:
    pip install arxiv semanticscholar pymupdf requests tqdm rich

Usage:
    python fetch_papers.py                    # Fetch papers (abstract only)
    python fetch_papers.py --full-text        # Fetch papers + download PDF full text
    python fetch_papers.py --build-rag        # Fetch and build RAG index directly
"""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import requests
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich.panel import Panel

console = Console()

# =============================================================================
# DATA MODEL
# =============================================================================
@dataclass
class Paper:
    title: str
    authors: list[str]
    abstract: str
    year: int
    citation_count: int
    arxiv_id: str
    url: str
    category: str  # "llm", "cv", "nlp"
    full_text: Optional[str] = None
    pdf_path: Optional[str] = None


# =============================================================================
# FETCHER: SEMANTIC SCHOLAR (recommended — supports citation-based sorting)
# =============================================================================
class SemanticScholarFetcher:
    """
    Semantic Scholar API:
    - Free, no API key required (rate limit: 100 req/5min)
    - Supports sorting by citation count
    - Returns arXiv IDs for PDF download

    Production tip: Apply for an API key to increase rate limit to 1 req/sec.
    """
    BASE_URL = "https://api.semanticscholar.org/graph/v1"

    # Search queries per domain — adjust based on your interests
    QUERIES = {
        "llm": [
            "large language model",
            "LLM reasoning",
            "instruction tuning",
            "RLHF alignment",
            "in-context learning",
            "chain-of-thought prompting",
            "mixture of experts language model",
            "language model scaling laws",
            "retrieval augmented generation",
            "LLM inference optimization",
        ],
        "cv": [
            "vision transformer",
            "diffusion model image generation",
            "image segmentation foundation model",
            "self-supervised visual representation",
            "3D reconstruction neural radiance",
            "video understanding transformer",
            "object detection transformer",
            "image generation GAN",
            "visual language model",
            "depth estimation monocular",
        ],
        "nlp": [
            "text generation transformer",
            "machine translation neural",
            "named entity recognition",
            "sentiment analysis deep learning",
            "question answering",
            "text summarization abstractive",
            "natural language inference",
            "word embeddings contextual",
            "knowledge graph embedding",
            "dialogue systems neural",
        ],
    }

    def __init__(self, api_key: Optional[str] = None):
        self.headers = {}
        if api_key:
            self.headers["x-api-key"] = api_key

    def fetch_papers(
        self,
        category: str,
        target_count: int = 100,
        min_citations: int = 10,
        year_range: tuple[int, int] = (2020, 2026),
    ) -> list[Paper]:
        """
        Fetch high-impact papers for a given domain, sorted by citation count.
        Strategy: Use multiple sub-queries to cover different sub-topics within the
        domain, merge results, deduplicate, and sort by citations.
        """
        queries = self.QUERIES.get(category, self.QUERIES["llm"])
        all_papers = {}

        per_query_limit = max(target_count // len(queries) + 20, 50)  # Over-fetch for dedup headroom

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"[cyan]Fetching {category.upper()} papers...",
                total=len(queries),
            )

            for query in queries:
                papers = self._search(query, per_query_limit, year_range)
                for p in papers:
                    if p.citation_count >= min_citations and p.arxiv_id:
                        p.category = category
                        # Deduplicate by arXiv ID
                        if p.arxiv_id not in all_papers:
                            all_papers[p.arxiv_id] = p
                        else:
                            # Keep the entry with higher citation count (different queries may return different counts)
                            if p.citation_count > all_papers[p.arxiv_id].citation_count:
                                all_papers[p.arxiv_id] = p

                progress.advance(task)
                time.sleep(1.5)  # Rate limiting: ~100 requests per 5 min

        # Sort by citation count descending, take top N
        sorted_papers = sorted(all_papers.values(), key=lambda p: p.citation_count, reverse=True)
        result = sorted_papers[:target_count]

        console.print(
            f"[green]✓ {category.upper()}: {len(result)} papers "
            f"(citations range: {result[-1].citation_count}–{result[0].citation_count})[/green]"
        )
        return result

    def _search(self, query: str, limit: int, year_range: tuple[int, int]) -> list[Paper]:
        """Single Semantic Scholar search call."""
        url = f"{self.BASE_URL}/paper/search"
        papers = []
        offset = 0
        batch_size = min(limit, 100)  # API max is 100 per request

        while offset < limit:
            params = {
                "query": query,
                "offset": offset,
                "limit": batch_size,
                "year": f"{year_range[0]}-{year_range[1]}",
                "fields": "title,authors,abstract,year,citationCount,externalIds,url",
                "fieldsOfStudy": "Computer Science",
            }

            try:
                resp = requests.get(url, params=params, headers=self.headers, timeout=30)
                if resp.status_code == 429:
                    console.print("[yellow]Rate limited, waiting 60s...[/yellow]")
                    time.sleep(60)
                    continue
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                console.print(f"[red]Search error: {e}[/red]")
                break

            results = data.get("data", [])
            if not results:
                break

            for item in results:
                arxiv_id = (item.get("externalIds") or {}).get("ArXiv", "")
                abstract = item.get("abstract") or ""
                if not abstract:
                    continue

                authors = [a.get("name", "") for a in (item.get("authors") or [])[:5]]

                papers.append(Paper(
                    title=item.get("title", ""),
                    authors=authors,
                    abstract=abstract,
                    year=item.get("year") or 0,
                    citation_count=item.get("citationCount") or 0,
                    arxiv_id=arxiv_id,
                    url=item.get("url", ""),
                    category="",
                ))

            offset += batch_size
            time.sleep(1.0)

        return papers


# =============================================================================
# FETCHER: ARXIV API (fallback)
# =============================================================================
class ArxivFetcher:
    """
    arXiv API fallback:
    - No API key required
    - No citation count data (sorted by relevance/date)
    - Use when Semantic Scholar API is down
    """
    BASE_URL = "http://export.arxiv.org/api/query"

    CATEGORIES = {
        "llm": "cat:cs.CL AND (large language model OR LLM OR GPT OR instruction tuning)",
        "cv": "cat:cs.CV AND (vision transformer OR diffusion OR segmentation OR detection)",
        "nlp": "cat:cs.CL AND (NLP OR text OR translation OR summarization OR question answering)",
    }

    def fetch_papers(self, category: str, target_count: int = 100) -> list[Paper]:
        import arxiv

        query = self.CATEGORIES.get(category, self.CATEGORIES["llm"])
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=target_count,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        papers = []
        for result in client.results(search):
            arxiv_id = result.entry_id.split("/")[-1]
            papers.append(Paper(
                title=result.title,
                authors=[a.name for a in result.authors[:5]],
                abstract=result.summary,
                year=result.published.year,
                citation_count=0,  # arXiv API has no citation data
                arxiv_id=arxiv_id,
                url=result.entry_id,
                category=category,
            ))

        console.print(f"[green]✓ {category.upper()}: {len(papers)} papers (arXiv, no citation data)[/green]")
        return papers


# =============================================================================
# PDF DOWNLOADER + TEXT EXTRACTOR
# =============================================================================
class PDFProcessor:
    """
    Download arXiv PDFs and extract full text.

    Note: Full-text extraction significantly improves RAG quality, but:
    - 300 PDFs ≈ 1-3 GB storage
    - Download time: 30-60 minutes
    - Extracted text is noisy (formulas, tables, headers/footers)

    Production tip: Use GROBID or Nougat for academic PDF parsing — far better than PyMuPDF.
    """
    def __init__(self, download_dir: str = "./papers_pdf"):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def download_and_extract(self, paper: Paper) -> Paper:
        """Download PDF and extract full text."""
        if not paper.arxiv_id:
            return paper

        pdf_path = self.download_dir / f"{paper.arxiv_id.replace('/', '_')}.pdf"

        # Download
        if not pdf_path.exists():
            url = f"https://arxiv.org/pdf/{paper.arxiv_id}.pdf"
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                pdf_path.write_bytes(resp.content)
            except Exception as e:
                console.print(f"[red]Download failed: {paper.arxiv_id} — {e}[/red]")
                return paper

        # Extract text
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(pdf_path))
            text_parts = []
            for page in doc:
                text_parts.append(page.get_text())
            doc.close()

            full_text = "\n".join(text_parts)
            # Basic cleaning
            full_text = self._clean_text(full_text)
            paper.full_text = full_text
            paper.pdf_path = str(pdf_path)
        except Exception as e:
            console.print(f"[red]Extract failed: {paper.arxiv_id} — {e}[/red]")

        return paper

    def _clean_text(self, text: str) -> str:
        """Basic text cleaning for extracted PDF content."""
        # Remove excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove standalone page numbers (simple heuristic)
        text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
        # Rejoin hyphenated words split across lines
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        return text.strip()


# =============================================================================
# RAG INTEGRATION
# =============================================================================
def build_rag_documents(papers: list[Paper], use_full_text: bool = False) -> list[dict]:
    """
    Convert papers into RAG pipeline input format.

    Strategy:
    - Abstract mode: Each paper = title + authors + abstract (single chunk)
    - Full-text mode: title + abstract as one chunk; body text handled by chunker
    """
    documents = []

    for p in papers:
        # Metadata header (aids both retrieval and generation)
        header = (
            f"Title: {p.title}\n"
            f"Authors: {', '.join(p.authors)}\n"
            f"Year: {p.year} | Citations: {p.citation_count} | "
            f"Category: {p.category.upper()} | arXiv: {p.arxiv_id}\n\n"
        )

        if use_full_text and p.full_text:
            # Full-text mode: abstract as one doc, body as another
            documents.append({
                "text": header + f"Abstract:\n{p.abstract}",
                "source": f"{p.arxiv_id} [abstract]",
            })
            documents.append({
                "text": header + f"Full Text:\n{p.full_text}",
                "source": f"{p.arxiv_id} [full-text]",
            })
        else:
            documents.append({
                "text": header + f"Abstract:\n{p.abstract}",
                "source": f"{p.arxiv_id}",
            })

    return documents


# =============================================================================
# MAIN
# =============================================================================
def fetch_all_papers(
    use_semantic_scholar: bool = True,
    target_per_category: int = 100,
    api_key: Optional[str] = None,
) -> list[Paper]:
    """Fetch papers across all three domains."""

    if use_semantic_scholar:
        fetcher = SemanticScholarFetcher(api_key=api_key)
        method_name = "Semantic Scholar"
    else:
        fetcher = ArxivFetcher()
        method_name = "arXiv"

    console.print(Panel.fit(
        f"[bold]Fetching {target_per_category * 3} papers via {method_name}[/bold]\n"
        f"LLM: {target_per_category} | CV: {target_per_category} | NLP: {target_per_category}",
        border_style="blue",
    ))

    all_papers = []
    for category in ["llm", "cv", "nlp"]:
        papers = fetcher.fetch_papers(category, target_count=target_per_category)
        all_papers.extend(papers)
        time.sleep(2)  # Polite delay between categories

    return all_papers


def print_summary(papers: list[Paper]):
    """Print a summary table of the fetched collection."""
    table = Table(title="Paper Collection Summary")
    table.add_column("Category", width=10)
    table.add_column("Count", width=8)
    table.add_column("Median Citations", width=18)
    table.add_column("Top Paper", width=50)

    for cat in ["llm", "cv", "nlp"]:
        cat_papers = [p for p in papers if p.category == cat]
        if not cat_papers:
            continue
        citations = sorted([p.citation_count for p in cat_papers], reverse=True)
        median_cite = citations[len(citations) // 2] if citations else 0
        top = max(cat_papers, key=lambda p: p.citation_count)
        table.add_row(
            cat.upper(),
            str(len(cat_papers)),
            str(median_cite),
            f"{top.title[:47]}... ({top.citation_count} cites)",
        )

    console.print(table)


def save_papers(papers: list[Paper], path: str = "./papers_metadata.json"):
    """Save paper metadata to JSON (full text stored separately due to size)."""
    data = [asdict(p) for p in papers]
    # Full text is too large for a single JSON; store separately
    for d in data:
        if d.get("full_text"):
            d["has_full_text"] = True
            d["full_text_length"] = len(d["full_text"])
        d.pop("full_text", None)

    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
    console.print(f"[green]✓ Metadata saved to {path}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Fetch arXiv papers for RAG")
    parser.add_argument("--count", type=int, default=100, help="Papers per category")
    parser.add_argument("--full-text", action="store_true", help="Download PDFs and extract full text")
    parser.add_argument("--build-rag", action="store_true", help="Build RAG index after fetching")
    parser.add_argument("--arxiv-fallback", action="store_true", help="Use arXiv API instead of Semantic Scholar")
    parser.add_argument("--s2-api-key", type=str, default=None, help="Semantic Scholar API key (optional)")
    parser.add_argument("--output", type=str, default="./papers_metadata.json", help="Output JSON path")
    args = parser.parse_args()

    # Step 1: Fetch papers
    papers = fetch_all_papers(
        use_semantic_scholar=not args.arxiv_fallback,
        target_per_category=args.count,
        api_key=args.s2_api_key,
    )

    # Step 2: (Optional) Download full text
    if args.full_text:
        console.print("\n[bold]Downloading PDFs and extracting full text...[/bold]")
        processor = PDFProcessor()
        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TaskProgressColumn(), console=console,
        ) as progress:
            task = progress.add_task("Downloading...", total=len(papers))
            for i, paper in enumerate(papers):
                papers[i] = processor.download_and_extract(paper)
                progress.advance(task)
                time.sleep(3)  # Be polite to arXiv servers

        extracted = sum(1 for p in papers if p.full_text)
        console.print(f"[green]✓ Full text extracted for {extracted}/{len(papers)} papers[/green]")

    # Print summary + save
    print_summary(papers)
    save_papers(papers, args.output)

    # Step 3: (Optional) Build RAG index
    if args.build_rag:
        console.print("\n[bold]Building RAG index...[/bold]")
        from rag_demo import RAGPipeline

        rag = RAGPipeline(
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=512,
            chunk_overlap=64,
        )
        docs = build_rag_documents(papers, use_full_text=args.full_text)
        rag.ingest(docs)

        # Interactive Q&A loop
        console.print("\n[bold green]RAG system ready! Type your questions (Ctrl+C to exit):[/bold green]")
        while True:
            try:
                query = input("\n> ")
                if not query.strip():
                    continue
                answer = rag.query(query)
                console.print(Panel(answer, title="Answer", border_style="green"))
            except KeyboardInterrupt:
                console.print("\n[dim]Bye![/dim]")
                break


if __name__ == "__main__":
    main()
