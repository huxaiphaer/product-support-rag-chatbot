"""Offline ingestion: sitemap -> fetch -> extract -> chunk -> embed -> pgvector.

Cost controls:
  * ``--dry-run`` reports page/chunk counts and an embedding-cost estimate
    WITHOUT calling the embeddings API or the database.
  * ``--limit`` / ``--site`` / ``--lang`` keep development runs small.
  * Deterministic chunk IDs upsert on re-run (no duplicate rows).

Run:
  python -m rag.ingest --dry-run
  python -m rag.ingest --limit 40 --lang en
  python -m rag.ingest
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from rag.chunking import chunk_id, lang_from_url, split_text
from rag.config import SITEMAPS, get_settings

# Rough price for the default embedding model (USD per 1M tokens). Override via
# --price if you switch models. Used only for the --dry-run estimate.
DEFAULT_EMBED_PRICE_PER_M = 0.02

USER_AGENT = "product-support-rag-chatbot/0.1 (+https://github.com/huxaiphaer)"


def fetch_sitemap_urls(sitemap_url: str, client: httpx.Client) -> list[str]:
    import re

    resp = client.get(sitemap_url)
    resp.raise_for_status()
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", resp.text)


def collect_urls(sites: list[str], lang: str, limit: int | None, client: httpx.Client) -> list[str]:
    urls: list[str] = []
    for site in sites:
        for url in fetch_sitemap_urls(SITEMAPS[site], client):
            if lang != "all" and lang_from_url(url) != lang:
                continue
            urls.append(url)
    # Stable order, de-duplicated.
    seen, ordered = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered[:limit] if limit else ordered


def extract_page(url: str, client: httpx.Client) -> tuple[str, str] | None:
    """Return (title, text) for a page, or None if it has no usable content."""
    import trafilatura

    try:
        resp = client.get(url)
        resp.raise_for_status()
    except httpx.HTTPError:
        return None
    html = resp.text
    text = trafilatura.extract(
        html, url=url, include_comments=False, include_tables=True, favor_recall=True
    )
    if not text or len(text.strip()) < 80:
        return None
    title = url
    try:
        meta = trafilatura.extract_metadata(html)
        if meta and meta.title:
            title = meta.title
    except Exception:
        pass
    return title, text.strip()


def build_documents(url: str, title: str, text: str, settings) -> tuple[list, list[str]]:
    from langchain_core.documents import Document

    lang = lang_from_url(url)
    docs, ids = [], []
    for i, chunk in enumerate(split_text(text, settings.chunk_size, settings.chunk_overlap)):
        docs.append(
            Document(
                page_content=chunk,
                metadata={"source": url, "title": title, "lang": lang, "chunk": i},
            )
        )
        ids.append(chunk_id(url, i))
    return docs, ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the pgvector index from the doc sites.")
    parser.add_argument("--site", choices=["faq", "docs", "all"], default="all")
    parser.add_argument("--lang", choices=["en", "de", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Max pages to process.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent fetchers.")
    parser.add_argument("--batch", type=int, default=100, help="Embedding upsert batch size.")
    parser.add_argument("--price", type=float, default=DEFAULT_EMBED_PRICE_PER_M,
                        help="Embedding price USD/1M tokens (for --dry-run estimate).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Count pages/chunks and estimate cost; no API/DB calls.")
    args = parser.parse_args(argv)

    settings = get_settings()
    sites = ["faq", "docs"] if args.site == "all" else [args.site]

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=30, follow_redirects=True) as client:
        urls = collect_urls(sites, args.lang, args.limit, client)
        print(f"Collected {len(urls)} URLs from {sites} (lang={args.lang}).")

        all_docs, all_ids, total_chars, pages_ok = [], [], 0, 0

        def work(u: str):
            return u, extract_page(u, client)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, u) for u in urls]
            for n, fut in enumerate(as_completed(futures), 1):
                url, result = fut.result()
                if result is None:
                    continue
                title, text = result
                docs, ids = build_documents(url, title, text, settings)
                if not docs:
                    continue
                pages_ok += 1
                all_docs.extend(docs)
                all_ids.extend(ids)
                total_chars += sum(len(d.page_content) for d in docs)
                if n % 50 == 0:
                    print(f"  processed {n}/{len(urls)} pages...")

    est_tokens = total_chars / 4  # rough chars->tokens heuristic
    est_cost = est_tokens / 1_000_000 * args.price
    print(
        f"\nPages with content: {pages_ok} | chunks: {len(all_docs)} | "
        f"~{int(est_tokens):,} tokens | est. embedding cost ~${est_cost:.4f}"
    )

    if args.dry_run:
        print("Dry run: no embeddings created, nothing written to the database.")
        return 0

    if not all_docs:
        print("Nothing to index.")
        return 1

    from rag.clients import get_vectorstore

    store = get_vectorstore()
    print(f"Embedding + upserting {len(all_docs)} chunks into pgvector...")
    for start in range(0, len(all_docs), args.batch):
        batch_docs = all_docs[start:start + args.batch]
        batch_ids = all_ids[start:start + args.batch]
        store.add_documents(batch_docs, ids=batch_ids)
        print(f"  upserted {min(start + args.batch, len(all_docs))}/{len(all_docs)}")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
