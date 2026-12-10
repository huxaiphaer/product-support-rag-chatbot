"""Offline ingestion: sitemap -> fetch -> extract -> chunk -> embed -> pgvector.

Cost controls:
  * ``--dry-run`` reports page/chunk counts and an embedding-cost estimate
    WITHOUT calling the embeddings API or the database.
  * ``--limit`` / ``--site`` / ``--lang`` keep development runs small.
  * Deterministic chunk IDs upsert on re-run (no duplicate rows).

Robustness:
  * Transient HTTP failures (timeouts, 429, 5xx) are retried with backoff.
  * Every skipped page is accounted for and logged, so coverage gaps are visible.

Run:
  python -m rag.ingest --dry-run
  python -m rag.ingest --limit 40 --lang en
  python -m rag.ingest
"""
from __future__ import annotations

import argparse
import logging
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import httpx

from rag.chunking import chunk_id, lang_from_url, split_text
from rag.config import SITEMAPS, Settings, get_settings
from rag.logging_config import setup_logging

logger = logging.getLogger(__name__)

# Rough price for the default embedding model (USD per 1M tokens). Override via
# --price if you switch models. Used only for the --dry-run estimate.
DEFAULT_EMBED_PRICE_PER_M = 0.02
USER_AGENT = "product-support-rag-chatbot/0.1 (+https://github.com/huxaiphaer)"
_TRANSIENT_STATUS = {429, 500, 502, 503, 504}
_MIN_CONTENT_CHARS = 80


@dataclass
class PageResult:
    url: str
    title: str | None = None
    text: str | None = None
    skip_reason: str | None = None  # None means success


def fetch_sitemap_urls(sitemap_url: str, client: httpx.Client) -> list[str]:
    resp = client.get(sitemap_url)
    resp.raise_for_status()
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", resp.text)


# Languages we index. The task's content/examples are English + German; other
# locales (fr/es/it/nl/pt) are deliberately excluded to avoid duplicate,
# cross-language chunks competing in retrieval.
INDEX_LANGS = {"en", "de"}


def collect_urls(sites: list[str], lang: str, limit: int | None, client: httpx.Client) -> list[str]:
    wanted = INDEX_LANGS if lang == "all" else {lang}
    urls: list[str] = []
    for site in sites:
        for url in fetch_sitemap_urls(SITEMAPS[site], client):
            if lang_from_url(url) not in wanted:
                continue
            urls.append(url)
    seen, ordered = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered[:limit] if limit else ordered


def _fetch_html(url: str, client: httpx.Client, retries: int) -> str:
    """GET with retry/backoff on transient failures. Raises on final failure."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.get(url)
            if resp.status_code in _TRANSIENT_STATUS and attempt < retries:
                raise httpx.HTTPStatusError(
                    f"transient {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < retries:
                backoff = min(2 ** attempt + random.random(), 8.0)
                logger.debug("retry %s/%s for %s after %.1fs (%s)", attempt + 1, retries, url, backoff, exc)
                time.sleep(backoff)
    raise last_exc if last_exc else RuntimeError(f"failed to fetch {url}")


def extract_page(url: str, client: httpx.Client, retries: int) -> PageResult:
    import trafilatura

    try:
        html = _fetch_html(url, client, retries)
    except httpx.HTTPError as exc:
        logger.debug("http_error for %s: %s", url, exc)
        return PageResult(url, skip_reason="http_error")

    text = trafilatura.extract(
        html, url=url, include_comments=False, include_tables=True, favor_recall=True
    )
    if not text or len(text.strip()) < _MIN_CONTENT_CHARS:
        return PageResult(url, skip_reason="empty_content")

    title = url
    try:
        meta = trafilatura.extract_metadata(html)
        if meta and meta.title:
            title = meta.title
    except Exception:  # metadata extraction is best-effort
        logger.debug("metadata extraction failed for %s", url)
    return PageResult(url, title=title, text=text.strip())


def build_documents(url: str, title: str, text: str, settings: Settings) -> tuple[list, list[str]]:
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


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the pgvector index from the doc sites.")
    parser.add_argument("--site", choices=["faq", "docs", "all"], default="all")
    parser.add_argument("--lang", choices=["en", "de", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Max pages to process.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent fetchers.")
    parser.add_argument("--retries", type=int, default=3, help="Retries per page on transient errors.")
    parser.add_argument("--batch", type=int, default=100, help="Embedding upsert batch size.")
    parser.add_argument("--price", type=float, default=DEFAULT_EMBED_PRICE_PER_M,
                        help="Embedding price USD/1M tokens (for --dry-run estimate).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Count pages/chunks and estimate cost; no API/DB calls.")
    parser.add_argument("--reset", action="store_true",
                        help="Clear the existing collection before indexing (removes stale rows).")
    parser.add_argument("--verbose", action="store_true", help="DEBUG logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    setup_logging("DEBUG" if args.verbose else None)

    settings = get_settings()
    sites = ["faq", "docs"] if args.site == "all" else [args.site]

    headers = {"User-Agent": USER_AGENT}
    limits = httpx.Limits(max_connections=args.workers, max_keepalive_connections=args.workers)
    with httpx.Client(headers=headers, timeout=30, follow_redirects=True, limits=limits) as client:
        urls = collect_urls(sites, args.lang, args.limit, client)
        logger.info("Collected %d URLs from %s (lang=%s).", len(urls), sites, args.lang)

        all_docs, all_ids, total_chars, pages_ok = [], [], 0, 0
        skipped: Counter[str] = Counter()

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(extract_page, u, client, args.retries) for u in urls]
            for n, fut in enumerate(as_completed(futures), 1):
                result = fut.result()
                if result.skip_reason:
                    skipped[result.skip_reason] += 1
                else:
                    docs, ids = build_documents(result.url, result.title, result.text, settings)
                    if docs:
                        pages_ok += 1
                        all_docs.extend(docs)
                        all_ids.extend(ids)
                        total_chars += sum(len(d.page_content) for d in docs)
                    else:
                        skipped["empty_content"] += 1
                if n % 100 == 0:
                    logger.info("processed %d/%d pages...", n, len(urls))

    est_tokens = total_chars / 4  # rough chars->tokens heuristic
    est_cost = est_tokens / 1_000_000 * args.price
    logger.info(
        "Pages with content: %d | chunks: %d | ~%s tokens | est. embedding cost ~$%.4f",
        pages_ok, len(all_docs), f"{int(est_tokens):,}", est_cost,
    )
    if skipped:
        logger.info("Skipped pages by reason: %s", dict(skipped))

    if args.dry_run:
        logger.info("Dry run: no embeddings created, nothing written to the database.")
        return 0

    if not all_docs:
        logger.error("Nothing to index.")
        return 1

    from rag.clients import get_vectorstore

    if args.reset:
        try:
            get_vectorstore().delete_collection()
            logger.info("Reset: cleared existing collection '%s'.", settings.collection)
        except Exception:
            logger.warning("Reset requested but clearing the collection failed; continuing.")

    store = get_vectorstore()  # recreates the collection if it was reset
    logger.info("Embedding + upserting %d chunks into pgvector...", len(all_docs))
    for start in range(0, len(all_docs), args.batch):
        batch_docs = all_docs[start:start + args.batch]
        batch_ids = all_ids[start:start + args.batch]
        store.add_documents(batch_docs, ids=batch_ids)
        logger.info("upserted %d/%d", min(start + args.batch, len(all_docs)), len(all_docs))

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
