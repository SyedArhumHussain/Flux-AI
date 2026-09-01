#!/usr/bin/env python
"""Ingest documents into a persisted `RagPipeline` index for the live graph.

Populates the `RAG_DOCS_DIR` -> `RAG_INDEX_PATH` graph-integration seam
(`rag/retriever.py:build_retriever` — see
`docs/adr/0004-wiring-retrieval-into-the-graph.md`): reads every supported
document (`.txt`/`.md`/`.html`/`.pdf`) out of a directory, runs them
through `RagPipeline.ingest()` (parse -> chunk -> embed -> index), and
saves the resulting dense store to disk with `RagPipeline.save()`. The
sparse (BM25) index is never separately persisted — `RagPipeline.load()`
rebuilds it from the same saved chunks (see ADR 0002), so there's only
one file to keep in sync.

This does not touch `agents/graph.py`/the Fast Router in any way — it's a
standalone data-prep step that runs before the graph does, same as
`scripts/benchmark_rag.py`/`evaluate_retrieval.py` already do.

Dependency-free by default: with no `OPENAI_API_KEY`/`RAG_EMBEDDING_PROVIDER`
set, `RagConfig.from_env()` falls back to `LocalHashingEmbeddingProvider`
(deterministic, offline). Set those in `.env` first if you want real
OpenAI embeddings instead — this script respects whatever `RagConfig`
resolves to, it doesn't hardcode a provider.

Usage:
    python scripts/ingest_docs.py
        # reads data/knowledge_base/*, writes data/index.jsonl

    python scripts/ingest_docs.py --docs-dir data/my_docs --index-path data/my_index.jsonl

After running, add this to your `.env` (printed at the end too):
    RAG_INDEX_PATH=data/index.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from voice_rag.config import DEFAULT_RAG_DOCS_DIR, DEFAULT_RAG_INDEX_PATH
from voice_rag.rag.config import RagConfig
from voice_rag.rag.pipeline import RagPipeline

_DOC_EXTENSIONS = {".md", ".txt", ".html", ".htm", ".pdf"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path(DEFAULT_RAG_DOCS_DIR),
        help=f"Directory of source documents (default: {DEFAULT_RAG_DOCS_DIR})",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=Path(DEFAULT_RAG_INDEX_PATH),
        help=f"Output path for the saved index (default: {DEFAULT_RAG_INDEX_PATH})",
    )
    args = parser.parse_args()

    if not args.docs_dir.is_dir():
        raise SystemExit(
            f"docs dir not found: {args.docs_dir}\n"
            f"Create it and drop documents ({', '.join(sorted(_DOC_EXTENSIONS))}) inside, "
            f"then re-run this script. See data/README.md."
        )

    doc_paths = sorted(p for p in args.docs_dir.iterdir() if p.suffix.lower() in _DOC_EXTENSIONS)
    if not doc_paths:
        extensions = ", ".join(sorted(_DOC_EXTENSIONS))
        raise SystemExit(f"no supported documents ({extensions}) found in {args.docs_dir}")

    # Respects RAG_EMBEDDING_PROVIDER/OPENAI_API_KEY/RAG_CHUNK_SIZE/etc. if
    # set in .env; falls back to the deterministic local hashing provider
    # otherwise — same config resolution every other rag/ script uses.
    config = RagConfig.from_env()
    pipeline = RagPipeline(config=config)
    report = pipeline.ingest(doc_paths)

    if report.chunks_created == 0:
        raise SystemExit(
            f"ingested {report.documents_ingested} document(s) but produced 0 chunks "
            f"(skipped: {report.skipped}) — nothing to save."
        )

    args.index_path.parent.mkdir(parents=True, exist_ok=True)
    pipeline.save(args.index_path)

    print(
        f"Ingested {report.documents_ingested} document(s) -> {report.chunks_created} chunks "
        f"({report.embedding_dimension}-dim, {config.embedding_provider} embeddings) "
        f"in {report.duration_ms:.1f}ms"
    )
    if report.skipped:
        print(f"Skipped {len(report.skipped)} file(s) that failed to parse: {report.skipped}")
    print(f"Saved index to {args.index_path}")
    print("\nTo use this index in the live graph, add to your .env:")
    print(f"  RAG_INDEX_PATH={args.index_path}")


if __name__ == "__main__":
    main()
