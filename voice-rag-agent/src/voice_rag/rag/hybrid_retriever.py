"""Hybrid (dense + sparse) retrieval via Reciprocal Rank Fusion (RRF).

Why RRF instead of the `final_score = alpha * dense + (1 - alpha) * sparse`
formula sketched in `docs/development/rag_development.md` /
`Settings.rag_hybrid_alpha`: cosine similarity (bounded, roughly [0, 1])
and BM25 (unbounded, corpus-dependent scale) are not comparable numbers,
so a linear blend needs score normalization to mean anything — and a
normalization scheme (min-max? z-score? per-query? per-corpus?) is itself
an extra, easy-to-get-wrong design decision. RRF sidesteps this entirely
by fusing on *rank*, not raw score. See
`docs/adr/0002-hybrid-rrf-retrieval.md` for the full comparison and the
evaluation this decision was checked against.
"""

from __future__ import annotations

import asyncio

from voice_rag.rag.config import RagConfig
from voice_rag.rag.dense_retriever import DenseRetriever
from voice_rag.rag.filtering import MetadataFilter
from voice_rag.rag.sparse_retriever import SparseRetriever
from voice_rag.rag.tokenize import tokenize
from voice_rag.rag.types import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChunk]],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Merge named ranked lists of `RetrievedChunk` into one ranked list.

    For each list a chunk appears in, it earns `1 / (k + rank)` (`rank` is
    1-indexed position in that list); a chunk's fused score is the sum
    across every list it appears in. Chunks are matched by `chunk_id`.
    Ties are broken by the underlying (pre-fusion) score of the
    highest-scoring occurrence, then by `chunk_id`, so output order is
    deterministic.

    The returned chunks carry the fused RRF score in `.score` and
    `.metadata["retrieval_methods"]` listing which method(s) contributed;
    `.method` is `"hybrid"` when more than one method contributed, or the
    single contributing method's name otherwise.
    """
    rrf_scores: dict[str, float] = {}
    representative: dict[str, RetrievedChunk] = {}
    contributing_methods: dict[str, set[str]] = {}

    for method, results in ranked_lists.items():
        for rank, chunk in enumerate(results, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            contributing_methods.setdefault(chunk.chunk_id, set()).add(method)
            current_best = representative.get(chunk.chunk_id)
            if current_best is None or chunk.score > current_best.score:
                representative[chunk.chunk_id] = chunk

    fused: list[RetrievedChunk] = []
    for chunk_id, rrf_score in rrf_scores.items():
        base = representative[chunk_id]
        methods = sorted(contributing_methods[chunk_id])
        fused.append(
            base.model_copy(
                update={
                    "score": rrf_score,
                    "method": "hybrid" if len(methods) > 1 else methods[0],
                    "metadata": {**base.metadata, "retrieval_methods": methods},
                }
            )
        )

    fused.sort(key=lambda c: (-c.score, c.chunk_id))
    return fused


def deduplicate(
    results: list[RetrievedChunk],
    similarity_threshold: float = 0.92,
) -> list[RetrievedChunk]:
    """Greedy near-duplicate removal, assuming `results` is already ranked
    best-first (as `reciprocal_rank_fusion` returns).

    Two chunks are near-duplicates when the Jaccard similarity of their
    token sets meets `similarity_threshold` — this catches, e.g., two
    heavily-overlapping windows from `FixedSizeChunker`'s overlap without
    discarding chunks that merely share vocabulary. `similarity_threshold
    >= 1.0` only removes exact-text duplicates.
    """
    kept: list[RetrievedChunk] = []
    kept_token_sets: list[set[str]] = []
    for chunk in results:
        tokens = set(tokenize(chunk.text))
        is_duplicate = False
        for other_tokens in kept_token_sets:
            union = tokens | other_tokens
            if not union:
                continue
            jaccard = len(tokens & other_tokens) / len(union)
            if jaccard >= similarity_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(chunk)
            kept_token_sets.append(tokens)
    return kept


class HybridRetriever:
    """Dense + sparse retrieval, fused with RRF.

    Each method is asked for a wider candidate pool than the final
    `top_k` (`RagConfig.hybrid_candidate_multiplier`/`hybrid_min_candidate_k`)
    so a chunk that only one method ranks highly still has a fair shot at
    the fused top_k, deduplicated (`deduplicate`), and only then truncated
    to `top_k` — this final list *is* the evidence handed to the LLM for
    grounding (`RetrievedChunk.source` is always populated; see
    `CLAUDE.md` rule 4).
    """

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        config: RagConfig | None = None,
    ):
        self.dense = dense
        self.sparse = sparse
        self.config = config if config is not None else RagConfig()

    def _candidate_k(self, top_k: int) -> int:
        return max(
            top_k * self.config.hybrid_candidate_multiplier,
            self.config.hybrid_min_candidate_k,
        )

    def _fuse(
        self,
        dense_results: list[RetrievedChunk],
        sparse_results: list[RetrievedChunk],
        top_k: int,
        score_threshold: float | None,
    ) -> list[RetrievedChunk]:
        fused = reciprocal_rank_fusion(
            {"dense": dense_results, "sparse": sparse_results}, k=self.config.rrf_k
        )
        fused = deduplicate(fused, similarity_threshold=self.config.dedup_similarity_threshold)
        resolved_threshold = (
            score_threshold if score_threshold is not None else self.config.score_threshold
        )
        fused = [c for c in fused if c.score >= resolved_threshold]
        return fused[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Sequential dense-then-sparse retrieval + RRF fusion.

        Prefer `aretrieve` for the concurrent path (`asyncio.gather`) —
        this sync version exists for simple/non-async call sites and
        tests, matching `DenseRetriever`/`SparseRetriever`'s own
        sync+async pattern.
        """
        if not query.strip():
            return []
        resolved_top_k = top_k if top_k is not None else self.config.top_k
        candidate_k = self._candidate_k(resolved_top_k)

        # score_threshold=0.0 here deliberately: `score_threshold` (arg or
        # config) is a threshold on the *fused* RRF score, applied once in
        # `_fuse` — cosine/BM25 raw scores aren't the number the caller
        # means. 0.0 is a no-op pre-fusion filter for both (cosine on
        # non-negative hashed vectors, and BM25Index already excludes
        # zero-overlap chunks).
        dense_results = self.dense.retrieve(
            query, top_k=candidate_k, score_threshold=0.0, metadata_filter=metadata_filter
        )
        sparse_results = self.sparse.retrieve(
            query, top_k=candidate_k, score_threshold=0.0, metadata_filter=metadata_filter
        )
        return self._fuse(dense_results, sparse_results, resolved_top_k, score_threshold)

    async def aretrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Concurrent dense + sparse retrieval (`asyncio.gather`) + RRF
        fusion — the primary entry point this requirement asks for."""
        if not query.strip():
            return []
        resolved_top_k = top_k if top_k is not None else self.config.top_k
        candidate_k = self._candidate_k(resolved_top_k)

        dense_results, sparse_results = await asyncio.gather(
            self.dense.aretrieve(
                query, top_k=candidate_k, score_threshold=0.0, metadata_filter=metadata_filter
            ),
            self.sparse.aretrieve(
                query, top_k=candidate_k, score_threshold=0.0, metadata_filter=metadata_filter
            ),
        )
        return self._fuse(dense_results, sparse_results, resolved_top_k, score_threshold)
