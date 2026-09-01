"""Shared lexical tokenizer.

Used by both `embeddings.py:LocalHashingEmbeddingProvider` (feature
hashing) and `sparse_retriever.py:BM25Index` (term frequency) so dense and
sparse retrieval share one notion of a "token" — deliberately, since
lexical consistency between the two matters for a hybrid system: it would
be easy to get inconsistent results if, say, sparse kept stopwords and
dense didn't.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A compact English stopword list. Filtering these out meaningfully
# improves both hashing-vector cosine signal and BM25 term weighting —
# without it, common function words dominate.
_STOPWORDS = frozenset(
    """
    a an the this that these those is are was were be been being
    to of for and or but not no nor so if than then in on at by
    from with as it its it's their they he she we you your our
    do does did doing have has had having will would can could
    should must may might shall about into over under again
    further once here there when where why how all any both
    each few more most other some such only own same too very
    just don s t
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, extract alphanumeric tokens, drop stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
