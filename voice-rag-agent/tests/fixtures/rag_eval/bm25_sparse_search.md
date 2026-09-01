# Sparse Search

## Term Frequency and Rarity

BM25 scores a chunk against a query by rewarding chunks where the query's
terms appear often, while discounting terms that appear in most of the
corpus and are therefore not very distinguishing. A term that appears in
only a handful of documents carries much more weight than a common word.

## Length Normalization

Longer chunks are penalized slightly relative to shorter ones for the
same term frequency, so a short chunk that is entirely about the query
term isn't outranked by a long chunk that merely mentions it once.

## Exact-Term Strength

Sparse search reliably matches exact identifiers, product names, and
proper nouns that a dense embedding might blur together with similar
words — this is its main advantage over dense retrieval alone.
