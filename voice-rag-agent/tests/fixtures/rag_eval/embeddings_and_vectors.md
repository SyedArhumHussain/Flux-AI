# Embeddings

## Semantic Vectors

An embedding model turns a piece of text into a fixed-length numeric
vector such that texts with similar meaning land close together in vector
space, even when they don't share exact words. This is what lets dense
retrieval find a paraphrase of a question rather than only exact keyword
matches.

## Model Choice

The default embedding model is `text-embedding-3-large`, configured via
`EMBEDDING_MODEL`. Swapping embedding providers should not require
changing any retrieval or storage code, since the embedding interface is
provider-agnostic.

## Vector Similarity

Cosine similarity measures the angle between two vectors and is the
standard comparison for normalized embeddings, returning a score between
minus one and one where higher means more similar.
