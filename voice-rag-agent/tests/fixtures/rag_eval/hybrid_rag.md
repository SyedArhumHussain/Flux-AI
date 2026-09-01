# Hybrid Retrieval

## Why Dense Alone Is Not Enough

Voice queries tend to be short and colloquial, but they frequently contain
exact terms such as product names, order IDs, and proper nouns. Dense
embedding search is good at semantic similarity but often under-retrieves
these precise terms, because a rare token barely moves a dense vector.

## Sparse Search Fills the Gap

Sparse retrieval, typically BM25, matches exact keywords reliably. Fusing
dense and sparse scores gives both semantic recall and exact-term
precision.

## The Fusion Formula

The final relevance score blends the two signals:

```
final_score = alpha * dense_score + (1 - alpha) * sparse_score
```

The blend weight alpha is tunable and defaults to 0.5 until real query
logs are available to tune it properly.
