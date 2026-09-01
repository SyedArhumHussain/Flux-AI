# Latency Budgets

## Time-To-First-Audio

TTFA is the north-star metric for the voice agent. The target is a p50
under 500 milliseconds end to end, from the caller finishing a sentence to
the first byte of spoken reply reaching them.

## Critical Path Stages

The critical path has four budgeted stages:

- STT finalization: 150ms, handled by Deepgram Nova-3 streaming.
- Retrieval: 120ms, handled by the RAG pipeline.
- LLM time-to-first-token: 150ms, handled by the streaming LLM.
- TTS time-to-first-byte: 80ms, handled by Cartesia.

Every stage must be measured with the LatencyTracker utility. A stage with
no declared budget does not belong on the critical path.

## Breach Handling

If a stage exceeds its budget, the tracker logs a warning at minimum.
Breaches are never silently downgraded to debug-level logging.
