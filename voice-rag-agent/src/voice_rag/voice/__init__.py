"""Real-time voice transport/orchestration — LiveKit `Agent`/`AgentSession`
(the `livekit-agents` SDK, `[voice]` extra). See
`docs/adr/0009-livekit-voice-layer.md` for the full design.

- `config.py` — `VoiceConfig`: barge-in/endpointing tunables, `from_env()`.
- `adapter.py` — `LangGraphLLM`/`LangGraphLLMStream`/`run_turn()`: the
  **only** module that imports both `livekit.agents` and
  `voice_rag.agents.graph`. This is the decoupling seam — `agents/` has
  no knowledge of LiveKit, and nothing outside this package imports
  `livekit.agents` at all.
- `agent.py` — `build_agent()`: the LiveKit `Agent` persona, wired to
  `LangGraphLLM`.
- `providers.py` — `build_stt()`/`get_stt()`/`build_vad()`/`get_vad()`/
  `build_tts()`/`get_tts()`: real Deepgram Nova-3 STT + Silero VAD (Phase
  10, ADR 0010) + Cartesia Sonic TTS (Phase 12, ADR 0012) construction,
  `@lru_cache`d process-wide singletons `entrypoint.py` passes into
  `build_agent()`.
- `session.py` — `VoiceSession` (thin per-call data holder) +
  `build_agent_session()`/`register_event_handlers()`: `AgentSession`
  construction and lifecycle-event -> structured-log/metrics wiring.
- `metrics.py` — `VoiceMetricsTracker`: turn-level latency from
  `AgentSession`'s own state-change events, plus real STT first-partial/
  final latency from `user_input_transcribed` events (Phase 10) and real
  TTS first-audio latency from `conversation_item_added` events' own
  `tts_node_ttfb` metric (Phase 12).
- `entrypoint.py` — `entrypoint(ctx)`: connection lifecycle for one call.
- `worker.py` — `main()`: the worker process entry point
  (`python -m voice_rag.voice.worker dev`).

Requires the `voice` extra (`pip install -e ".[voice]"`) — every module
in this package imports `livekit.agents` at module scope, since (unlike
`rag/embeddings.py`'s local/hosted split) there is no dependency-free
fallback mode for a LiveKit voice layer. `providers.py` additionally
imports `livekit.plugins.deepgram`/`livekit.plugins.silero`/
`livekit.plugins.cartesia`, also part of the `voice` extra.
`tests/unit/voice/` therefore also requires the extra to run — same as
`tests/unit/llm/` requiring `anthropic`/`openai` to be installed, not a
network call.
"""
