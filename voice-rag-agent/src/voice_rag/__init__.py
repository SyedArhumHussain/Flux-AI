"""Voice-RAG Agent: real-time voice assistant grounded in Hybrid RAG.

Stack: LiveKit (transport) + Deepgram Nova-3 (STT) + LangGraph (orchestration)
+ Hybrid RAG (dense + sparse retrieval) + streaming LLM + Cartesia (TTS).

See CLAUDE.md for the architecture rules that govern every change in this
package, and ARCHITECTURE.md for the system design.
"""

__version__ = "0.1.0"
