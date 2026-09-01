# Orchestration

## The Conversation Graph

Every conversational turn is a graph invocation, not an ad hoc function
call. The current graph shape is `retrieve -> generate -> END`. New
capabilities are added as graph nodes and edges rather than as branches
inside one large handler.

## AgentState

State flows through a single flat, serializable object called AgentState.
It holds the session id, user transcript, retrieved chunks, response
text, a grounded flag, conversation history, and per-stage latency
numbers. LangGraph checkpoints this state for persistence and replay, so
it must stay flat — nested custom objects break checkpointing.

## Future Nodes

Query rewriting, reranking, citation verification, and tool calls will
all attach to this graph as additional nodes without changing the
underlying state contract.
