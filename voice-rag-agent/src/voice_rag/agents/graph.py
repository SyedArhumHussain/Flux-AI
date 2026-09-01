"""LangGraph orchestration graph for the Voice-RAG agent.

The entry node is the **Fast Router** (`router` — `agents/router.py`,
`docs/adr/0006-fast-router.md`): every turn is classified into one of
four routes *before* any retrieval or generation happens, and the graph's
conditional edges dispatch on that classification so RAG/tool work only
ever runs when it's actually needed. The RAG route additionally passes
through a **multi-tier cache check** (`cache_lookup` — `cache/`,
`docs/adr/0007-multi-tier-caching.md`) before retrieval, so a cache hit
skips retrieval/generation entirely:

    router --FAST----> fast -----------------------------------------> END
    router --RAG-----> cache_lookup --HIT----------------------------> END
                              `--MISS--> retrieve -> generate -> cache_store -> END
    router --TOOL----> tool (real, mock backends -- ADR 0008) --------> END
    router --FALLBACK-> fallback --------------------------------------> END

`retrieve`/`generate` are real (dense + sparse RRF fusion, then lexical
reranking — `docs/adr/0002-hybrid-rrf-retrieval.md` /
`docs/adr/0003-lexical-reranking.md` / `docs/adr/0004-wiring-retrieval-into-the-graph.md`;
grounded streaming LLM generation — `docs/adr/0005-streaming-llm-generation.md`).
`tool` is real too — `tools/` (`docs/adr/0008-tool-architecture.md`), two
mock tools (`customer_lookup`, `order_status`) behind a strict-timeout,
bounded-retry execution wrapper; TOOL intents beyond those two still get
the original graceful deflection. The real-time voice transport
(`src/voice_rag/voice/`) that would actually speak `response_text` is
still not built (Phase 1).

Rules for every node added to this graph (see CLAUDE.md):
  - Must be on/off the critical path deliberately — no node may block TTFA
    unless its budget is accounted for in latency_budgets.yaml.
  - `generate` must only produce claims supported by `retrieved_chunks`;
    it must never fabricate information not present in retrieved sources.
"""

from __future__ import annotations

import asyncio

from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from voice_rag.agents.router import Route, route_query
from voice_rag.agents.state import AgentState, RetrievedChunk
from voice_rag.cache.manager import get_cache_manager
from voice_rag.config import get_settings
from voice_rag.llm.providers import get_llm_provider
from voice_rag.llm.streaming import stream_response
from voice_rag.rag.retriever import get_retriever
from voice_rag.tools.execution import execute_tool
from voice_rag.tools.registry import get_tool_registry
from voice_rag.utils.latency import LatencyTracker, Stage
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)

# Fixed, deterministic responses for the two ways generation can fail to
# produce a real, grounded answer — never generated text, so neither can
# itself be a fabrication (CLAUDE.md rule 4). See `generate_node`.
_NO_EVIDENCE_RESPONSE = (
    "I don't have any information about that. Would you like me to look into it?"
)
_GENERATION_FAILED_RESPONSE = (
    "I'm having trouble putting that into words right now. Could you try again?"
)

# Canned, templated replies for FAST-routed turns — keyed by
# `RouteDecision.matched_pattern` from `agents/router.py`'s heuristic
# tier. No LLM call, no retrieval: these make no factual claim, so
# there's nothing to fabricate, but see `fast_node`'s docstring for why
# `response_is_grounded` is still `False`.
_FAST_RESPONSES: dict[str, str] = {
    "greeting": "Hi there! How can I help you today?",
    "farewell": "Thanks for calling. Have a great day!",
    "thanks": "You're welcome! Is there anything else I can help with?",
    "acknowledgment": "Got it. What can I help you with?",
    "smalltalk": "I'm doing well, thanks for asking! What can I help you with?",
    "yes_no": "Got it. What would you like to do next?",
}
_FAST_DEFAULT_RESPONSE = "Hi! What can I help you with today?"

# TOOL route reaches a real node the moment the router exists, unlike
# `rag/retriever.py:NotImplementedRetriever` (a placeholder nothing calls
# live yet) — so it must degrade gracefully rather than raise, and must
# never claim to have completed an action it can't perform (CLAUDE.md
# rule 4's grounding principle, extended to actions). Fixed, deterministic
# responses for every way `tool_node` (`docs/adr/0008-tool-architecture.md`)
# can fail to produce a real tool answer — never generated text, so none
# of these can themselves be a fabrication, same contract
# `_NO_EVIDENCE_RESPONSE`/`_GENERATION_FAILED_RESPONSE` already follow.
_TOOL_NOT_YET_SUPPORTED_RESPONSE = (
    "I'm not able to complete that kind of request yet, but I can help you find "
    "information instead. What would you like to know?"
)
_TOOL_INPUT_NOT_UNDERSTOOD_RESPONSE = (
    "I didn't catch an ID in that — could you give me the number and try again?"
)
_TOOL_EXECUTION_FAILED_RESPONSE = (
    "I'm having trouble accessing that information right now. Please try again in a moment."
)

_FALLBACK_RESPONSE = "I'm not able to help with that. Is there something else I can help you with?"


async def router_node(state: AgentState) -> dict:
    """Entry node: classifies `user_transcript` into `Route.FAST`/`RAG`/
    `TOOL`/`FALLBACK` via `agents/router.py:route_query()` — deterministic,
    heuristic-first with an embedding-similarity fallback tier, **no LLM
    call** (CLAUDE.md rule 1: the router must be extremely low latency).
    `build_graph()`'s conditional edges use `state["route"]` to skip
    `retrieve`/`generate`/`tool` entirely for routes that don't need them
    — see `docs/adr/0006-fast-router.md`.

    Measured against the new `router` stage budget
    (`configs/latency_budgets.yaml`, 10ms) via `LatencyTracker`; the
    duration lands in `state["latency_ms"]["router"]`. `route_query()` is
    pure Python (no I/O) and not expected to raise, but this node still
    fails soft — defaulting to `Route.RAG`, the safe "at least try"
    fallback `agents/router.py`'s own module docstring already uses as
    the default for low-confidence input — rather than crashing the turn,
    matching every other node's error-handling contract in this graph.
    """
    query = state.get("user_transcript", "")
    settings = get_settings()
    tracker = LatencyTracker(budgets=settings.latency_budgets)
    try:
        with tracker.measure(Stage.ROUTER):
            decision = route_query(query)
    except Exception:
        logger.exception("router_node: classification failed, defaulting to RAG")
        decision = None

    (stage_result,) = tracker.results()
    if decision is None:
        route, confidence, method, pattern = Route.RAG, 0.0, "error_fallback", None
    else:
        route, confidence, method, pattern = (
            decision.route,
            decision.confidence,
            decision.method,
            decision.matched_pattern,
        )

    logger.debug(
        "router_node: query=%r route=%s method=%s confidence=%.2f duration_ms=%.3f",
        query,
        route.value,
        method,
        confidence,
        stage_result.duration_ms,
    )
    latency_ms = {**state.get("latency_ms", {}), "router": stage_result.duration_ms}
    return {
        "route": route.value,
        "route_confidence": confidence,
        "route_method": method,
        "route_pattern": pattern,
        "latency_ms": latency_ms,
    }


def _select_route(state: AgentState) -> str:
    """Conditional-edge selector: reads the router's decision back out of
    state. Defaults to RAG if `route` is somehow missing (should not
    happen — `router_node` always sets it, including on its own
    fail-soft path)."""
    return state.get("route", Route.RAG.value)


async def fast_node(state: AgentState) -> dict:
    """Canned, templated response for FAST-routed turns (greetings,
    farewells, thanks, simple acknowledgments/smalltalk) — no retrieval,
    no LLM call. `response_is_grounded` is `False`: the field means
    "supported by retrieved evidence" (`AgentState`'s own contract), and
    this path never populates `retrieved_chunks` — there's simply no
    evidence question to answer, not a refusal. Nothing here makes a
    factual claim, so there's nothing to fabricate either way.
    """
    pattern = state.get("route_pattern")
    response_text = _FAST_RESPONSES.get(pattern, _FAST_DEFAULT_RESPONSE)
    logger.debug("fast_node: pattern=%s response=%r", pattern, response_text)
    return {"response_text": response_text, "response_is_grounded": False}


async def tool_node(state: AgentState) -> dict:
    """Real tool execution (`tools/`, `docs/adr/0008-tool-architecture.md`)
    — only reached on the TOOL route. Four steps, each with its own
    graceful-fallback exit so nothing here ever raises into the graph:

    1. **Select** a tool via `ToolRegistry.select_for_query()` (keyword
       overlap against `user_transcript`, independent of
       `agents/router.py`'s own `route_pattern` — see `tools/base.py`'s
       docstring for why). No match -> the same
       `_TOOL_NOT_YET_SUPPORTED_RESPONSE` this route has always returned
       (unchanged for TOOL intents that aren't `customer_lookup`/
       `order_status`, e.g. `cancel`/`book_schedule`/`update_account` —
       still genuinely unbuilt, ADR 0006).
    2. **Extract + validate** typed input (`tool.extract_arguments()`,
       regex-based mock slot extraction, then `tool.input_model(**args)`
       — a Pydantic `ValidationError` here means "couldn't understand
       the ID," not a system failure.
    3. **Check L1 cache** (`cache/session_cache.py`'s tool-output tier,
       via `CacheManager.get_cached_tool_output()` — closes the gap ADR
       0007 flagged) for an identical call already made this session;
       skips execution/timeout/retries entirely on a hit.
    4. **Execute** (`tools/execution.py:execute_tool()`) under a hard
       per-attempt timeout plus bounded retries on transient failures,
       itself wrapped in one more `asyncio.wait_for` as a defense-in-depth
       outer cutoff (`Settings.tool_overall_timeout_seconds`) — measured
       against the `tool_execution` stage budget (200ms,
       `configs/latency_budgets.yaml`) via `LatencyTracker`.

    `response_is_grounded` is `True` only when a tool actually executed
    successfully (found or not-found are both real, grounded answers —
    the backend was genuinely consulted); `False` for every failure path,
    same as `generate_node`'s no-evidence/generation-failure cases.
    """
    query = state.get("user_transcript", "")
    settings = get_settings()
    namespace = state.get("namespace") or settings.cache_default_namespace
    session_id = state.get("session_id", "")

    registry = get_tool_registry()
    tool = registry.select_for_query(query)
    if tool is None:
        logger.debug("tool_node: no registered tool matched query=%r", query)
        return {
            "response_text": _TOOL_NOT_YET_SUPPORTED_RESPONSE,
            "response_is_grounded": False,
            "tool_name": None,
            "tool_success": False,
        }

    raw_args = tool.extract_arguments(query)
    try:
        tool_input = tool.input_model(**raw_args)
    except ValidationError:
        logger.debug(
            "tool_node: tool=%s could not validate extracted args=%r from query=%r",
            tool.name,
            raw_args,
            query,
        )
        return {
            "response_text": _TOOL_INPUT_NOT_UNDERSTOOD_RESPONSE,
            "response_is_grounded": False,
            "tool_name": tool.name,
            "tool_success": False,
        }

    cache_manager = get_cache_manager()
    args_key = tool_input.model_dump_json()
    cached_result = None
    if session_id:
        try:
            cached_result = cache_manager.get_cached_tool_output(
                session_id, tool.name, args_key, namespace=namespace
            )
        except Exception:
            logger.exception("tool_node: L1 tool-output cache read failed, executing normally")

    if cached_result is not None:
        logger.debug("tool_node: tool=%s L1 cache hit args_key=%s", tool.name, args_key)
        return {
            "response_text": tool.render(cached_result),
            # Grounded because a real execution produced this result
            # (only successful outcomes are ever cached, below) — a
            # cached "not found" is exactly as grounded as a cached
            # "found," same reasoning as the fresh-execution path.
            "response_is_grounded": True,
            "tool_name": tool.name,
            "tool_success": True,
            "latency_ms": {**state.get("latency_ms", {}), "tool_execution": 0.0},
        }

    tracker = LatencyTracker(budgets=settings.latency_budgets)
    outcome = None
    try:
        with tracker.measure(Stage.TOOL_EXECUTION):
            outcome = await asyncio.wait_for(
                execute_tool(
                    tool,
                    tool_input,
                    timeout_seconds=settings.tool_timeout_seconds,
                    max_retries=settings.tool_max_retries,
                    backoff_base_seconds=settings.tool_retry_backoff_seconds,
                ),
                timeout=settings.tool_overall_timeout_seconds,
            )
    except Exception:
        # execute_tool() itself never raises (always returns a
        # ToolExecutionOutcome) -- this only catches the outer
        # asyncio.wait_for's own TimeoutError (defense in depth) or a
        # genuinely unexpected error, so tool_node still never crashes
        # the turn.
        logger.exception("tool_node: unexpected failure running tool=%s", tool.name)

    (stage_result,) = tracker.results()
    latency_ms = {**state.get("latency_ms", {}), "tool_execution": stage_result.duration_ms}

    if outcome is None or not outcome.success:
        logger.warning(
            "tool_node: tool=%s failed attempts=%s error_kind=%s",
            tool.name,
            outcome.attempts if outcome else 0,
            outcome.error_kind if outcome else "outer_timeout",
        )
        return {
            "response_text": _TOOL_EXECUTION_FAILED_RESPONSE,
            "response_is_grounded": False,
            "tool_name": tool.name,
            "tool_success": False,
            "latency_ms": latency_ms,
        }

    if session_id:
        try:
            cache_manager.cache_tool_output(
                session_id, tool.name, args_key, outcome.result, namespace=namespace
            )
        except Exception:
            logger.exception("tool_node: L1 tool-output cache write failed, response is unaffected")

    logger.debug(
        "tool_node: tool=%s success found=%s attempts=%d duration_ms=%.1f",
        tool.name,
        outcome.result.found,
        outcome.attempts,
        stage_result.duration_ms,
    )
    return {
        "response_text": tool.render(outcome.result),
        # Grounded whenever the backend was genuinely consulted, whether
        # or not a record was found — "no such order exists" is just as
        # much a real, backend-verified answer as "here's your order."
        # Only the failure paths above (no tool matched, bad input, the
        # backend itself unreachable) are ungrounded.
        "response_is_grounded": True,
        "tool_name": tool.name,
        "tool_success": True,
        "latency_ms": latency_ms,
    }


async def fallback_node(state: AgentState) -> dict:
    """Deterministic deflection for requests the router is *confident*
    are out of scope (not merely unsure about — see
    `agents/router.py`'s module docstring for why RAG, not FALLBACK, is
    the default for ambiguous input). Never attempts retrieval or
    generation, so there's no chance of fabricating an answer to
    something already judged out of scope."""
    logger.debug("fallback_node: FALLBACK route reached")
    return {"response_text": _FALLBACK_RESPONSE, "response_is_grounded": False}


async def cache_lookup_node(state: AgentState) -> dict:
    """Pre-retrieval cache check (`cache/`, `docs/adr/0007-multi-tier-caching.md`)
    — only reached on the RAG route, before `retrieve_node`. Tries
    `cache/manager.py:CacheManager.lookup_response()` (L2 exact match,
    then L3 semantic match) under the `cache_lookup` stage budget
    (`configs/latency_budgets.yaml`, 5ms). A hit short-circuits the rest
    of the turn — `build_graph()`'s conditional edges route straight to
    `END`, never reaching `retrieve_node`/`generate_node` at all, the
    same "actually skip the nodes" contract ADR 0006 established for
    FAST/TOOL/FALLBACK (proven by tests, not just designed that way — see
    `tests/unit/test_graph.py`). A miss falls through to `retrieve_node`
    exactly as if this node didn't exist.

    Fails soft like every other node in this graph: an unexpected
    exception is caught, logged, and treated as a miss rather than
    crashing the turn — a cache is an optimization, never a correctness
    dependency.
    """
    query = state.get("user_transcript", "")
    settings = get_settings()
    namespace = state.get("namespace") or settings.cache_default_namespace
    tracker = LatencyTracker(budgets=settings.latency_budgets)
    result = None
    try:
        with tracker.measure(Stage.CACHE_LOOKUP):
            result = get_cache_manager().lookup_response(query, namespace=namespace)
    except Exception:
        logger.exception("cache_lookup_node: lookup failed, degrading to a cache miss")

    (stage_result,) = tracker.results()
    latency_ms = {**state.get("latency_ms", {}), "cache_lookup": stage_result.duration_ms}

    if result is None:
        logger.debug(
            "cache_lookup_node: query=%r namespace=%s miss duration_ms=%.3f",
            query,
            namespace,
            stage_result.duration_ms,
        )
        return {"cache_hit": False, "cache_tier": None, "latency_ms": latency_ms}

    logger.debug(
        "cache_lookup_node: query=%r namespace=%s hit tier=%s similarity=%.3f duration_ms=%.3f",
        query,
        namespace,
        result.tier,
        result.similarity,
        stage_result.duration_ms,
    )
    # retrieve/generate never run on a hit — this is the only place left
    # to record the turn into L1 session history.
    session_id = state.get("session_id", "")
    if session_id:
        get_cache_manager().record_turn(
            session_id, query, result.response.response_text, namespace=namespace
        )
    return {
        "cache_hit": True,
        "cache_tier": result.tier,
        "response_text": result.response.response_text,
        "response_is_grounded": result.response.response_is_grounded,
        "retrieved_chunks": result.response.retrieved_chunks,
        "latency_ms": latency_ms,
    }


def _select_cache_result(state: AgentState) -> str:
    """Conditional-edge selector: "hit" routes straight to `END`, "miss"
    falls through to `retrieve`. Defaults to "miss" if `cache_hit` is
    somehow missing — same fail-open-to-the-normal-path contract
    `_select_route` uses for its own missing-state default."""
    return "hit" if state.get("cache_hit") else "miss"


async def retrieve_node(state: AgentState) -> dict:
    """Hybrid RAG retrieval (dense + sparse RRF fusion) + lexical
    reranking, via `rag/retriever.py:get_retriever()` — see
    `docs/adr/0002-hybrid-rrf-retrieval.md` and
    `docs/adr/0003-lexical-reranking.md` for what that pipeline is and
    the evaluation behind it.

    Only reached on the RAG route (`build_graph()`'s conditional edges)
    — the Fast Router (`docs/adr/0006-fast-router.md`) already decided
    this turn needs retrieval before this node runs at all.

    Measured against the `retrieval` stage budget
    (`configs/latency_budgets.yaml`, `CLAUDE.md` rule 1) via
    `LatencyTracker`; the duration lands in `state["latency_ms"]` per
    `docs/development/langgraph_development.md`.

    Returns no chunks — not an error — both when the retriever is
    unconfigured (no `RAG_INDEX_PATH`/`RAG_DOCS_DIR`, see
    `data/README.md`) and when retrieval itself raises: the graph
    degrades gracefully (`docs/development/langgraph_development.md`
    "Error handling") rather than failing the turn, and `generate_node`
    treats an empty `retrieved_chunks` as "say I don't know," never
    fabricate (CLAUDE.md rule 4).
    """
    settings = get_settings()
    query = state.get("user_transcript", "")

    tracker = LatencyTracker(budgets=settings.latency_budgets)
    chunks: list[RetrievedChunk] = []
    try:
        with tracker.measure(Stage.RETRIEVAL):
            chunks = await get_retriever().retrieve(query, top_k=settings.rag_top_k)
    except Exception:
        logger.exception("retrieve_node: retrieval failed, degrading to no retrieved chunks")

    stage_results = tracker.results()
    duration_ms = stage_results[0].duration_ms if stage_results else 0.0
    logger.debug(
        "retrieve_node: query=%r chunks=%d duration_ms=%.1f",
        query,
        len(chunks),
        duration_ms,
    )
    latency_ms = {**state.get("latency_ms", {}), "retrieval": duration_ms}
    return {"retrieved_chunks": chunks, "latency_ms": latency_ms}


async def generate_node(state: AgentState) -> dict:
    """Grounded streaming LLM generation via `llm/streaming.py:stream_response()`
    — see `docs/adr/0005-streaming-llm-generation.md`.

    Only reached on the RAG route, after `retrieve_node` — the Fast
    Router (`docs/adr/0006-fast-router.md`) already decided this turn
    needs an LLM call before this node runs at all.

    Guardrails (conversational/voice-appropriate phrasing, "no evidence,
    no factual claim," never naming internal RAG mechanics) are enforced
    in the system prompt (`llm/prompts.py`), per CLAUDE.md rule 4. When
    `retrieved_chunks` is empty, this node never calls the LLM at all — a
    fixed, deterministic response is returned instead, so grounding for
    the "nothing retrieved" case doesn't depend on model compliance. This
    is defense in depth on top of the same instruction in the prompt,
    which still covers the "chunks present but don't actually answer the
    question" case, which only the model can judge.

    Time-to-first-token (TTFT) — not total generation time — is measured
    against the `llm_ttft` stage budget (`configs/latency_budgets.yaml`,
    CLAUDE.md rule 1) via `LatencyTracker`, isolated by awaiting only the
    stream's first item inside the tracked block; the rest of the stream
    is then drained untracked (no budget applies to total generation
    time — CLAUDE.md rule 1: "retrieval should return as soon as a
    sufficient top-k is available," the same "don't wait for the whole
    thing" principle applied to generation). The duration lands in
    `state["latency_ms"]["llm_ttft"]` per
    `docs/development/langgraph_development.md`.

    `response_text` is a fully-buffered string (`AgentState` is flat and
    serializable — CLAUDE.md rule 2), not a live stream: a future
    incremental TTS hand-off (Phase 1, `voice/`) will need to consume
    `stream_response()` directly rather than reading it back out of
    state a token at a time.

    Fails soft on a mid-stream generation error: caught, logged, and
    degrades to a fixed response rather than crashing the turn — same
    "error handling" contract `retrieve_node` follows
    (`docs/development/langgraph_development.md`).
    """
    chunks = state.get("retrieved_chunks", [])
    query = state.get("user_transcript", "")

    if not chunks:
        logger.debug("generate_node: no retrieved_chunks, skipping the LLM call")
        return {
            "response_text": _NO_EVIDENCE_RESPONSE,
            "response_is_grounded": False,
            # 0.0 means "no LLM call was made," not "an instant one was."
            "latency_ms": {**state.get("latency_ms", {}), "llm_ttft": 0.0},
        }

    settings = get_settings()
    tracker = LatencyTracker(budgets=settings.latency_budgets)
    tokens: list[str] = []
    ttft_ms = 0.0
    try:
        token_stream = stream_response(query, chunks, provider=get_llm_provider())
        with tracker.measure(Stage.LLM_TTFT):
            first_token = await anext(token_stream)
        (ttft_result,) = tracker.results()
        ttft_ms = ttft_result.duration_ms
        tokens.append(first_token)
        async for token in token_stream:
            tokens.append(token)
    except StopAsyncIteration:
        pass  # provider produced zero tokens; falls back to _NO_EVIDENCE_RESPONSE below
    except Exception:
        logger.exception("generate_node: generation failed, degrading to a safe response")
        return {
            "response_text": _GENERATION_FAILED_RESPONSE,
            "response_is_grounded": False,
            "latency_ms": {**state.get("latency_ms", {}), "llm_ttft": ttft_ms},
        }

    response_text = "".join(tokens).strip()
    grounded = bool(response_text)
    logger.debug(
        "generate_node: query=%r chunks=%d ttft_ms=%.1f response_chars=%d",
        query,
        len(chunks),
        ttft_ms,
        len(response_text),
    )
    latency_ms = {**state.get("latency_ms", {}), "llm_ttft": ttft_ms}
    return {
        "response_text": response_text if grounded else _NO_EVIDENCE_RESPONSE,
        "response_is_grounded": grounded,
        "latency_ms": latency_ms,
    }


async def cache_store_node(state: AgentState) -> dict:
    """Post-generation write-back (`cache/`, `docs/adr/0007-multi-tier-caching.md`)
    — only reached on the RAG route, after `generate_node`, and only on a
    cache *miss* (a hit already returned from `cache_lookup_node`
    straight to `END`, per `build_graph()`'s conditional edges).

    Writes L2 (exact) and L3 (semantic) only for a **grounded** response
    — never caches `_NO_EVIDENCE_RESPONSE` or `_GENERATION_FAILED_RESPONSE`:
    caching either risks serving a stale negative once the knowledge base
    is re-ingested or the LLM provider recovers, which is a worse failure
    mode than one extra retrieval+generation call. Always records L1
    session history regardless of grounding, so a "sorry, I don't know"
    turn still counts toward conversation memory.

    Fails soft: a cache-write failure is caught, logged, and does not
    affect the response `generate_node` already produced — this node's
    only job is caching for *future* turns, never the current one.
    """
    query = state.get("user_transcript", "")
    settings = get_settings()
    namespace = state.get("namespace") or settings.cache_default_namespace
    session_id = state.get("session_id", "")
    response_text = state.get("response_text", "")
    grounded = state.get("response_is_grounded", False)
    chunks = state.get("retrieved_chunks", [])

    try:
        manager = get_cache_manager()
        if grounded and response_text:
            manager.store_response(query, response_text, grounded, chunks, namespace=namespace)
        if session_id:
            manager.record_turn(session_id, query, response_text, namespace=namespace)
    except Exception:
        logger.exception("cache_store_node: cache write failed, response is unaffected")

    return {}


def build_graph() -> StateGraph:
    """Construct (but do not compile) the conversation graph."""
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("fast", fast_node)
    graph.add_node("cache_lookup", cache_lookup_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("cache_store", cache_store_node)
    graph.add_node("tool", tool_node)
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        _select_route,
        {
            Route.FAST.value: "fast",
            Route.RAG.value: "cache_lookup",
            Route.TOOL.value: "tool",
            Route.FALLBACK.value: "fallback",
        },
    )
    graph.add_conditional_edges(
        "cache_lookup",
        _select_cache_result,
        {"hit": END, "miss": "retrieve"},
    )
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "cache_store")
    graph.add_edge("fast", END)
    graph.add_edge("cache_store", END)
    graph.add_edge("tool", END)
    graph.add_edge("fallback", END)

    return graph


def compile_graph():
    """Build and compile the graph for execution."""
    return build_graph().compile()
