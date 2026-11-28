from __future__ import annotations

import contextvars
import json
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, TypedDict

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from interface.backend.database import (
    ConversationNotFoundError,
    connect_database,
    create_conversation,
    fetch_expanded_search_message,
    store_message_feedback,
    store_chat_message,
    store_expanded_answer,
)
from interface.backend.config import (
    DEFAULT_GENERATION_MODEL,
    DEFAULT_PLANNER_MODEL,
    DEFAULT_REFORMULATION_MODEL,
)
from interface.backend.conversation_memory import (
    remember_conversation_json_turn,
)
from interface.backend.generation import (
    generate_final_answer,
    select_answer_sources,
)
from interface.backend.orchestration_graph import RAG_ORCHESTRATION_GRAPH
from interface.backend.llm_providers import (
    LLM_MODEL_CATALOG,
    LLMProviderError,
    LLMCostTotals,
    provider_for_model,
    track_llm_costs,
)
from interface.backend.request_context import current_request_id, record_request_details
from interface.backend.schemas import ChunkSource, RagRequest, RagResponse
from interface.backend.telemetry import (
    current_trace_id,
    record_trace_score_annotations,
    telemetry_status,
    trace_operation,
)
from interface.backend.utilities import get_llm_client, normalize_model_name
from interface.backend.research_agent import run_research_agent


router = APIRouter()


ABSTAIN_ANSWER = "À première vue, je n'ai pas la réponse dans les vidéos."


class RagResponseState(TypedDict, total=False):
    """State passed between the response-pipeline steps.

    payload, answer, sources and retrieval are shared with the orchestration
    subgraph, which reads and writes them directly.
    """

    payload: dict[str, Any]
    answer: str
    sources: list[dict[str, Any]]
    retrieval: dict[str, Any]
    answer_trace: dict[str, Any]
    answer_action: str
    carousel_sources: list[dict[str, Any]]
    conversation_id: int
    message_id: int


class MessageFeedbackRequest(BaseModel):
    feedback: bool


@dataclass
class RagResponseContext:
    # LLM client of the orchestration subgraph's nodes.
    client: Any = None
    answer_client: Any = None
    stream_callback: Callable[[str], None] | None = None
    stage_callback: Callable[[str, str], None] | None = None
    response_ready_callback: Callable[[RagResponse], None] | None = None


def _runtime_context(runtime: Runtime[RagResponseContext]) -> RagResponseContext:
    return runtime.context or RagResponseContext()


def _stage_node(name: str, node: Callable[..., dict[str, Any]]):
    def wrapped(state: RagResponseState, runtime: Runtime[RagResponseContext]) -> dict[str, Any]:
        callback = _runtime_context(runtime).stage_callback
        if callback is not None:
            callback(name, "started")
        try:
            result = node(state, runtime)
        except Exception:
            if callback is not None:
                callback(name, "failed")
            raise
        if callback is not None:
            callback(name, "completed")
        return result

    return wrapped


def _response_payload(state: RagResponseState) -> RagRequest:
    return RagRequest.model_validate(state["payload"])


def _generate_response(
    state: RagResponseState,
    runtime: Runtime[RagResponseContext],
) -> dict[str, Any]:
    payload = _response_payload(state)
    retrieval = state["retrieval"]
    sources = state["sources"]
    answer = state["answer"]
    answer_client = get_llm_client()
    context = _runtime_context(runtime)
    context.answer_client = answer_client
    answer_trace: dict[str, Any] = {}
    with trace_operation(
        "generation",
        kind="CHAIN",
        input_value={
            "question": retrieval.get("contextual_question", payload.question),
            "model": retrieval["answer_model"],
            "sources": sources,
        },
    ) as generation_span:
        answer = generate_final_answer(
            answer_client,
            retrieval.get("contextual_question", payload.question),
            retrieval["answer_model"],
            retrieval,
            sources,
            answer_trace,
            retrieval.get("answer_prompt_override") or payload.answerPrompt,
            stream_callback=context.stream_callback,
        )
        normalization = answer_trace.get("action_normalization")
        if isinstance(normalization, dict):
            with trace_operation(
                "normalize_abstain_with_sources",
                kind="CHAIN",
                input_value=normalization,
            ) as normalization_span:
                normalization_span.set_output(
                    {
                        "answer": answer,
                        "action": answer_trace.get("action"),
                    }
                )
        generation_span.set_output(
            {
                "answer": answer,
                "trace": answer_trace,
            }
        )
    return {
        "answer": answer,
        "answer_trace": answer_trace,
    }


def _accept_precomputed_response(
    state: RagResponseState,
    runtime: Runtime[RagResponseContext],
) -> dict[str, Any]:
    _runtime_context(runtime).answer_client = get_llm_client()
    return {
        "answer_trace": {"action": "answer"},
    }


def _generation_route(state: RagResponseState) -> Literal["generate", "accept_precomputed"]:
    return "accept_precomputed" if state["answer"] else "generate"


def _finalize_response(
    state: RagResponseState,
    runtime: Runtime[RagResponseContext] | None = None,
) -> dict[str, Any]:
    answer = state["answer"].replace("\x00", "")
    sources = state["sources"]
    retrieval = state["retrieval"]
    answer_trace = state["answer_trace"]
    answer_action = answer_trace.get("action", "abstain")
    retrieval["answer_action"] = answer_action
    # Preserve the actual retrieval result set for offline evaluation. Carousel
    # sources only contain the citations selected after answer generation.
    retrieval["retrieved_sources"] = [
        {
            "chunk_id": source.get("chunk_id"),
            "chunk_index": source.get("chunk_index"),
            "video_url": source.get("video_url"),
        }
        for source in sources
    ]
    if answer_action == "answer":
        answer, carousel_sources = select_answer_sources(
            answer,
            sources,
            answer_trace.get("source_indexes"),
        )
    else:
        carousel_sources = []
    if answer_action == "abstain":
        # One stable wording before "Élargir la recherche ?"; the model's own
        # explanation stays in the trace.
        retrieval["abstain_detail"] = answer
        answer = ABSTAIN_ANSWER
    retrieval["answer_source_indexes"] = [
        index for index, source in enumerate(sources, start=1) if source in carousel_sources
    ]
    return {
        "answer": answer,
        "answer_action": answer_action,
        "carousel_sources": carousel_sources,
    }


def _persist_response(
    state: RagResponseState,
    runtime: Runtime[RagResponseContext],
) -> dict[str, Any]:
    payload = _response_payload(state)
    answer = state["answer"]
    retrieval = state["retrieval"]
    answer_client = _runtime_context(runtime).answer_client or get_llm_client()
    trace_id = current_trace_id()
    retrieval["telemetry"] = {
        "trace_id": trace_id,
        "project": telemetry_status().get("project"),
    }
    videos_discussed = list(dict.fromkeys(
        title
        for source in state.get("carousel_sources", [])
        if (title := str(source.get("video_title") or "").strip())
    ))
    reformulation = retrieval.get("question_reformulation") or {}
    topic_context = {
        "follow_up": bool(reformulation.get("follow_up", False)),
        "topic": str(reformulation.get("topic") or ""),
    }
    with trace_operation(
        "store_message",
        kind="RETRIEVER",
        input_value={
            "conversation_id": payload.conversationId,
            "trace_id": trace_id,
            "topic_context": topic_context,
        },
    ) as storage_span:
        conversation_id, message_id = store_chat_message(
            conversation_id=payload.conversationId,
            user_message=payload.question,
            answer_message=answer,
            trace_id=trace_id,
            answer_action=state["answer_action"],
            contextual_question=retrieval.get("contextual_question"),
            abstain_detail=retrieval.get("abstain_detail"),
            route=retrieval.get("route"),
        )
        response_ready_callback = _runtime_context(runtime).response_ready_callback
        if response_ready_callback is not None:
            response_ready_callback(
                RagResponse(
                    conversation_id=conversation_id,
                    message_id=message_id,
                    answer=answer,
                    action=state["answer_action"],
                    sources=[ChunkSource(**source) for source in state["carousel_sources"]],
                    retrieval=dict(retrieval),
                )
            )
        with trace_operation(
            "conversation_memory.update",
            kind="CHAIN",
            input_value={
                "conversation_id": conversation_id,
                "message_id": message_id,
                "question": payload.question,
                "videos_discussed": videos_discussed,
                "topic_context": topic_context,
            },
        ) as memory_span:
            memory_update = remember_conversation_json_turn(
                conversation_id,
                payload.question,
                answer,
                reformulation,
                videos_discussed=videos_discussed,
                summary_client=answer_client,
                summary_model=retrieval.get("answer_model") or DEFAULT_GENERATION_MODEL,
            )
            memory_update["topic_context"] = topic_context
            memory_span.set_output(memory_update)
        storage_span.set_session_id(conversation_id)
        storage_span.set_output(
            {
                "conversation_id": conversation_id,
                "message_id": message_id,
                "memory": memory_update,
            }
        )
    retrieval["conversation_memory"] = memory_update
    return {
        "conversation_id": conversation_id,
        "message_id": message_id,
    }


def build_rag_response_graph():
    graph = StateGraph(
        RagResponseState,
        context_schema=RagResponseContext,
    )
    # Added as a subgraph, not called from a node, so LangGraph Studio shows
    # the whole pipeline in one graph. It reports its own "orchestrate" stage.
    graph.add_node("orchestrate", RAG_ORCHESTRATION_GRAPH)
    graph.add_node("generate", _stage_node("generate", _generate_response))
    graph.add_node("accept_precomputed", _stage_node("accept_precomputed", _accept_precomputed_response))
    graph.add_node("finalize", _stage_node("finalize", _finalize_response))
    graph.add_node("persist", _stage_node("persist", _persist_response))
    graph.add_edge(START, "orchestrate")
    graph.add_conditional_edges("orchestrate", _generation_route)
    graph.add_edge("generate", "finalize")
    graph.add_edge("accept_precomputed", "finalize")
    graph.add_edge("finalize", "persist")
    graph.add_edge("persist", END)
    return graph.compile()


RAG_RESPONSE_GRAPH = build_rag_response_graph()


@router.get("/llm-models")
def llm_models() -> dict[str, Any]:
    provider = provider_for_model(DEFAULT_GENERATION_MODEL)
    provider_config = LLM_MODEL_CATALOG[provider]
    model_label = next(
        label
        for label, model_id in provider_config["models"]
        if model_id == DEFAULT_GENERATION_MODEL
    )
    models = [
        {
            "provider": provider,
            "provider_label": provider_config["label"],
            "label": model_label,
            "id": DEFAULT_GENERATION_MODEL,
        }
    ]
    return {
        "models": models,
        "defaults": {
            "reformulationModel": DEFAULT_REFORMULATION_MODEL,
            "plannerModel": DEFAULT_PLANNER_MODEL,
            "answerModel": DEFAULT_GENERATION_MODEL,
        },
    }


@router.get("/video-thumbnails", response_model=list[str])
def video_thumbnails() -> list[str]:
    with connect_database() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT thumbnail_medium_url
                FROM videos
                WHERE thumbnail_medium_url IS NOT NULL
                  AND thumbnail_medium_url <> ''
                ORDER BY published_at DESC NULLS LAST, id DESC
                LIMIT 32
                """
            )
            return [row[0] for row in cursor.fetchall()]


def execute_rag(
    payload: RagRequest,
    *,
    stream_callback: Callable[[str], None] | None = None,
    stage_callback: Callable[[str, str], None] | None = None,
    response_ready_callback: Callable[[RagResponse], None] | None = None,
) -> RagResponse:
    if not payload.useSql:
        raise HTTPException(status_code=400, detail="Le backend actuel attend useSql=true pour interroger la base.")

    try:
        if payload.conversationId is None:
            payload.conversationId = create_conversation()
        result = RAG_RESPONSE_GRAPH.invoke(
            {"payload": payload.model_dump()},
            context=RagResponseContext(
                client=get_llm_client(),
                stream_callback=stream_callback,
                stage_callback=stage_callback,
                response_ready_callback=response_ready_callback,
            ),
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return RagResponse(
        conversation_id=result["conversation_id"],
        message_id=result["message_id"],
        answer=result["answer"],
        action=result["answer_action"],
        sources=[ChunkSource(**source) for source in result["carousel_sources"]],
        retrieval=result["retrieval"],
    )


def cost_fields(costs: LLMCostTotals) -> dict[str, float | int]:
    """Estimated price of one question: every priced call it made (LLM, tools, embedding, rerank)."""
    return {
        "rag_cost_usd": round(costs.total_usd, 6),
        "rag_retrieval_cost_usd": round(costs.retrieval_usd, 6),
        "rag_priced_calls": costs.priced_calls,
        # Calls whose model has no tariff: rag_cost_usd leaves them out.
        "rag_unpriced_calls": costs.unpriced_calls,
    }


def run_rag(
    payload: RagRequest,
    *,
    stream_callback: Callable[[str], None] | None = None,
    stage_callback: Callable[[str, str], None] | None = None,
    response_ready_callback: Callable[[RagResponse], None] | None = None,
) -> RagResponse:
    with track_llm_costs() as costs:
        return _run_rag(
            payload,
            costs,
            stream_callback=stream_callback,
            stage_callback=stage_callback,
            response_ready_callback=response_ready_callback,
        )


def _run_rag(
    payload: RagRequest,
    costs: LLMCostTotals,
    *,
    stream_callback: Callable[[str], None] | None = None,
    stage_callback: Callable[[str, str], None] | None = None,
    response_ready_callback: Callable[[RagResponse], None] | None = None,
) -> RagResponse:
    request_started_at = time.perf_counter()
    first_fragment_recorded = False
    latency_metrics: dict[str, int] = {}
    request_trace_id: str | None = None
    with trace_operation(
        "request",
        kind="CHAIN",
        root=True,
        input_value={
            "question": payload.question,
            "conversation_id": payload.conversationId,
            "reformulation_model": payload.reformulationModel,
            "planner_model": payload.plannerModel,
            "answer_model": payload.answerModel,
            "embedding_model": payload.embeddingModel,
            "rerank_model": payload.rerankModel,
            "use_rerank": payload.useRerank,
            "request": payload.model_dump(),
        },
    ) as request_span:
        def instrumented_stream_callback(fragment: str) -> None:
            nonlocal first_fragment_recorded
            if fragment and not first_fragment_recorded:
                latency_metrics["rag_ttft_ms"] = round(
                    (time.perf_counter() - request_started_at) * 1_000
                )
                request_span.set_attribute("rag.ttft_ms", latency_metrics["rag_ttft_ms"])
                first_fragment_recorded = True
            if stream_callback is not None:
                stream_callback(fragment)

        def instrumented_response_ready_callback(response: RagResponse) -> None:
            latency_metrics["rag_answer_ready_ms"] = round(
                (time.perf_counter() - request_started_at) * 1_000
            )
            request_span.set_attribute(
                "rag.answer_ready_ms", latency_metrics["rag_answer_ready_ms"]
            )
            if response_ready_callback is not None:
                response_ready_callback(response)

        request_span.set_session_id(payload.conversationId)
        request_trace_id = current_trace_id()
        request_id = current_request_id.get()
        if request_id:
            # Searchable in Phoenix: from a trace back to its HTTP log line.
            request_span.set_attribute("http.request_id", request_id)
        try:
            response = execute_rag(
                payload,
                stream_callback=(
                    instrumented_stream_callback if stream_callback is not None else None
                ),
                stage_callback=stage_callback,
                response_ready_callback=instrumented_response_ready_callback,
            )
        except Exception as exc:
            request_span.set_attribute("rag.cost_usd", round(costs.total_usd, 6))
            record_request_details(
                "rag_failed",
                trace_id=request_trace_id,
                conversation_id=payload.conversationId,
                error=f"{type(exc).__name__}: {exc}"[:500],
                rag_failed_after_ms=round((time.perf_counter() - request_started_at) * 1_000),
                # A failed question is billed for the calls made before the failure.
                **cost_fields(costs),
            )
            raise
        latency_metrics["rag_completed_ms"] = round(
            (time.perf_counter() - request_started_at) * 1_000
        )
        request_span.set_attribute("rag.completed_ms", latency_metrics["rag_completed_ms"])
        # Preserve the span timings in the response used by offline
        # experiments. Trace annotations remain the source for live metrics.
        response.retrieval.update(latency_metrics)
        request_span.set_session_id(response.conversation_id)
        request_span.set_attribute("action", response.action)
        request_span.set_attribute("source_count", len(response.sources))
        request_span.set_attribute("rag.cost_usd", round(costs.total_usd, 6))
        request_span.set_output(response.model_dump())
    record_trace_score_annotations(request_trace_id, latency_metrics)
    # Ties the HTTP request_id to the Phoenix trace and the stored message.
    record_request_details(
        "rag_answered",
        trace_id=request_trace_id,
        conversation_id=response.conversation_id,
        message_id=response.message_id,
        action=response.action,
        **latency_metrics,
        **cost_fields(costs),
    )
    return response


def validate_step_models(payload: RagRequest) -> None:
    """Validate the single Mistral model used by every RAG inference stage."""
    defaults = {
        "reformulationModel": DEFAULT_REFORMULATION_MODEL,
        "plannerModel": DEFAULT_PLANNER_MODEL,
        "answerModel": DEFAULT_GENERATION_MODEL,
    }
    for field_name, default in defaults.items():
        model = normalize_model_name(getattr(payload, field_name), default)
        if model != default:
            raise HTTPException(
                status_code=400,
                detail=f"Le RAG utilise uniquement {default}.",
            )
        try:
            provider_for_model(model)
        except LLMProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        setattr(payload, field_name, model)


@router.post("/rag", response_model=RagResponse)
def rag(payload: RagRequest) -> RagResponse:
    validate_step_models(payload)
    return run_rag(payload)


@router.put("/rag/messages/{message_id}/feedback")
def save_message_feedback(
    message_id: int,
    payload: MessageFeedbackRequest,
) -> dict[str, int | bool]:
    if not store_message_feedback(message_id, payload.feedback):
        raise HTTPException(status_code=404, detail="Message assistant introuvable.")
    return {"message_id": message_id, "feedback": payload.feedback}


@router.post("/rag/messages/{message_id}/expand")
def expand_search_message(message_id: int) -> dict[str, Any]:
    """Run the research agent on an abstained answer; cached per message.

    The question is read from the stored message, never from the request, so
    this public endpoint cannot be used as a general-purpose agent or web proxy.
    """
    message = fetch_expanded_search_message(message_id)
    if message is None:
        raise HTTPException(status_code=404, detail="Message assistant introuvable.")
    if message["answer_action"] != "abstain":
        raise HTTPException(
            status_code=409,
            detail="La recherche élargie n'est proposée que lorsque la base ne répond pas.",
        )
    if message["expanded_answer"]:
        return {"message_id": message_id, **message["expanded_answer"]}
    question = message["contextual_question"] or message["user_message"]
    try:
        expanded_answer = run_research_agent(
            question,
            message["abstain_detail"],
            conversation_id=message["conversation_id"],
            message_id=message_id,
            route=message["route"],
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail="La recherche élargie a échoué.") from exc
    store_expanded_answer(message_id, expanded_answer)
    return {"message_id": message_id, **expanded_answer}


@router.post("/rag/stream")
def rag_stream(payload: RagRequest) -> StreamingResponse:
    """Stream answer fragments, then the ready response before memory compaction ends."""
    validate_step_models(payload)
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def on_fragment(fragment: str) -> None:
        events.put({"type": "chunk", "text": fragment})

    def on_stage(name: str, status: str) -> None:
        events.put({"type": "stage", "name": name, "status": status})

    response_sent = False

    def on_response_ready(response: RagResponse) -> None:
        nonlocal response_sent
        response_sent = True
        events.put({"type": "done", "response": response.model_dump()})

    def worker() -> None:
        try:
            response = run_rag(
                payload,
                stream_callback=on_fragment,
                stage_callback=on_stage,
                response_ready_callback=on_response_ready,
            )
            if not response_sent:
                events.put({"type": "done", "response": response.model_dump()})
            memory = response.retrieval.get("conversation_memory") or {}
            events.put(
                {
                    "type": "memory",
                    "status": "completed" if memory.get("available") else "failed",
                }
            )
        except Exception as exc:  # pragma: no cover - surfaced to the browser
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            events.put({"type": "error", "detail": detail})
        finally:
            events.put(None)

    # The worker inherits this request's context (its request_id) for the logs.
    threading.Thread(target=contextvars.copy_context().run, args=(worker,), daemon=True).start()

    def event_stream():
        while True:
            event = events.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
