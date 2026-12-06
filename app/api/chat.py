"""Shared inference path used by live chat and controlled research experiments."""

import time
from dataclasses import asdict

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.device_state import ThermalState, device_state_provider
from app.inference.context_compactor import CompactionResult, maybe_compact
from app.inference.llama_runtime import ModelNotLoadedError, PromptBudgetError, looks_like_leaked_reasoning, runtime
from app.inference.router import NO_REASONING_INSTRUCTION, STRICT_NO_REASONING_RETRY_INSTRUCTION, TIERS, live_router
from app.models.schemas import ChatRequest, ChatResponse, CompactionInfo, RoutingInfo, Source
from app.retrieval.bm25_index import bm25_index
from app.retrieval.context_builder import RAG_GROUNDING_INSTRUCTION, build_augmented_prompt, build_context_block
from app.retrieval.hybrid import hybrid_search
from app.retrieval.vector_index import vector_index
from app.sessions.store import session_store

router = APIRouter()


def _safe(state, fixed=False):
    if state.ram_available_mb < settings.RAM_REFUSAL_MB or state.thermal_state == ThermalState.CRITICAL:
        raise HTTPException(503, "Inference paused by real memory or thermal safety limits.")
    if fixed and (state.ram_available_mb < settings.RAM_LOW_THRESHOLD_MB or state.thermal_state == ThermalState.HOT):
        raise HTTPException(503, "Real device conditions are below the fixed Green safety floor.")


def run_inference(request, decision, state, *, session=None, store=None, experimental=False, seed=None):
    started = time.perf_counter()
    _safe(state)
    retrieved = []
    if request.use_retrieval:
        scope = {"doc_id": request.document_id} if request.document_id else {}
        if request.retrieval_mode == "hybrid":
            if store:
                scope["store"] = store
            retrieved = hybrid_search(request.prompt, top_k=decision.top_k, **scope)
        elif request.retrieval_mode == "dense":
            retrieved = vector_index.search(request.prompt, top_k=decision.top_k, **scope)
            retrieved = [{**hit, "retrievers": ["vector"]} for hit in retrieved]
        else:
            retrieved = bm25_index.search(request.prompt, top_k=decision.top_k, **scope)
    retrieval_ms = (time.perf_counter() - started) * 1000
    candidate_count = len(retrieved)
    compaction_result = CompactionResult(triggered=False)
    if session and decision.tier == "Green":
        compaction_result = maybe_compact(session, runtime)
    history = [{"role": t.role, "content": t.content} for t in session.turns] if session else []
    base_system = request.system_prompt or settings.DEFAULT_SYSTEM_PROMPT
    if session and session.rolling_summary:
        # Keep summary optional so an oversized summary cannot squeeze out the base prompt.
        history = [{"role": "system", "content": f"Summary of earlier conversation: {session.rolling_summary}"}] + history
    if decision.suppress_reasoning:
        base_system = f"{base_system}\n\n{NO_REASONING_INSTRUCTION}"
    effective_context = min(decision.context, runtime.physical_context) if runtime.is_loaded is True else decision.context

    def assemble():
        system_prompt = f"{base_system}\n\n{RAG_GROUNDING_INSTRUCTION}" if retrieved else base_system
        prompt = build_augmented_prompt(request.prompt, build_context_block(retrieved))
        return system_prompt, prompt

    system_prompt, prompt = assemble()
    if runtime.is_loaded is True:
        prompt_limit = effective_context - decision.max_tokens
        while runtime.prompt_size(prompt, system_prompt, history, decision.suppress_reasoning) > prompt_limit:
            if history:
                drop = 2 if history[0]["role"] == "user" and len(history) >= 2 else 1
                history = history[drop:]
            elif retrieved:
                retrieved.pop()
                system_prompt, prompt = assemble()
            else:
                raise PromptBudgetError(f"Shorten the question or system prompt to fit {effective_context} tokens.")

    generation_transitions = []
    initial_level = next(i for i, tier in enumerate(TIERS) if tier.name == decision.tier)

    def monitor():
        sample = device_state_provider.get_state()
        real = live_router.observe(sample)
        if real.transition:
            generation_transitions.append(real.transition)
        if sample.ram_available_mb < settings.RAM_REFUSAL_MB or sample.thermal_state == ThermalState.CRITICAL:
            return 0, "Stopped at a token boundary due to real memory or thermal pressure"
        level = next(i for i, tier in enumerate(TIERS) if tier.name == real.tier)
        if level > initial_level:
            return real.max_tokens, f"Live resources tightened the output cap to the {real.tier} tier"
        return decision.max_tokens, None

    args = dict(prompt=prompt, system_prompt=system_prompt, max_tokens=decision.max_tokens,
                temperature=request.temperature, top_p=request.top_p, history_messages=history,
                context_budget=effective_context, suppress_reasoning=decision.suppress_reasoning,
                monitor=monitor, seed=seed)
    result = runtime.generate(**args)
    attempts = 1
    first_attempt = None
    if (not experimental and decision.suppress_reasoning and not result.get("termination_reason")
            and looks_like_leaked_reasoning(result["response"])):
        try:
            first_attempt = dict(result)
            args["system_prompt"] += "\n\n" + STRICT_NO_REASONING_RETRY_INSTRUCTION
            result = runtime.generate(**args)
            attempts += 1
        except PromptBudgetError:
            first_attempt = None
    details = {
        "retrieval_ms": retrieval_ms, "end_to_end_ms": (time.perf_counter() - started) * 1000,
        "retrieved_chunks": candidate_count, "evidence_chunks": len(retrieved),
        "context_budget": effective_context, "requested_max_tokens": request.max_tokens,
        "requested_top_k": request.top_k, "telemetry": asdict(state),
        "generation_transitions": generation_transitions, "attempts": attempts,
        "first_attempt": first_attempt,
    }
    result.update(details)
    result["sources"] = [
        Source(filename=chunk["filename"], page=chunk["page"], score=chunk["score"],
               snippet=chunk["text"][:200], retrievers=chunk.get("retrievers", []))
        for chunk in retrieved
    ]
    result["routing"] = RoutingInfo(
        **{key: val for key, val in asdict(decision).items() if key != "suppress_reasoning"},
    )
    if attempts > 1:
        result["routing"].reasons.append("retried after model ignored reasoning suppression")
    if decision.suppress_reasoning:
        result["routing"].reasons.append("reasoning suppressed in the requested template")
    result["compaction"] = CompactionInfo(triggered=compaction_result.triggered,
                                          turns_summarized=compaction_result.turns_summarized)
    return result


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session = session_store.get_or_create(request.session_id)
    with session.lock:
        state = device_state_provider.get_state()
        decision = live_router.observe(state, request.top_k, request.max_tokens)
        try:
            result = run_inference(request, decision, state, session=session)
        except ModelNotLoadedError as exc:
            raise HTTPException(503, str(exc)) from exc
        except PromptBudgetError as exc:
            raise HTTPException(422, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(500, f"Generation failed: {exc}") from exc
        session_store.append_turn(session.session_id, "user", request.prompt)
        session_store.append_turn(session.session_id, "assistant", result["response"])
        return ChatResponse(**result, session_id=session.session_id)
