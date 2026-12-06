"""
Context compaction for long sessions.

Per the architecture doc: trigger at a fixed threshold (a fraction of the
context window) rather than every turn, since summarizing on every message
would waste battery for little benefit. When triggered, everything except
the most recent N turns is folded into a rolling summary using the SAME
on-device SLM — no separate summarization model needed. The rolling
summary is *updated*, not regenerated from scratch each time: each
compaction pass summarizes (previous summary + newly-stale turns) together,
so old context doesn't need to be re-read repeatedly.
"""

import logging
from dataclasses import dataclass
from typing import List

from app.core.config import settings
from app.inference.router import NO_REASONING_INSTRUCTION
from app.sessions.store import Session, Turn

logger = logging.getLogger("safron.context_compactor")

_SUMMARIZER_SYSTEM_PROMPT = (
    "You summarize conversation history concisely and factually. "
    "Preserve concrete facts, decisions, and unresolved questions. "
    "Do not add commentary or opinions. Keep it to 2-4 sentences.\n\n"
    f"{NO_REASONING_INSTRUCTION}"
)


@dataclass
class CompactionResult:
    triggered: bool
    turns_summarized: int = 0
    summary_tokens: int = 0


def _estimate_session_tokens(session: Session, runtime) -> int:
    text = session.rolling_summary + "".join(t.content for t in session.turns)
    return runtime.count_tokens(text)


def _format_turns_for_summary(turns: List[Turn]) -> str:
    return "\n".join(f"{t.role}: {t.content}" for t in turns)


def maybe_compact(session: Session, runtime) -> CompactionResult:
    """
    Checks the session's current token footprint against the compaction
    threshold and, if exceeded, summarizes older turns in place. Mutates
    `session` directly (rolling_summary updated, turns trimmed).
    """
    threshold = settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX
    current_tokens = _estimate_session_tokens(session, runtime)

    if current_tokens < threshold:
        return CompactionResult(triggered=False)

    keep = settings.CONTEXT_RECENT_TURNS_KEEP
    if len(session.turns) <= keep:
        # Nothing stale enough to summarize yet — the recent-turns window
        # itself is already at or under budget; let it grow a bit more
        # before there's anything meaningful to compact.
        return CompactionResult(triggered=False)

    older_turns = session.turns[:-keep]
    recent_turns = session.turns[-keep:]

    summary_input = _format_turns_for_summary(older_turns)
    if session.rolling_summary:
        summary_input = f"Previous summary: {session.rolling_summary}\n\n{summary_input}"

    try:
        result = runtime.generate(
            prompt=f"Summarize this conversation excerpt:\n\n{summary_input}",
            system_prompt=_SUMMARIZER_SYSTEM_PROMPT,
            max_tokens=settings.CONTEXT_SUMMARY_MAX_TOKENS,
            temperature=settings.CONTEXT_SUMMARY_TEMPERATURE,
        )
    except Exception as exc:
        # Don't let a summarization failure break the actual chat turn —
        # worst case, the session just stays uncompacted a bit longer and
        # we try again next request.
        logger.warning("Context compaction failed, leaving session uncompacted: %s", exc)
        return CompactionResult(triggered=False)

    session.rolling_summary = result["response"]
    session.turns = recent_turns

    return CompactionResult(
        triggered=True,
        turns_summarized=len(older_turns),
        summary_tokens=result.get("completion_tokens", 0),
    )
