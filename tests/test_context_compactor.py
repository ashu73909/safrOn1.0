from app.core.config import settings
from app.inference.context_compactor import maybe_compact
from app.sessions.store import Session, Turn


class FakeRuntime:
    """Mimics LlamaRuntime's count_tokens/generate surface without a real model."""

    def __init__(self, token_count: int, summary_response: str = "a concise summary"):
        self._token_count = token_count
        self.summary_response = summary_response
        self.generate_calls = []

    def count_tokens(self, text: str) -> int:
        return self._token_count

    def generate(self, prompt, system_prompt=None, max_tokens=None, temperature=None, top_p=None, history_messages=None):
        self.generate_calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return {
            "response": self.summary_response,
            "prompt_tokens": 5,
            "completion_tokens": 10,
            "total_tokens": 15,
            "generation_time_ms": 1.0,
        }


def _session_with_turns(n: int) -> Session:
    session = Session(session_id="s1")
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        session.turns.append(Turn(role=role, content=f"turn {i}"))
    return session


def test_under_threshold_does_not_compact():
    session = _session_with_turns(8)
    runtime = FakeRuntime(token_count=10)  # far under threshold

    result = maybe_compact(session, runtime)

    assert result.triggered is False
    assert len(session.turns) == 8
    assert runtime.generate_calls == []


def test_over_threshold_but_not_enough_turns_does_not_compact():
    session = _session_with_turns(2)  # <= CONTEXT_RECENT_TURNS_KEEP (default 4)
    huge_token_count = int(settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX) + 1000
    runtime = FakeRuntime(token_count=huge_token_count)

    result = maybe_compact(session, runtime)

    assert result.triggered is False
    assert len(session.turns) == 2
    assert runtime.generate_calls == []


def test_over_threshold_with_enough_turns_compacts():
    keep = settings.CONTEXT_RECENT_TURNS_KEEP
    total_turns = keep + 6
    session = _session_with_turns(total_turns)
    huge_token_count = int(settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX) + 1000
    runtime = FakeRuntime(token_count=huge_token_count, summary_response="folded summary")

    result = maybe_compact(session, runtime)

    assert result.triggered is True
    assert result.turns_summarized == total_turns - keep
    assert len(session.turns) == keep
    assert session.rolling_summary == "folded summary"
    assert len(runtime.generate_calls) == 1
    assert runtime.generate_calls[0]["max_tokens"] == settings.CONTEXT_SUMMARY_MAX_TOKENS


def test_recent_turns_are_preserved_verbatim_after_compaction():
    keep = settings.CONTEXT_RECENT_TURNS_KEEP
    session = _session_with_turns(keep + 6)
    expected_recent = [t.content for t in session.turns[-keep:]]
    runtime = FakeRuntime(
        token_count=int(settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX) + 1000
    )

    maybe_compact(session, runtime)

    assert [t.content for t in session.turns] == expected_recent


def test_existing_rolling_summary_is_folded_into_next_pass():
    keep = settings.CONTEXT_RECENT_TURNS_KEEP
    session = _session_with_turns(keep + 6)
    session.rolling_summary = "earlier summary text"
    runtime = FakeRuntime(
        token_count=int(settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX) + 1000
    )

    maybe_compact(session, runtime)

    assert "Previous summary: earlier summary text" in runtime.generate_calls[0]["prompt"]


def test_summarizer_system_prompt_suppresses_reasoning():
    """
    The summarizer's token budget (CONTEXT_SUMMARY_MAX_TOKENS) is small —
    a reasoning model burning tokens on <think> here could eat the whole
    budget and produce an empty or broken summary. Reasoning suppression
    should always be on for the summarizer, regardless of routing path.
    """
    from app.inference.router import NO_REASONING_INSTRUCTION

    keep = settings.CONTEXT_RECENT_TURNS_KEEP
    session = _session_with_turns(keep + 6)
    runtime = FakeRuntime(
        token_count=int(settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX) + 1000
    )

    maybe_compact(session, runtime)

    assert NO_REASONING_INSTRUCTION in runtime.generate_calls[0]["system_prompt"]


def test_compaction_failure_does_not_raise_or_mutate_session():
    class FailingRuntime(FakeRuntime):
        def generate(self, *args, **kwargs):
            raise RuntimeError("simulated backend failure")

    keep = settings.CONTEXT_RECENT_TURNS_KEEP
    session = _session_with_turns(keep + 6)
    original_turns = list(session.turns)
    runtime = FailingRuntime(
        token_count=int(settings.CONTEXT_COMPACTION_TRIGGER_RATIO * settings.N_CTX) + 1000
    )

    result = maybe_compact(session, runtime)

    assert result.triggered is False
    assert session.turns == original_turns
    assert session.rolling_summary == ""
