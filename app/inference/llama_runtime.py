"""
Thin wrapper around llama-cpp-python.

Design intent:
- Load the GGUF model exactly once (it's expensive) and reuse across requests.
- Keep this module dumb: no retrieval, no routing logic here. Those get
  layered in during later MVP steps (hybrid retrieval, adaptive router).
- Fail loudly and clearly if the model file is missing, since that's the
  single most common setup mistake.
"""

import re
import time
from threading import RLock
from typing import List, Optional, Tuple

from app.core.config import settings

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def split_reasoning(text: str) -> Tuple[Optional[str], str]:
    """
    Separates a reasoning-model's <think>...</think> trace from its actual
    answer. Some models (Qwen3-style, DeepSeek-R1 distills, etc.) emit
    their chain-of-thought inline in the completion text — left unhandled,
    that reasoning leaks straight into the chat UI as if it were the answer.

    Returns (reasoning_or_None, cleaned_response). Multiple <think> blocks
    are all extracted and joined. If generation got cut off mid-reasoning
    (an unclosed <think> tag — common when max_tokens is too low for a
    reasoning model) the block is left alone rather than silently eaten,
    since guessing at unterminated content risks losing real content.
    """
    matches = _THINK_TAG_RE.findall(text)
    if not matches:
        return None, text.strip()

    reasoning = "\n\n".join(part.strip() for part in matches if part.strip())
    response = _THINK_TAG_RE.sub("", text).strip()

    if not response:
        # The model spent its whole token budget on reasoning and never
        # got to an answer. Say so plainly rather than returning nothing.
        response = (
            "I ran out of tokens while reasoning about this — try again "
            "with a higher max_tokens, or ask a more specific question."
        )

    return (reasoning or None), response


def looks_like_leaked_reasoning(response: str) -> bool:
    """
    True only when split_reasoning() left an *unclosed* <think> tag
    untouched (see split_reasoning's docstring for why that case is left
    alone rather than guessed at) — i.e. the model spent its whole budget
    on an unfinished reasoning pass and the "response" is really just raw
    leftover reasoning, not an answer. A closed <think>...</think> block
    is always fully stripped by split_reasoning, so this substring can
    only survive in `response` in the unclosed case — a clean, reliable
    signal for callers deciding whether to retry.
    """
    return "<think" in response.lower()


class ModelNotLoadedError(RuntimeError):
    pass


class PromptBudgetError(ValueError):
    pass


class LlamaRuntime:
    def __init__(self) -> None:
        self._llm = None  # lazily initialized llama_cpp.Llama instance
        self._lock = RLock()
        self._formatter = None

    def load(self) -> None:
        """Load the GGUF model into memory. Safe to call multiple times."""
        if self._llm is not None:
            return

        if not settings.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No GGUF model found at '{settings.MODEL_PATH}'. "
                f"Place a quantized model (e.g. Q4_K_M) in "
                f"'{settings.MODELS_DIR}' and set SAFRON_MODEL_FILENAME "
                f"if it isn't named '{settings.MODEL_FILENAME}'."
            )

        # Imported lazily so `import app.main` doesn't hard-fail in
        # environments where llama-cpp-python isn't installed yet
        # (e.g. running only the retrieval unit tests).
        from llama_cpp import Llama

        self._llm = Llama(
            model_path=str(settings.MODEL_PATH),
            n_ctx=settings.N_CTX,
            n_threads=settings.N_THREADS,
            n_gpu_layers=settings.N_GPU_LAYERS,
            use_mmap=settings.USE_MMAP,
            use_mlock=settings.USE_MLOCK,
            verbose=False,
        )
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        self._formatter = Jinja2ChatFormatter(
            template=self._llm.metadata.get("tokenizer.chat_template") or
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:",
            eos_token=self._llm.detokenize([self._llm.token_eos()], special=True).decode(),
            bos_token=self._llm.detokenize([self._llm.token_bos()], special=True).decode()
            if self._llm.token_bos() >= 0 else "",
        )

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    def count_tokens(self, text: str) -> int:
        """
        Token count for context-budget checks. Uses the model's real
        tokenizer when loaded (accurate); falls back to a rough ~4-chars-
        per-token heuristic otherwise, so context-compaction logic stays
        testable without requiring a loaded GGUF model.
        """
        if self._llm is not None:
            try:
                tokens = self._llm.tokenize(text.encode("utf-8"), add_bos=False)
                return len(tokens)
            except Exception:
                pass
        return max(1, len(text) // 4)

    @property
    def physical_context(self):
        return self._llm.n_ctx() if self._llm else settings.N_CTX

    @property
    def metadata(self):
        from app.inference.embedding_runtime import model_metadata

        return model_metadata(self._llm)

    def _prompt_ids(self, prompt, system_prompt, history, suppress_reasoning):
        messages = [{"role": "system", "content": system_prompt or settings.DEFAULT_SYSTEM_PROMPT}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})
        rendered = self._formatter(messages=messages, enable_thinking=not suppress_reasoning).prompt
        return self._llm.tokenize(rendered.encode("utf-8"), add_bos=False, special=True)

    def prompt_size(self, prompt, system_prompt, history, suppress_reasoning=False):
        with self._lock:
            return len(self._prompt_ids(prompt, system_prompt, history, suppress_reasoning))

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        history_messages: Optional[List[dict]] = None,
        *,
        context_budget=None,
        suppress_reasoning=False,
        monitor=None,
        seed=None,
    ) -> dict:
        """
        Run one chat completion and return text + token/timing stats.

        `history_messages` (list of {"role", "content"} dicts) lets callers
        thread prior conversation turns through — e.g. from a session's
        rolling history plus any compacted summary — without this module
        needing to know anything about sessions or compaction itself.
        """
        if self._llm is None:
            raise ModelNotLoadedError(
                "Model is not loaded. Call LlamaRuntime.load() first "
                "(this happens automatically at app startup)."
            )

        import psutil
        from llama_cpp import llama_vocab_is_eog

        process = psutil.Process()
        requested = max_tokens or settings.DEFAULT_MAX_TOKENS
        with self._lock:
            ids = self._prompt_ids(prompt, system_prompt, history_messages, suppress_reasoning)
            budget = min(context_budget or self.physical_context, self.physical_context)
            available = min(requested, budget - len(ids))
            if available < requested:
                raise PromptBudgetError(f"The prompt and reserved output exceed the {budget}-token budget.")
            self._llm.reset()
            if seed is not None:
                self._llm.set_seed(seed)
            generated, first, reason = [], None, None
            start = time.perf_counter()
            rss = process.memory_info().rss
            peak = rss
            next_sample = start
            tokens = self._llm.generate(
                ids, temp=temperature if temperature is not None else settings.DEFAULT_TEMPERATURE,
                top_p=top_p if top_p is not None else settings.DEFAULT_TOP_P,
                top_k=settings.DEFAULT_TOP_K, repeat_penalty=settings.DEFAULT_REPEAT_PENALTY,
            )
            try:
                while len(generated) < available:
                    now = time.perf_counter()
                    if now >= next_sample:
                        peak = max(peak, process.memory_info().rss)
                        next_sample = now + 0.5
                        if monitor:
                            stop_at, change = monitor()
                            if stop_at < available:
                                available, reason = stop_at, change
                            if len(generated) >= available:
                                break
                    token = next(tokens, None)
                    if token is None or llama_vocab_is_eog(self._llm._model.vocab, token):
                        break
                    generated.append(token)
                    if first is None:
                        first = time.perf_counter()
            finally:
                tokens.close()
            finish = time.perf_counter()
            peak = max(peak, process.memory_info().rss)
            text = self._llm.detokenize(generated, prev_tokens=ids).decode("utf-8", errors="replace")
        reasoning, response_text = split_reasoning(text)
        return {
            "response": response_text,
            "reasoning": reasoning,
            "prompt_tokens": len(ids),
            "completion_tokens": len(generated),
            "total_tokens": len(ids) + len(generated),
            "generation_time_ms": round((finish - start) * 1000, 3),
            "ttft_ms": round((first - start) * 1000, 3) if first is not None else None,
            "decode_tokens_per_second": (len(generated) - 1) / (finish - first)
            if first is not None and len(generated) > 1 and finish > first else None,
            "peak_rss_mib": peak / 1024**2,
            "initial_rss_mib": rss / 1024**2,
            "effective_output_limit": available,
            "termination_reason": reason if len(generated) >= available else None,
        }


# Single shared instance used across the app (loaded at startup, see main.py)
runtime = LlamaRuntime()
