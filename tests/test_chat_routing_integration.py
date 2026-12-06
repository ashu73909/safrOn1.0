"""
Confirms the router is actually wired into /chat — not just correct in
isolation. Mocks device_state_provider to force each path deterministically
(real hardware readings would make this test flaky), and mocks the LLM
runtime to inspect exactly what max_tokens/top_k the router produced.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.device_state import DeviceState, ThermalState
from app.main import app


def _mock_generate_result():
    return {
        "response": "mocked",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "generation_time_ms": 1.0,
    }


def test_chat_routes_to_standard_under_normal_conditions(isolated_storage):
    normal_state = DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = normal_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10  # well under any compaction threshold

            r = client.post(
                "/chat",
                json={"prompt": "hello", "use_retrieval": False, "top_k": 6, "max_tokens": 300},
            )

            assert r.status_code == 200
            body = r.json()
            assert body["routing"]["path"] == "standard"
            assert body["routing"]["max_tokens"] == 300
            assert mock_runtime.generate.call_args.kwargs["max_tokens"] == 300


def test_chat_routes_to_fast_under_low_ram(isolated_storage):
    constrained_state = DeviceState(
        ram_available_mb=350.0,  # below default 800MB threshold
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = constrained_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10  # well under any compaction threshold

            r = client.post(
                "/chat",
                json={"prompt": "hello", "use_retrieval": False, "top_k": 6, "max_tokens": 900},
            )

            assert r.status_code == 200
            body = r.json()
            assert body["routing"]["path"] == "fast"
            assert any("RAM" in reason for reason in body["routing"]["reasons"])
            # Generation was capped to the fast-path ceiling, not the requested 900.
            from app.core.config import settings

            assert body["routing"]["max_tokens"] <= settings.FAST_PATH_MAX_TOKENS
            assert mock_runtime.generate.call_args.kwargs["max_tokens"] <= settings.FAST_PATH_MAX_TOKENS


def test_chat_fast_path_reduces_retrieval_depth(tmp_path, isolated_storage):
    indexer = isolated_storage["indexer"]

    file_path = tmp_path / "doc.txt"
    file_path.write_text(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa", encoding="utf-8"
    )
    indexer.ingest_file(file_path, chunk_size_words=3, overlap_words=1)

    constrained_state = DeviceState(
        ram_available_mb=350.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime, patch("app.api.chat.hybrid_search") as mock_hybrid_search:
            mock_provider.get_state.return_value = constrained_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10  # well under any compaction threshold
            mock_hybrid_search.return_value = []

            client.post(
                "/chat",
                json={"prompt": "alpha beta", "retrieval_mode": "hybrid", "top_k": 8},
            )

            from app.core.config import settings

            called_top_k = mock_hybrid_search.call_args.kwargs.get(
                "top_k"
            ) or mock_hybrid_search.call_args.args[-1]
            assert called_top_k <= settings.FAST_PATH_TOP_K


def test_chat_fast_path_appends_no_reasoning_instruction_to_system_prompt(isolated_storage):
    from app.inference.router import NO_REASONING_INSTRUCTION

    constrained_state = DeviceState(
        ram_available_mb=350.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = constrained_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10

            r = client.post("/chat", json={"prompt": "hello", "use_retrieval": False})

            sent_system_prompt = mock_runtime.generate.call_args.kwargs["system_prompt"]
            assert NO_REASONING_INSTRUCTION in sent_system_prompt
            assert any(
                "reasoning suppressed" in reason for reason in r.json()["routing"]["reasons"]
            )


def test_chat_standard_path_does_not_suppress_reasoning(isolated_storage):
    from app.inference.router import NO_REASONING_INSTRUCTION

    normal_state = DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = normal_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10

            client.post("/chat", json={"prompt": "hello", "use_retrieval": False})

            sent_system_prompt = mock_runtime.generate.call_args.kwargs["system_prompt"]
            assert NO_REASONING_INSTRUCTION not in sent_system_prompt


def test_chat_appends_grounding_instruction_when_context_was_retrieved(tmp_path, isolated_storage):
    """
    Regression coverage for the model claiming 'no document access' even
    when a source WAS actually retrieved — the grounding instruction
    should be present whenever retrieval found something.
    """
    from app.retrieval.context_builder import RAG_GROUNDING_INSTRUCTION

    indexer = isolated_storage["indexer"]
    file_path = tmp_path / "notes.txt"
    file_path.write_text("The quarterly revenue grew significantly this year.", encoding="utf-8")
    indexer.ingest_file(file_path, chunk_size_words=20, overlap_words=5)

    normal_state = DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = normal_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10

            client.post(
                "/chat",
                json={"prompt": "quarterly revenue", "retrieval_mode": "bm25", "top_k": 3},
            )

            sent_system_prompt = mock_runtime.generate.call_args.kwargs["system_prompt"]
            assert RAG_GROUNDING_INSTRUCTION in sent_system_prompt


def test_chat_does_not_append_grounding_instruction_when_nothing_retrieved(isolated_storage):
    """
    No documents indexed -> retrieval finds nothing -> the grounding
    instruction must NOT be added, since telling the model to 'trust the
    context below' when there is no context would itself be misleading.
    """
    from app.retrieval.context_builder import RAG_GROUNDING_INSTRUCTION

    normal_state = DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = normal_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10

            client.post(
                "/chat",
                json={"prompt": "summarize the whole document", "retrieval_mode": "bm25"},
            )

            sent_system_prompt = mock_runtime.generate.call_args.kwargs["system_prompt"]
            assert RAG_GROUNDING_INSTRUCTION not in sent_system_prompt


def test_chat_use_retrieval_false_does_not_append_grounding_instruction(isolated_storage):
    from app.retrieval.context_builder import RAG_GROUNDING_INSTRUCTION

    normal_state = DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = normal_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10

            client.post("/chat", json={"prompt": "hello", "use_retrieval": False})

            sent_system_prompt = mock_runtime.generate.call_args.kwargs["system_prompt"]
            assert RAG_GROUNDING_INSTRUCTION not in sent_system_prompt


def test_chat_fast_path_retries_once_when_reasoning_leaks_through(isolated_storage):
    """
    Regression coverage: the suppression instruction isn't a hard
    guarantee — some models still emit an unclosed <think> pass and burn
    their whole budget on it. When that happens on fast path, /chat
    should retry once with a stronger instruction rather than returning
    unusable leaked reasoning as if it were the answer.
    """
    constrained_state = DeviceState(
        ram_available_mb=350.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    leaked_response = _mock_generate_result()
    leaked_response["response"] = "<think>still reasoning and ran out of tokens before finishing"
    clean_response = _mock_generate_result()
    clean_response["response"] = "Here is the direct answer."

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = constrained_state
            mock_runtime.count_tokens.return_value = 10
            mock_runtime.generate.side_effect = [leaked_response, clean_response]

            r = client.post("/chat", json={"prompt": "explain the four stages", "use_retrieval": False})

            assert r.status_code == 200
            body = r.json()
            assert mock_runtime.generate.call_count == 2
            assert "<think" not in body["response"].lower()
            assert body["response"] == "Here is the direct answer."
            assert any("retried" in reason for reason in body["routing"]["reasons"])

            second_call_system_prompt = mock_runtime.generate.call_args_list[1].kwargs["system_prompt"]
            from app.inference.router import STRICT_NO_REASONING_RETRY_INSTRUCTION

            assert STRICT_NO_REASONING_RETRY_INSTRUCTION in second_call_system_prompt


def test_chat_fast_path_does_not_retry_when_response_is_already_clean(isolated_storage):
    constrained_state = DeviceState(
        ram_available_mb=350.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = constrained_state
            mock_runtime.generate.return_value = _mock_generate_result()
            mock_runtime.count_tokens.return_value = 10

            r = client.post("/chat", json={"prompt": "hello", "use_retrieval": False})

            assert mock_runtime.generate.call_count == 1
            assert not any("retried" in reason for reason in r.json()["routing"]["reasons"])


def test_chat_standard_path_does_not_retry_on_leaked_reasoning(isolated_storage):
    """
    Standard path deliberately allows reasoning (only fast path suppresses
    it) — an unclosed <think> block there isn't a violated expectation,
    so it should NOT trigger a retry, unlike the fast-path case above.
    """
    normal_state = DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )

    leaked_response = _mock_generate_result()
    leaked_response["response"] = "<think>still reasoning, ran out of tokens"

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = normal_state
            mock_runtime.generate.return_value = leaked_response
            mock_runtime.count_tokens.return_value = 10

            r = client.post("/chat", json={"prompt": "hello", "use_retrieval": False})

            assert mock_runtime.generate.call_count == 1
            assert "<think" in r.json()["response"].lower()  # left as-is, not silently hidden
