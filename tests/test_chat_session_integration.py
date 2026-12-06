"""
Confirms sessions and context compaction are actually wired into /chat —
not just correct in isolation. Mocks the LLM runtime and device state for
determinism; drives real HTTP calls through TestClient.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.device_state import DeviceState, ThermalState
from app.main import app


def _normal_state():
    return DeviceState(
        ram_available_mb=4000.0,
        ram_total_mb=8000.0,
        cpu_percent=10.0,
        battery_percent=90.0,
        battery_charging=True,
        thermal_state=ThermalState.NORMAL,
    )


def _generate_result(text="ok"):
    return {
        "response": text,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "generation_time_ms": 1.0,
    }


def test_chat_without_session_id_creates_a_new_session(isolated_storage):
    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = _normal_state()
            mock_runtime.generate.return_value = _generate_result()
            mock_runtime.count_tokens.return_value = 10

            r = client.post("/chat", json={"prompt": "hello", "use_retrieval": False})

            assert r.status_code == 200
            body = r.json()
            assert body["session_id"]
            assert body["compaction"]["triggered"] is False


def test_chat_with_session_id_threads_history_to_the_model(isolated_storage):
    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = _normal_state()
            mock_runtime.generate.return_value = _generate_result("first answer")
            mock_runtime.count_tokens.return_value = 10

            r1 = client.post("/chat", json={"prompt": "what is RAG?", "use_retrieval": False})
            session_id = r1.json()["session_id"]

            mock_runtime.generate.return_value = _generate_result("second answer")
            r2 = client.post(
                "/chat",
                json={
                    "prompt": "and what about hybrid search?",
                    "use_retrieval": False,
                    "session_id": session_id,
                },
            )

            assert r2.status_code == 200
            assert r2.json()["session_id"] == session_id

            history_sent = mock_runtime.generate.call_args.kwargs["history_messages"]
            assert history_sent == [
                {"role": "user", "content": "what is RAG?"},
                {"role": "assistant", "content": "first answer"},
            ]


def test_session_endpoints_reflect_conversation_state(isolated_storage):
    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = _normal_state()
            mock_runtime.generate.return_value = _generate_result()
            mock_runtime.count_tokens.return_value = 10

            r = client.post("/chat", json={"prompt": "hi", "use_retrieval": False})
            session_id = r.json()["session_id"]

        info = client.get(f"/sessions/{session_id}").json()
        assert info["turn_count"] == 2  # user + assistant
        assert info["rolling_summary"] == ""

        deleted = client.delete(f"/sessions/{session_id}")
        assert deleted.status_code == 200

        gone = client.get(f"/sessions/{session_id}")
        assert gone.status_code == 404


def test_get_unknown_session_returns_404(isolated_storage):
    with TestClient(app) as client:
        r = client.get("/sessions/does-not-exist")
        assert r.status_code == 404


def test_long_session_triggers_compaction_and_trims_history(isolated_storage, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "CONTEXT_RECENT_TURNS_KEEP", 2)

    with TestClient(app) as client:
        with patch("app.api.chat.device_state_provider") as mock_provider, patch(
            "app.api.chat.runtime"
        ) as mock_runtime:
            mock_provider.get_state.return_value = _normal_state()
            mock_runtime.generate.return_value = _generate_result()
            mock_runtime.count_tokens.return_value = 10  # under threshold while building history

            session_id = None
            for i in range(3):
                r = client.post(
                    "/chat",
                    json={
                        "prompt": f"message {i}",
                        "use_retrieval": False,
                        "session_id": session_id,
                    },
                )
                session_id = r.json()["session_id"]

            info = client.get(f"/sessions/{session_id}").json()
            assert info["turn_count"] == 6  # 3 exchanges x 2 turns each
            assert info["rolling_summary"] == ""

            # Now force the next request over the compaction threshold.
            mock_runtime.count_tokens.return_value = 1_000_000
            mock_runtime.generate.return_value = _generate_result("summary-or-answer")
            calls_before = mock_runtime.generate.call_count

            r = client.post(
                "/chat",
                json={
                    "prompt": "trigger compaction",
                    "use_retrieval": False,
                    "session_id": session_id,
                },
            )
            body = r.json()

            assert body["compaction"]["triggered"] is True
            assert body["compaction"]["turns_summarized"] == 6 - 2  # 6 prior turns - keep(2)
            # One extra generate() call for the summarization pass, plus the normal chat call.
            assert mock_runtime.generate.call_count == calls_before + 2

            info_after = client.get(f"/sessions/{session_id}").json()
            # kept turns (2) + this turn's new user/assistant pair (2)
            assert info_after["turn_count"] == 4
            assert info_after["rolling_summary"] != ""
