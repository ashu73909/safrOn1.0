from app.sessions.store import SessionStore


def test_get_or_create_with_none_creates_new_session():
    store = SessionStore()
    session = store.get_or_create(None)
    assert session.session_id
    assert session.turns == []
    assert session.rolling_summary == ""


def test_get_or_create_with_existing_id_returns_same_session():
    store = SessionStore()
    first = store.get_or_create(None)
    store.append_turn(first.session_id, "user", "hello")

    second = store.get_or_create(first.session_id)

    assert second is first
    assert len(second.turns) == 1


def test_get_or_create_with_unknown_id_creates_new_session_with_that_id():
    store = SessionStore()
    session = store.get_or_create("custom-id-123")
    assert session.session_id == "custom-id-123"


def test_append_turn_adds_role_and_content():
    store = SessionStore()
    session = store.get_or_create(None)
    store.append_turn(session.session_id, "user", "what is RAG?")
    store.append_turn(session.session_id, "assistant", "retrieval-augmented generation")

    assert [(t.role, t.content) for t in session.turns] == [
        ("user", "what is RAG?"),
        ("assistant", "retrieval-augmented generation"),
    ]


def test_append_turn_on_unknown_session_is_a_no_op():
    store = SessionStore()
    store.append_turn("does-not-exist", "user", "hello")  # should not raise
    assert store.get("does-not-exist") is None


def test_get_returns_none_for_unknown_session():
    store = SessionStore()
    assert store.get("nope") is None


def test_delete_removes_session_and_reports_success():
    store = SessionStore()
    session = store.get_or_create(None)

    deleted = store.delete(session.session_id)

    assert deleted is True
    assert store.get(session.session_id) is None


def test_delete_unknown_session_reports_false():
    store = SessionStore()
    assert store.delete("nope") is False
