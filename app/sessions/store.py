"""
Session store — holds per-conversation turn history and rolling summary.

In-memory, not persisted to disk: practical for a single-user, single-
process on-device assistant prototype (sessions are conversation-scoped,
not meant to survive an app restart). If persistence across restarts is
needed later, this is the one place to swap in a SQLite-backed store —
the interface (get_or_create/append_turn/delete) wouldn't need to change.

A simple lock keeps concurrent requests to the same session safe; FastAPI
runs sync endpoints in a threadpool, so this isn't just theoretical.
"""

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class Session:
    session_id: str
    turns: List[Turn] = field(default_factory=list)
    rolling_summary: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: Optional[str]) -> Session:
        with self._lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]

            new_id = session_id or str(uuid.uuid4())
            session = Session(session_id=new_id)
            self._sessions[new_id] = session
            return session

    def get(self, session_id: str) -> Optional[Session]:
        with self._lock:
            return self._sessions.get(session_id)

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return
            session.turns.append(Turn(role=role, content=content))
            session.updated_at = time.time()

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


# Single shared instance, mirroring the runtime/index singletons elsewhere.
session_store = SessionStore()
