"""
Session inspection — mainly for debugging and demoing context compaction:
lets you see the turn count and rolling summary directly, rather than
inferring compaction happened from response timing.
"""

from fastapi import APIRouter, HTTPException

from app.models.schemas import SessionInfo, SessionTurn
from app.sessions.store import session_store

router = APIRouter()


@router.get("/sessions/{session_id}", response_model=SessionInfo)
def get_session(session_id: str) -> SessionInfo:
    session = session_store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"No session found with id '{session_id}'.")

    with session.lock:
        return SessionInfo(
            session_id=session.session_id,
            turns=[SessionTurn(role=t.role, content=t.content) for t in session.turns],
            rolling_summary=session.rolling_summary,
            turn_count=len(session.turns),
            created_at=session.created_at,
            updated_at=session.updated_at,
        )


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    deleted = session_store.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"No session found with id '{session_id}'.")
    return {"session_id": session_id, "deleted": True}
