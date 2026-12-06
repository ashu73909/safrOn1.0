"""Health check endpoint — reports whether the model is actually loaded."""

from fastapi import APIRouter

from app.core.config import settings
from app.inference.llama_runtime import runtime
from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if runtime.is_loaded else "model_not_loaded",
        model_loaded=runtime.is_loaded,
        model_path=str(settings.MODEL_PATH),
        n_ctx=settings.N_CTX,
        n_threads=settings.N_THREADS,
    )
