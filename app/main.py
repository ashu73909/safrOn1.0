"""
safrOn1.0 — On-Device SLM Assistant

Run with:
    uvicorn app.main:app --reload --port 8000

Then open http://localhost:8000 for the chat UI, or http://localhost:8000/docs
for the API reference.

The model is loaded once at startup (not per-request) so that /chat calls
are as fast as the hardware allows. If the model file is missing, the app
still starts (so the UI can show a clear "no model loaded" status) but
/chat will return a 503 until a valid GGUF file is in place.
"""

import logging
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import chat, device, documents, health, ingest, research, sessions
from app.core.config import PROJECT_NAME, settings
from app.core.device_state import device_state_provider
from app.inference.embedding_runtime import embedding_runtime
from app.inference.llama_runtime import runtime
from app.inference.router import live_router
from app.storage import manifest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("safron")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Starting %s", PROJECT_NAME)
    manifest.init_db()
    live_router.reset()
    try:
        runtime.load()
        logger.info("Model loaded from %s", settings.MODEL_PATH)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Model not loaded at startup: %s", exc)
    try:
        if embedding_runtime.path.is_file():
            result = await asyncio.to_thread(manifest.default_store().backfill, embedding_runtime)
            logger.info("Embedding model ready. Backfilled %d vectors", result["embedded_chunks"])
    except Exception:
        logger.exception("Embedding startup or backfill failed")

    async def sample_resources():
        while True:
            live_router.observe(await asyncio.to_thread(device_state_provider.get_state))
            await asyncio.sleep(settings.ROUTER_SAMPLE_SECONDS)

    sampler = asyncio.create_task(sample_resources())
    try:
        yield
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)


app = FastAPI(
    title=f"{PROJECT_NAME} — On-Device SLM Assistant",
    description="Fully offline, resource-aware small-language-model assistant.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router, tags=["system"])
app.include_router(device.router, tags=["system"])
app.include_router(chat.router, tags=["chat"])
app.include_router(sessions.router, tags=["chat"])
app.include_router(ingest.router, tags=["ingestion"])
app.include_router(documents.router, tags=["ingestion"])
app.include_router(research.router, prefix="/research", tags=["research"])

# Static assets (CSS/JS) for the chat UI. Mounted under /static so it never
# collides with the API routes above, which all live at the root path.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serves the chat UI itself. API docs remain available at /docs."""
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
