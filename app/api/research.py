"""Research labs, reproducible experiments, and recorded evidence."""

import json
import platform
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.device_state import DeviceState, ThermalState
from app.inference.embedding_runtime import embedding_runtime
from app.inference.llama_runtime import runtime
from app.inference.router import ResourceRouter
from app.research import index_experiment, inference_experiment, trace
from app.storage.manifest import default_store

router = APIRouter()
experiment_lock = Lock()


class IndexExperiment(BaseModel):
    size: int = Field(20, ge=10, le=500)
    fraction: float = Field(0.1, gt=0, le=1)
    seed: int = Field(42, ge=0, le=2**31 - 100)
    repetitions: int = Field(1, ge=1, le=30)
    mutation: Literal["modify", "mixed"] = "modify"


class ResourceInput(BaseModel):
    ram: float = Field(3800, ge=0, le=262144)
    battery: float | None = Field(12, ge=0, le=100)
    thermal: ThermalState = ThermalState.NORMAL
    charging: bool | None = False

    def state(self):
        return DeviceState(self.ram, max(8192, self.ram), 0, self.battery, self.charging,
                           self.thermal, origin="Simulated resource input")


class InferenceExperiment(BaseModel):
    profile: Literal["healthy", "battery", "thermal", "memory", "critical"] = "battery"
    prompt: str | None = Field(None, min_length=1, max_length=4000)
    state: ResourceInput | None = None
    repetitions: int = Field(1, ge=1, le=50)
    warmup: int = Field(0, ge=0, le=5)
    seed: int = Field(42, ge=0, le=2**31 - 100)
    ablation: Literal["all", "memory", "battery", "thermal", "no_hysteresis",
                      "context", "retrieval", "output"] = "all"


def measured(operation, params):
    if not experiment_lock.acquire(blocking=False):
        raise HTTPException(409, "An experiment is already running.")
    try:
        return operation(**params)
    except HTTPException as exc:
        default_store().record("experiment_failure", {"operation": operation.__name__, "error": exc.detail})
        raise
    except (FileNotFoundError, ValueError) as exc:
        default_store().record("experiment_failure", {"operation": operation.__name__, "error": str(exc)})
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        default_store().record("experiment_failure", {"operation": operation.__name__, "error": str(exc)})
        raise HTTPException(500, f"Experiment failed: {exc}") from exc
    finally:
        experiment_lock.release()


@router.post("/index")
def index(request: IndexExperiment):
    return measured(index_experiment, request.model_dump())


@router.post("/inference")
def inference(request: InferenceExperiment):
    return measured(inference_experiment, {
        **request.model_dump(exclude={"state"}), "simulated": request.state.state() if request.state else None,
    })


@router.post("/route")
def route(state: ResourceInput):
    sample = state.state()
    return {"decision": asdict(ResourceRouter().observe(sample)), **trace(sample)}


@router.get("/operations")
def operations():
    return default_store().history("index")


@router.get("/experiments")
def experiments():
    return {"runs": default_store().history("experiment"), "failures": default_store().history("experiment_failure")}


@router.get("/diagnostics")
def diagnostics():
    store = default_store()
    with store.connect() as conn:
        counts = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("documents", "chunks", "content", "postings", "vectors")}
    evidence = Path(__file__).resolve().parents[1] / "static" / "test-results.json"
    return {
        "chat": {"loaded": runtime.is_loaded, "file": settings.MODEL_FILENAME, "identity": runtime.metadata},
        "embedding": {"loaded": embedding_runtime.is_loaded, "file": settings.EMBEDDING_MODEL_FILENAME,
                      "identity": embedding_runtime.metadata, "fingerprint": embedding_runtime.fingerprint()},
        "storage": {"path": str(store.path), "corpus_version": store.version(), **counts},
        "runtime": {"platform": platform.platform(), "physical_context": runtime.physical_context,
                    "threads": settings.N_THREADS},
        "tests": json.loads(evidence.read_text(encoding="utf-8")) if evidence.is_file() else None,
    }
