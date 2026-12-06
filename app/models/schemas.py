"""Pydantic schemas shared across API endpoints."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=24000, description="User's message / question.")
    system_prompt: Optional[str] = Field(
        default=None, max_length=12000, description="Override the default system prompt."
    )
    max_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    use_retrieval: bool = Field(
        default=True, description="Retrieve relevant document chunks as context."
    )
    retrieval_mode: Literal["hybrid", "bm25", "dense"] = Field(
        default="hybrid",
        description="'hybrid' uses BM25 + vector search merged via RRF. "
        "'bm25' skips vector search entirely (useful if no embedding model is loaded).",
    )
    top_k: int = Field(
        default=8, ge=1, le=10, description="Maximum number of chunks to retrieve."
    )
    document_id: Optional[str] = None
    session_id: Optional[str] = Field(
        default=None,
        description="Continue an existing conversation. Omit to start a new session "
        "(the response's session_id can be reused on the next call).",
    )


class Source(BaseModel):
    filename: str
    page: Optional[int] = None
    score: float
    snippet: str
    retrievers: List[str] = Field(
        default_factory=list,
        description="Which retriever(s) surfaced this chunk (e.g. ['bm25', 'vector']). "
        "Empty when retrieval_mode='bm25'.",
    )


class RoutingInfo(BaseModel):
    tier: str
    context: int
    recovery_samples: int = 0
    transition: Optional[dict] = None
    path: str = Field(description="'fast' or 'standard' — which tier this request was routed to.")
    top_k: int = Field(description="Retrieval depth actually used, after routing.")
    max_tokens: int = Field(description="Generation length cap actually used, after routing.")
    reasons: List[str] = Field(
        default_factory=list, description="Why this path was chosen."
    )


class CompactionInfo(BaseModel):
    triggered: bool = Field(
        description="Whether older conversation turns were summarized this request."
    )
    turns_summarized: int = Field(
        default=0, description="How many turns were folded into the rolling summary."
    )


class ChatResponse(BaseModel):
    response: str
    reasoning: Optional[str] = Field(
        default=None,
        description="The model's chain-of-thought, if it emitted one (e.g. via <think> tags). "
        "Separated out so it doesn't get mistaken for the actual answer.",
    )
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    generation_time_ms: float
    sources: List[Source] = Field(default_factory=list)
    routing: RoutingInfo
    session_id: str = Field(description="Pass this back on the next request to continue the conversation.")
    compaction: CompactionInfo
    context_budget: int
    effective_output_limit: Optional[int] = None
    requested_max_tokens: Optional[int] = None
    requested_top_k: int
    retrieved_chunks: int
    evidence_chunks: int
    retrieval_ms: float
    end_to_end_ms: float
    ttft_ms: Optional[float] = None
    decode_tokens_per_second: Optional[float] = None
    peak_rss_mib: Optional[float] = None
    initial_rss_mib: Optional[float] = None
    termination_reason: Optional[str] = None
    telemetry: dict
    generation_transitions: list[dict] = Field(default_factory=list)
    attempts: int = 1
    first_attempt: Optional[dict] = None


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    status: str
    num_chunks: int
    metrics: dict
    embedded: bool = Field(
        description="Whether vector embeddings were computed for this document's chunks."
    )


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    num_chunks: int
    ingested_at: float


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_chunks: int


class DeviceStateResponse(BaseModel):
    ram_available_mb: float
    ram_total_mb: float
    cpu_percent: float
    battery_percent: Optional[float] = None
    battery_charging: Optional[bool] = None
    thermal_state: str
    current_routing_path: str = Field(
        description="What path a 'standard' request would be routed to right now, "
        "given current device conditions."
    )


class SessionTurn(BaseModel):
    role: str
    content: str


class SessionInfo(BaseModel):
    session_id: str
    turns: List[SessionTurn]
    rolling_summary: str
    turn_count: int
    created_at: float
    updated_at: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    n_ctx: int
    n_threads: int
