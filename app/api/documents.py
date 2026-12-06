"""Document management and inspection of committed source relationships."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.api.ingest import ingest_saved_file, ingest_upload, validate_name
from app.models.schemas import DocumentInfo, DocumentListResponse, IngestResponse
from app.storage import manifest

router = APIRouter()


class RenameRequest(BaseModel):
    filename: str


class EditText(BaseModel):
    text: str = Field(min_length=1, max_length=1_000_000)


@router.get("/documents", response_model=DocumentListResponse)
def list_documents():
    documents = [DocumentInfo(**dict(row)) for row in manifest.list_documents()]
    return DocumentListResponse(documents=documents, total_chunks=sum(d.num_chunks for d in documents))


@router.get("/documents/{doc_id}")
def inspect(doc_id: str):
    store = manifest.default_store()
    with store.connect() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if doc is None:
            raise HTTPException(404, "Document not found.")
        chunks = [dict(row) for row in store._chunks(conn, doc_id)]
        source = conn.execute("SELECT data FROM document_sources WHERE doc_id=?", (doc_id,)).fetchone()
        editable = doc["file_type"] in {"txt", "md"} and source is not None and len(source[0]) <= 1_000_000
        return {"document": dict(doc), "chunks": chunks,
                "text": source[0].decode("utf-8", errors="replace") if editable else None}


@router.put("/documents/{doc_id}/file", response_model=IngestResponse)
def replace(doc_id: str, file: UploadFile):
    return ingest_upload(file, doc_id)


@router.put("/documents/{doc_id}/text", response_model=IngestResponse)
def edit(doc_id: str, edit: EditText):
    doc = inspect(doc_id)
    if doc["text"] is None:
        raise HTTPException(422, "Upload a new TXT or Markdown source to enable editing.")
    name = doc["document"]["filename"]
    with TemporaryDirectory(prefix="safron-edit-") as temp:
        path = Path(temp) / f"source{Path(name).suffix}"
        path.write_text(edit.text, encoding="utf-8")
        return ingest_saved_file(path, name, doc_id)


@router.patch("/documents/{doc_id}")
def rename(doc_id: str, payload: RenameRequest):
    try:
        return manifest.default_store().rename(doc_id, validate_name(payload.filename))
    except KeyError as exc:
        raise HTTPException(404, "Document not found.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/documents/{doc_id}")
def delete(doc_id: str):
    try:
        return manifest.default_store().delete(doc_id)
    except KeyError as exc:
        raise HTTPException(404, "Document not found.") from exc
