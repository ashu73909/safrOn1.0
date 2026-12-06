"""Safe upload and replacement of a local source."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, UploadFile

from app.ingestion.indexer import ingest_file
from app.ingestion.parser import SUPPORTED_EXTENSIONS
from app.models.schemas import IngestResponse

router = APIRouter()
MAX_UPLOAD = 50 * 1024**2


def validate_name(name):
    if (not name or len(name) > 180 or name in {".", ".."} or
            any(char in name for char in ("/", "\\", ":", "\x00"))):
        raise HTTPException(400, "Provide a valid filename without a directory.")
    return name


def ingest_upload(file, doc_id=None):
    name = validate_name(file.filename)
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Supported file types are {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
    with TemporaryDirectory(prefix="safron-upload-") as temp:
        path = Path(temp) / f"source{ext}"
        with path.open("wb") as target:
            size = 0
            while block := file.file.read(64 * 1024):
                size += len(block)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Uploads are limited to 50 MiB.")
                target.write(block)
        return ingest_saved_file(path, name, doc_id)


def ingest_saved_file(path, name, doc_id=None):
    from pypdf.errors import PdfReadError

    try:
        return ingest_file(path, original_filename=name, doc_id=doc_id, preserve_source=True)
    except (ValueError, PdfReadError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, "Document not found.") from exc
    except Exception as exc:
        raise HTTPException(500, f"Ingestion failed: {exc}") from exc


@router.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile):
    return ingest_upload(file)
