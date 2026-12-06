"""Transactional manifest, BM25 postings and identifier-addressable vectors."""

import hashlib
import json
import re
import sqlite3
import time
import unicodedata
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from app.core.config import settings

DB_PATH = settings.STORAGE_DIR / "manifest.db"
NORMALIZATION = "nfkc-whitespace-v1"
VECTOR_FORMAT = "cosine-unit-f32le-v1"
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, filename TEXT NOT NULL, file_hash TEXT NOT NULL,
    file_type TEXT NOT NULL, num_chunks INTEGER NOT NULL, ingested_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    chunk_index INTEGER NOT NULL, page INTEGER, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
INSERT OR IGNORE INTO meta VALUES ('corpus_version', 0), ('lex_count', 0), ('lex_length', 0);
CREATE TABLE IF NOT EXISTS content (
    hash TEXT PRIMARY KEY, text TEXT NOT NULL, normalization TEXT NOT NULL, length INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS content_insert AFTER INSERT ON content BEGIN
    UPDATE meta SET value = value + 1 WHERE key = 'lex_count';
    UPDATE meta SET value = value + NEW.length WHERE key = 'lex_length';
END;
CREATE TRIGGER IF NOT EXISTS content_delete AFTER DELETE ON content BEGIN
    UPDATE meta SET value = value - 1 WHERE key = 'lex_count';
    UPDATE meta SET value = value - OLD.length WHERE key = 'lex_length';
END;
CREATE TABLE IF NOT EXISTS postings (
    term TEXT NOT NULL, hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
    frequency INTEGER NOT NULL, PRIMARY KEY (term, hash)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS postings_hash ON postings(hash);
CREATE TABLE IF NOT EXISTS vectors (
    hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL, vector BLOB NOT NULL, dim INTEGER NOT NULL,
    PRIMARY KEY (hash, fingerprint)
);
CREATE TABLE IF NOT EXISTS operation_log (
    id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, kind TEXT NOT NULL, result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document_sources (
    doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    data BLOB NOT NULL
);
"""


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize(text):
    return TOKEN_RE.findall(text.casefold())


def compute_file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _add_content(conn, content_hash, text):
    if conn.execute("SELECT 1 FROM content WHERE hash=?", (content_hash,)).fetchone():
        return 0
    counts = Counter(tokenize(text))
    created = conn.execute(
        "INSERT OR IGNORE INTO content VALUES (?, ?, ?, ?)",
        (content_hash, text, NORMALIZATION, sum(counts.values())),
    ).rowcount
    if created:
        conn.executemany(
            "INSERT INTO postings VALUES (?, ?, ?)",
            [(term, content_hash, count) for term, count in counts.items()],
        )
    return created


def _version(conn):
    return conn.execute("SELECT value FROM meta WHERE key='corpus_version'").fetchone()[0]


def _advance(conn):
    conn.execute("UPDATE meta SET value=value+1 WHERE key='corpus_version'")


def _record(conn, kind, result):
    conn.execute("INSERT INTO operation_log(timestamp, kind, result) VALUES (?, ?, ?)",
                 (time.time(), kind, json.dumps(result)))


class IndexStore:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self, *, write=False):
        conn = sqlite3.connect(self.path, timeout=60)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        with self.connect(write=True) as conn:
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "hash" not in columns:
                conn.execute("ALTER TABLE chunks ADD COLUMN hash TEXT REFERENCES content(hash)")
                conn.execute("ALTER TABLE chunks ADD COLUMN chunk_config TEXT")
                for row in conn.execute("SELECT chunk_id,text FROM chunks").fetchall():
                    text = normalized(row["text"])
                    content_hash = digest(text)
                    _add_content(conn, content_hash, text)
                    conn.execute("UPDATE chunks SET text=?, hash=?, chunk_config=? WHERE chunk_id=?",
                                 (text, content_hash, "legacy", row["chunk_id"]))
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_hash ON chunks(hash)")
            # Vectors in the legacy schema have no provenance. Backfill from text.
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='embeddings'").fetchone():
                conn.execute("DROP TABLE embeddings")

    def version(self):
        with self.connect() as conn:
            return _version(conn)

    def documents(self):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM documents ORDER BY ingested_at DESC").fetchall()

    def chunks(self, doc_id):
        with self.connect() as conn:
            return list(map(dict, self._chunks(conn, doc_id)))

    @staticmethod
    def _chunks(conn, doc_id):
        return conn.execute("SELECT * FROM chunks WHERE doc_id=? ORDER BY chunk_index",
                            (doc_id,)).fetchall()

    def history(self, kind, limit=20):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id,timestamp,result FROM operation_log WHERE kind=? ORDER BY id DESC LIMIT ?",
                (kind, limit),
            )
            return [{"id": row["id"], "timestamp": row["timestamp"], **json.loads(row["result"])}
                    for row in rows]

    def record(self, kind, result):
        with self.connect(write=True) as conn:
            _record(conn, kind, result)

    @staticmethod
    def _collect(conn, hashes):
        lexical, vectors = 0, 0
        for key in hashes:
            if conn.execute("SELECT 1 FROM chunks WHERE hash=? LIMIT 1", (key,)).fetchone():
                continue
            vectors += conn.execute("DELETE FROM vectors WHERE hash=?", (key,)).rowcount
            lexical += conn.execute("DELETE FROM content WHERE hash=?", (key,)).rowcount
        return lexical, vectors

    def update(self, filename, file_hash, file_type, chunks, config, embedder,
               *, doc_id=None, parse_ms=0, started=None, raw_source=None):
        started = time.perf_counter() if started is None else started
        hashing = time.perf_counter()
        prepared = []
        for chunk in chunks:
            text = normalized(chunk["text"])
            if text:
                prepared.append({**chunk, "text": text, "hash": digest(text)})
        if not prepared:
            raise ValueError(f"No extractable text found in '{filename}'.")
        metrics = {
            "status": "committed", "filename": filename, "parse_ms": parse_ms,
            "hash_ms": (time.perf_counter() - hashing) * 1000, "embedding_ms": 0.0,
            "embedded_chunks": 0, "embedding_invocations": 0, "embeddings_reused": 0,
            "lexical_inserts": 0, "vector_inserts": 0, "lexical_deletes": 0, "vector_deletes": 0,
        }
        try:
            transaction = time.perf_counter()
            with self.connect(write=True) as conn:
                old = conn.execute(
                    "SELECT * FROM documents WHERE doc_id=?" if doc_id else
                    "SELECT * FROM documents WHERE filename=? ORDER BY ingested_at DESC LIMIT 1",
                    (doc_id or filename,),
                ).fetchone()
                if doc_id and old is None:
                    raise KeyError(doc_id)
                if doc_id and conn.execute("SELECT 1 FROM documents WHERE filename=? AND doc_id!=?",
                                           (filename, doc_id)).fetchone():
                    raise ValueError("A document with that name already exists.")
                doc_id = old["doc_id"] if old else str(uuid.uuid4())
                metrics["doc_id"] = doc_id
                previous = self._chunks(conn, doc_id)
                metrics["previous_chunks"] = len(previous)
                metrics["current_chunks"] = len(prepared)
                metrics["corpus_chunks_before"] = conn.execute(
                    "SELECT value FROM meta WHERE key='lex_count'").fetchone()[0]
                before = {row["chunk_index"]: row for row in previous}
                after = {row["chunk_index"]: row for row in prepared}
                metrics["changes"] = []
                for position in sorted(before.keys() | after.keys()):
                    left, right = before.get(position), after.get(position)
                    if left is None:
                        change = "added"
                    elif right is None:
                        change = "removed"
                    else:
                        change = "unchanged" if left["hash"] == right["hash"] else "modified"
                    metrics["changes"].append({
                        "position": position, "status": change,
                        "before": left["hash"] if left else None, "after": right["hash"] if right else None,
                        "before_text": left["text"] if left else None,
                        "after_text": right["text"] if right else None,
                        "before_page": left["page"] if left else None,
                        "after_page": right["page"] if right else None,
                    })
                changes = Counter(row["status"] for row in metrics["changes"])
                metrics.update({status: changes[status] for status in ("added", "removed", "modified", "unchanged")})
                old_hashes = {row["hash"] for row in previous}
                new_hashes = {row["hash"] for row in prepared}
                metrics["new_content_hashes"] = len(new_hashes - old_hashes)
                metrics["removed_content_hashes"] = len(old_hashes - new_hashes)
                same_file = bool(old and old["file_hash"] == file_hash and old["filename"] == filename
                                 and all(row["chunk_config"] == config for row in previous))
                if not same_file:
                    conn.execute(
                        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(doc_id) DO UPDATE SET "
                        "filename=excluded.filename,file_hash=excluded.file_hash,file_type=excluded.file_type,"
                        "num_chunks=excluded.num_chunks,ingested_at=excluded.ingested_at",
                        (doc_id, filename, file_hash, file_type, len(prepared), time.time()),
                    )
                if raw_source is not None:
                    conn.execute("INSERT OR REPLACE INTO document_sources VALUES (?, ?)", (doc_id, raw_source))
                provider = None
                if embedder.is_loaded or embedder.path.exists():
                    embedder.load()
                    provider = embedder.fingerprint()
                metrics["model"] = provider
                fingerprint = f"{provider}|{config}" if provider else None
                computed = set()
                for chunk in prepared:
                    key, text = chunk["hash"], chunk["text"]
                    if key not in old_hashes:
                        metrics["lexical_inserts"] += _add_content(conn, key, text)
                    if fingerprint and not conn.execute(
                        "SELECT 1 FROM vectors WHERE hash=? AND fingerprint=?", (key, fingerprint)
                    ).fetchone():
                        self._embed(conn, embedder, fingerprint, key, text, metrics)
                        computed.add(key)
                    elif fingerprint:
                        metrics["embeddings_reused"] += 1
                    left = before.get(chunk["chunk_index"])
                    if not same_file and (not left or left["hash"] != key or left["page"] != chunk["page"]
                                          or left["chunk_config"] != config):
                        if left:
                            conn.execute("DELETE FROM chunks WHERE chunk_id=?", (left["chunk_id"],))
                        conn.execute(
                            "INSERT INTO chunks(chunk_id,doc_id,chunk_index,page,text,hash,chunk_config) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (str(uuid.uuid4()), doc_id, chunk["chunk_index"], chunk["page"], text, key, config),
                        )
                for change in metrics["changes"]:
                    change["embedding"] = ("unavailable" if not fingerprint else
                                           "computed" if change["after"] in computed else
                                           "reused" if change["after"] else "removed")
                conn.executemany("DELETE FROM chunks WHERE chunk_id=?",
                                 [(before[pos]["chunk_id"],) for pos in before.keys() - after.keys()])
                metrics["lexical_deletes"], metrics["vector_deletes"] = self._collect(conn, old_hashes - new_hashes)
                # When chunking changes, retire variants that no source still references.
                obsolete = conn.execute(
                    "DELETE FROM vectors WHERE hash IN (SELECT hash FROM chunks WHERE doc_id=?) "
                    "AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.hash=vectors.hash "
                    "AND vectors.fingerprint LIKE '%|' || c.chunk_config)",
                    (doc_id,),
                )
                metrics["vector_deletes"] += obsolete.rowcount
                if not same_file or metrics["vector_inserts"]:
                    _advance(conn)
                metrics["corpus_version"] = _version(conn)
                metrics["corpus_chunks_after"] = conn.execute(
                    "SELECT value FROM meta WHERE key='lex_count'").fetchone()[0]
                metrics["transaction_ms"] = (time.perf_counter() - transaction) * 1000
                metrics["index_ms"] = max(0, metrics["transaction_ms"] - metrics["embedding_ms"])
                conn.commit()
            metrics["commit_ms"] = (time.perf_counter() - transaction) * 1000 - metrics["transaction_ms"]
        except Exception as exc:
            self.record("index", {**metrics, "status": "failed", "error": str(exc),
                                  "total_ms": (time.perf_counter() - started) * 1000})
            raise
        metrics["total_ms"] = (time.perf_counter() - started) * 1000
        self.record("index", metrics)
        return {
            "doc_id": doc_id, "filename": filename, "num_chunks": len(prepared),
            "status": "skipped_unchanged" if same_file and not computed else "reingested" if old else "ingested",
            "embedded": fingerprint is not None, "metrics": metrics,
        }

    @staticmethod
    def _embed(conn, embedder, fingerprint, key, text, metrics):
        start = time.perf_counter()
        metrics["embedding_invocations"] += 1
        vector = np.asarray(embedder.embed(text), dtype="<f4")
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all() or not vector.any():
            raise ValueError("The embedding runtime returned an invalid vector.")
        conn.execute("INSERT INTO vectors VALUES (?, ?, ?, ?)",
                     (key, fingerprint, vector.tobytes(), vector.size))
        metrics["embedded_chunks"] += 1
        metrics["vector_inserts"] += 1
        metrics["embedding_ms"] += (time.perf_counter() - start) * 1000

    def backfill(self, embedder):
        embedder.load()
        provider = embedder.fingerprint()
        metrics = {"embedded_chunks": 0, "embedding_invocations": 0, "vector_inserts": 0, "embedding_ms": 0.0}
        with self.connect(write=True) as conn:
            missing = conn.execute(
                "SELECT DISTINCT c.hash,c.text,c.chunk_config FROM chunks c "
                "WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.hash=c.hash "
                "AND v.fingerprint=? || '|' || c.chunk_config)", (provider,),
            ).fetchall()
            for row in missing:
                self._embed(conn, embedder, f"{provider}|{row['chunk_config']}", row["hash"], row["text"], metrics)
            obsolete = conn.execute("DELETE FROM vectors WHERE substr(fingerprint,1,?) != ?",
                                    (len(provider) + 1, provider + "|")).rowcount
            if missing or obsolete:
                _advance(conn)
                _record(conn, "index", {"status": "committed", "action": "backfill", "model": provider,
                                        "vector_deletes": obsolete, "corpus_version": _version(conn), **metrics})
        return metrics

    def delete(self, doc_id):
        with self.connect(write=True) as conn:
            chunks = self._chunks(conn, doc_id)
            doc = conn.execute("SELECT filename FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
            if not doc:
                raise KeyError(doc_id)
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            lexical, vectors = self._collect(conn, {row["hash"] for row in chunks})
            _advance(conn)
            result = {"action": "delete", "status": "committed", "filename": doc["filename"],
                      "previous_chunks": len(chunks), "current_chunks": 0, "removed": len(chunks),
                      "lexical_deletes": lexical, "vector_deletes": vectors, "corpus_version": _version(conn)}
            _record(conn, "index", result)
            return result

    def rename(self, doc_id, filename):
        with self.connect(write=True) as conn:
            if conn.execute("SELECT 1 FROM documents WHERE filename=? AND doc_id!=?",
                            (filename, doc_id)).fetchone():
                raise ValueError("A document with that name already exists.")
            row = conn.execute("SELECT filename,file_type,num_chunks FROM documents WHERE doc_id=?",
                               (doc_id,)).fetchone()
            if not row:
                raise KeyError(doc_id)
            if Path(filename).suffix.lower() != f".{row['file_type']}":
                raise ValueError("Keep the existing file extension when renaming.")
            conn.execute("UPDATE documents SET filename=? WHERE doc_id=?", (filename, doc_id))
            _advance(conn)
            result = {"action": "rename", "status": "committed", "filename": filename,
                      "previous_name": row["filename"], "unchanged": row["num_chunks"],
                      "embedding_invocations": 0, "corpus_version": _version(conn)}
            _record(conn, "index", result)
            return result


def default_store():
    return IndexStore(DB_PATH)


def init_db():
    if not DB_PATH.exists():
        data_dir = settings.DATA_DIR
        legacy = data_dir / "luminix" / "manifest.db"
        if DB_PATH.resolve() == (data_dir / "safron" / "manifest.db").resolve() and legacy.is_file():
            raise RuntimeError("A legacy database exists and the safrOn1.0 database is missing. Restore a verified migrated database or configure a separate storage directory before starting.")
        for source in (settings.DATA_DIR / "manifest-baseline.db",
                       Path(__file__).with_name("manifest.db")):
            if source.is_file() and source.resolve() != DB_PATH.resolve():
                DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True) as old:
                    with sqlite3.connect(DB_PATH) as new:
                        old.backup(new)
                break
    default_store().initialize()


def get_corpus_version():
    return default_store().version()


def list_documents():
    return default_store().documents()


def list_embeddings():
    with default_store().connect() as conn:
        return conn.execute("SELECT * FROM vectors").fetchall()
