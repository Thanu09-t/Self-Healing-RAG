"""
Document ingestion, vector storage, and Hybrid (Dense + BM25 RRF) retriever.

Uses local ChromaDB + HuggingFace (`all-MiniLM-L6-v2`) when installed locally,
and falls back to a lightweight SQLite + NumPy vector store with Gemini
embeddings (`models/gemini-embedding-001`) + BM25 on serverless runtimes like Vercel.
"""
from collections import Counter
import glob
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from pypdf import PdfReader

from config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_PATH,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    IS_VERCEL,
    RETRIEVAL_K,
    STATE_DB_PATH,
)

logger = logging.getLogger("rag.store")

try:
    import chromadb  # noqa: F401
    from langchain_community.vectorstores import Chroma
    import sentence_transformers  # noqa: F401
    from langchain_huggingface import HuggingFaceEmbeddings

    _HAS_LOCAL_STACK = True
except ImportError:
    Chroma = None
    HuggingFaceEmbeddings = None
    _HAS_LOCAL_STACK = False

_USE_CHROMA = _HAS_LOCAL_STACK and not IS_VERCEL

_embeddings = None
_vector_store = None


class _SqliteVectorStore:
    """Lightweight SQLite + NumPy cosine similarity store for serverless runtimes."""

    def __init__(self, db_path: str, embedding_fn: Any):
        self.db_path = db_path
        self.embedding_fn = embedding_fn
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_chunks (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL DEFAULT '',
                    page INTEGER,
                    start_index INTEGER,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    content TEXT NOT NULL,
                    embedding_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM vector_chunks").fetchone()
        return int(row["cnt"]) if row else 0

    def get(self, include: list[str] | None = None) -> dict[str, list[Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, metadata_json, content FROM vector_chunks ORDER BY rowid"
            ).fetchall()
        return {
            "ids": [r["id"] for r in rows],
            "documents": [r["content"] for r in rows],
            "metadatas": [json.loads(r["metadata_json"] or "{}") for r in rows],
        }

    def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        with self._connect() as conn:
            conn.executemany("DELETE FROM vector_chunks WHERE id = ?", [(i,) for i in ids])

    def add_documents(self, docs: list[Document], ids: list[str]) -> None:
        if not docs:
            return
        vectors: list[list[float]] = [[] for _ in docs]
        if self.embedding_fn is not None:
            try:
                texts = [d.page_content for d in docs]
                vectors = self.embedding_fn.embed_documents(texts)
            except Exception as exc:
                logger.warning("Gemini embedding failed during ingest (%s); continuing with BM25 lexical index.", exc)

        rows = []
        for doc, cid, vec in zip(docs, ids, vectors):
            meta = dict(doc.metadata or {})
            fname = meta.get("filename") or os.path.basename(str(meta.get("source", "")))
            page = meta.get("page") if isinstance(meta.get("page"), int) else None
            start_idx = meta.get("start_index") if isinstance(meta.get("start_index"), int) else None
            rows.append(
                (
                    cid,
                    fname,
                    page,
                    start_idx,
                    json.dumps(meta, ensure_ascii=False),
                    doc.page_content,
                    json.dumps(vec),
                )
            )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO vector_chunks (
                    id, filename, page, start_index, metadata_json, content, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def similarity_search(self, query: str, k: int = RETRIEVAL_K) -> list[Document]:
        if self.embedding_fn is None:
            return []
        try:
            q_vec = np.asarray(self.embedding_fn.embed_query(query), dtype=np.float32)
        except Exception as exc:
            logger.warning("Query embedding failed (%s); falling back to BM25.", exc)
            return []

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT metadata_json, content, embedding_json FROM vector_chunks"
            ).fetchall()

        scored: list[tuple[float, Document]] = []
        for r in rows:
            vec_list = json.loads(r["embedding_json"] or "[]")
            if not vec_list or len(vec_list) != q_vec.shape[0]:
                continue
            vec = np.asarray(vec_list, dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            if v_norm == 0.0:
                continue
            sim = float(np.dot(vec, q_vec) / (v_norm * q_norm))
            scored.append(
                (
                    sim,
                    Document(page_content=r["content"], metadata=json.loads(r["metadata_json"] or "{}")),
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:k]]


def _get_embeddings():
    """Lazily initializes and caches the active embedding client."""
    global _embeddings
    if _embeddings is None:
        if _USE_CHROMA and HuggingFaceEmbeddings is not None:
            try:
                _embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL,
                    model_kwargs={"local_files_only": True},
                )
            except Exception:
                _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        elif GEMINI_API_KEY:
            _embeddings = GoogleGenerativeAIEmbeddings(
                model=GEMINI_EMBEDDING_MODEL,
                google_api_key=GEMINI_API_KEY,
            )
    return _embeddings


def get_embedding_model_name() -> str:
    """Return the active embedding model name for status & health probes."""
    if _USE_CHROMA:
        return EMBEDDING_MODEL
    if GEMINI_API_KEY:
        return GEMINI_EMBEDDING_MODEL.removeprefix("models/")
    return "bm25-lexical-only"


def is_embeddings_loaded() -> bool:
    """Returns True when the embedding client is already initialized in memory."""
    return _embeddings is not None


def get_vector_store():
    """Initializes and returns the cached vector store (Chroma locally, SQLite on Vercel)."""
    global _vector_store
    if _vector_store is None:
        if _USE_CHROMA and Chroma is not None:
            _vector_store = Chroma(
                persist_directory=CHROMA_PATH,
                embedding_function=_get_embeddings(),
            )
        else:
            _vector_store = _SqliteVectorStore(
                db_path=STATE_DB_PATH,
                embedding_fn=_get_embeddings(),
            )
    return _vector_store


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", (text or "").lower())


def _bm25_rank(query: str, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    """Score documents using Okapi BM25 and return sorted (index, score) pairs with score > 0."""
    q_tokens = _tokenize(query)
    if not q_tokens or not docs:
        return []

    tokenized_docs = [_tokenize(d.page_content) for d in docs]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(t) for t in tokenized_docs) / max(1, n_docs)

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for tokens in tokenized_docs:
        counts = Counter(tokens)
        tfs.append(counts)
        for term in counts:
            df[term] += 1

    scores: list[tuple[int, float]] = []
    for idx, tokens in enumerate(tokenized_docs):
        dl = len(tokens)
        if dl == 0:
            continue
        score = 0.0
        tf_map = tfs[idx]
        for term in q_tokens:
            freq = tf_map.get(term, 0)
            if freq == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0:
            scores.append((idx, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def _doc_key(doc: Document) -> tuple[Any, ...]:
    meta = doc.metadata or {}
    return (
        os.path.basename(str(meta.get("source", ""))),
        meta.get("page"),
        meta.get("start_index"),
        doc.page_content[:120],
    )


def hybrid_search(query: str, k: int = RETRIEVAL_K) -> list[Document]:
    """
    Combines dense vector similarity search with lexical BM25 ranking
    using Reciprocal Rank Fusion (RRF).
    """
    total = count_chunks()
    if total == 0:
        return []

    vectorstore = get_vector_store()
    candidate_k = min(total, max(k * 2, 8))
    dense_docs = vectorstore.similarity_search(query, k=candidate_k)

    raw = vectorstore.get(include=["documents", "metadatas"]) or {}
    raw_texts = raw.get("documents") or []
    raw_metas = raw.get("metadatas") or []
    all_docs = [
        Document(page_content=txt, metadata=dict(meta or {}))
        for txt, meta in zip(raw_texts, raw_metas)
        if txt
    ]
    bm25_hits = _bm25_rank(query, all_docs)[:candidate_k]

    rrf_k = 60.0
    fused_scores: dict[tuple[Any, ...], float] = {}
    doc_by_key: dict[tuple[Any, ...], Document] = {}
    sources_by_key: dict[tuple[Any, ...], set[str]] = {}

    for rank, doc in enumerate(dense_docs, start=1):
        key = _doc_key(doc)
        doc_by_key[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        sources_by_key.setdefault(key, set()).add("vector")

    for rank, (doc_idx, _) in enumerate(bm25_hits, start=1):
        doc = all_docs[doc_idx]
        key = _doc_key(doc)
        doc_by_key.setdefault(key, doc)
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        sources_by_key.setdefault(key, set()).add("bm25")

    ranked_keys = sorted(fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True)[:k]
    results: list[Document] = []
    for key in ranked_keys:
        doc = doc_by_key[key]
        methods = sources_by_key.get(key, set())
        meta = dict(doc.metadata or {})
        meta["retrieval_method"] = "hybrid" if len(methods) > 1 else next(iter(methods), "vector")
        results.append(Document(page_content=doc.page_content, metadata=meta))
    return results


class HybridRetriever:
    """Retriever interface compatible with LangChain's .invoke(query) pattern."""

    def __init__(self, k: int = RETRIEVAL_K):
        self.k = k

    def invoke(self, query: str) -> list[Document]:
        return hybrid_search(query, k=self.k)


def get_retriever(k=RETRIEVAL_K):
    """Returns the hybrid vector + BM25 retriever interface for the vector store."""
    return HybridRetriever(k=k)


def _make_chunk_id(doc, idx):
    """Builds a deterministic ID for a document chunk to prevent duplicates."""
    source = doc.metadata.get("source", "")
    start_index = doc.metadata.get("start_index", idx)
    digest = hashlib.sha256(f"{source}:{start_index}:{doc.page_content}".encode("utf-8")).hexdigest()
    return digest


def _load_documents_from_data_dir() -> tuple[list[Document], list[str]]:
    documents: list[Document] = []
    loaded_files: list[str] = []

    for filepath in sorted(glob.glob(os.path.join(DATA_PATH, "*.txt")) + glob.glob(os.path.join(DATA_PATH, "*.md"))):
        filename = os.path.basename(filepath)
        loaded_files.append(filename)
        text = Path(filepath).read_text(encoding="utf-8", errors="replace")
        if text.strip():
            documents.append(Document(page_content=text, metadata={"source": filepath, "filename": filename}))

    for filepath in sorted(glob.glob(os.path.join(DATA_PATH, "*.pdf"))):
        filename = os.path.basename(filepath)
        loaded_files.append(filename)
        reader = PdfReader(filepath)
        for page_idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": filepath, "page": page_idx, "filename": filename},
                    )
                )

    return documents, sorted(set(loaded_files))


def ingest_documents():
    """Loads, splits, indexes documents into the vector store, and refreshes analyses + knowledge graph."""
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH, exist_ok=True)
        print(f"Created data directory at {DATA_PATH}. Please add some files.")
        return 0

    documents, _ = _load_documents_from_data_dir()
    vectorstore = get_vector_store()

    if not documents:
        print(f"No documents found in {DATA_PATH}.")
        existing_ids = (vectorstore.get() or {}).get("ids", [])
        if existing_ids:
            vectorstore.delete(ids=existing_ids)
        _sync_intelligence({})
        return 0

    print(f"Loaded {len(documents)} documents. Splitting...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)
    chunk_counts_by_file: Counter[str] = Counter()
    for chunk in chunks:
        fname = chunk.metadata.get("filename") or os.path.basename(str(chunk.metadata.get("source", "")))
        chunk.metadata["filename"] = fname
        chunk_counts_by_file[fname] += 1

    chunk_ids = [_make_chunk_id(chunk, idx) for idx, chunk in enumerate(chunks)]
    print(f"Split into {len(chunks)} chunks. Indexing...")

    existing = vectorstore.get()
    existing_ids = existing.get("ids", []) if existing else []
    if existing_ids:
        vectorstore.delete(ids=existing_ids)

    vectorstore.add_documents(chunks, ids=chunk_ids)
    print(f"Successfully indexed {len(chunks)} unique chunks.")

    _sync_intelligence(dict(chunk_counts_by_file))
    return len(chunks)


def _sync_intelligence(chunk_counts_by_file: dict[str, int]) -> None:
    """Update per-document analyses and rebuild the Knowledge Graph after ingestion."""
    try:
        from analyzer import sync_data_directory_analyses
        from knowledge_graph import rebuild_graph_from_analyses

        analyses = sync_data_directory_analyses(chunk_counts_by_file)
        rebuild_graph_from_analyses(analyses)
    except Exception as exc:
        print(f"Warning: post-ingest analysis/graph sync failed: {exc}")


def get_chunks_for_document(filename: str) -> list[dict[str, Any]]:
    """Return all indexed chunks belonging to a specific document filename."""
    try:
        raw = get_vector_store().get(include=["documents", "metadatas"]) or {}
    except Exception:
        return []

    texts = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    items = []
    for txt, meta in zip(texts, metas):
        meta = meta or {}
        src_name = meta.get("filename") or os.path.basename(str(meta.get("source", "")))
        if src_name != filename:
            continue
        page = meta.get("page")
        items.append(
            {
                "page": (page + 1) if isinstance(page, int) else None,
                "start_index": meta.get("start_index"),
                "text": txt,
            }
        )

    items.sort(key=lambda x: (x["page"] or 0, x["start_index"] or 0))
    for idx, item in enumerate(items, start=1):
        item["chunk_index"] = idx
    return items


def count_chunks():
    """Returns the number of chunks currently indexed (0 if the store is empty/unavailable)."""
    try:
        store = get_vector_store()
        if hasattr(store, "count"):
            return store.count()
        return store._collection.count()
    except Exception:
        return 0


if __name__ == "__main__":
    ingest_documents()
