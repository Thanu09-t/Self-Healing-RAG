"""
FastAPI server for the Self-Healing RAG pipeline.

Run:  uvicorn api:app --reload --port 8000
Open: http://localhost:8000
"""
import json
import logging
import os
from pathlib import Path
import re
import time

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyzer import ALLOWED_EXTENSIONS, analyze_document
from config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_PATH,
    GEMINI_API_KEY,
    LLM_MODEL,
    MAX_RETRIES,
    RETRIEVAL_K,
    STATE_DB_PATH,
)
from document_store import (
    count_chunks,
    get_chunks_for_document,
    get_embedding_model_name,
    ingest_documents,
    is_embeddings_loaded,
)
from graph import build_graph
from knowledge_graph import get_node_detail, load_graph_payload, rebuild_graph_from_analyses
import telemetry

logger = logging.getLogger("rag.api")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Self-Healing RAG")
_graph = None

telemetry.init_db()


def get_graph():
    """Compile the LangGraph workflow once and reuse it."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_filename(name: str) -> str:
    """Strip any path components and unsafe characters from an uploaded filename."""
    name = os.path.basename(name or "").strip()
    name = re.sub(r"[^\w.\- ]", "_", name)
    return name


def _list_documents():
    data_dir = Path(DATA_PATH)
    data_dir.mkdir(parents=True, exist_ok=True)
    analyses = {a["filename"]: a for a in telemetry.list_document_analyses(include_pages=False)}
    docs = []
    for p in sorted(data_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
            stat = p.stat()
            ana = analyses.get(p.name)
            docs.append(
                {
                    "name": p.name,
                    "type": p.suffix.lower().lstrip("."),
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                    "analyzed": ana is not None,
                    "analysis_mode": ana.get("analysis_mode") if ana else None,
                    "page_count": ana.get("page_count") if ana else None,
                    "word_count": ana.get("word_count") if ana else None,
                    "chunk_count": ana.get("chunk_count") if ana else None,
                    "entities_count": len(ana.get("entities", [])) if ana else 0,
                    "key_topics": ana.get("key_topics", []) if ana else [],
                }
            )
    return docs


def _serialize_doc(doc, snippet_chars: int = 700):
    meta = doc.metadata or {}
    page = meta.get("page")
    return {
        "source": os.path.basename(str(meta.get("source", "Unknown"))),
        "page": (page + 1) if isinstance(page, int) else None,  # PyPDF pages are 0-based
        "start_index": meta.get("start_index"),
        "retrieval_method": meta.get("retrieval_method", "hybrid"),
        "text": doc.page_content[:snippet_chars],
        "truncated": len(doc.page_content) > snippet_chars,
    }


def _dedupe_sources(docs):
    seen, out = set(), []
    for d in docs:
        s = _serialize_doc(d)
        key = (s["source"], s["page"], s["start_index"])
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _resolve_doc_path(name: str) -> Path:
    safe = _safe_filename(name)
    path = Path(DATA_PATH) / safe
    if not safe or safe != name or not path.is_file() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Document not found")
    return path


def _storage_footprint_kb() -> float:
    total_bytes = 0
    for target in (Path(STATE_DB_PATH), Path(CHROMA_PATH) / "chroma.sqlite3"):
        if target.is_file():
            total_bytes += target.stat().st_size
    return round(total_bytes / 1024.0, 1)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/api/status")
def status():
    docs = _list_documents()
    graph_stats = load_graph_payload().get("stats", {})
    return {
        "api_key_configured": bool(GEMINI_API_KEY),
        "model": LLM_MODEL,
        "embedding_model": get_embedding_model_name(),
        "retrieval_mode": "hybrid",
        "documents": len(docs),
        "chunks": count_chunks(),
        "graph_nodes": graph_stats.get("node_count", 0),
        "graph_edges": graph_stats.get("edge_count", 0),
        "config": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "retrieval_k": RETRIEVAL_K,
            "max_retries": MAX_RETRIES,
        },
    }


@app.get("/api/documents")
def documents():
    return {"documents": _list_documents()}


@app.get("/api/documents/{name}/analysis")
async def document_analysis(name: str):
    path = _resolve_doc_path(name)
    chunks = await run_in_threadpool(get_chunks_for_document, path.name)
    analysis = telemetry.get_document_analysis(path.name)
    if analysis is None:
        analysis = await run_in_threadpool(analyze_document, path, len(chunks), False, True)
        await run_in_threadpool(
            rebuild_graph_from_analyses,
            telemetry.list_document_analyses(include_pages=False),
        )
    elif chunks and analysis.get("chunk_count") != len(chunks):
        analysis["chunk_count"] = len(chunks)
        telemetry.save_document_analysis(analysis)

    return {"analysis": analysis, "chunks": chunks}


@app.post("/api/documents/{name}/analyze")
async def reanalyze_document(name: str):
    path = _resolve_doc_path(name)
    chunks = await run_in_threadpool(get_chunks_for_document, path.name)
    analysis = await run_in_threadpool(analyze_document, path, len(chunks), True, True)
    graph = await run_in_threadpool(
        rebuild_graph_from_analyses,
        telemetry.list_document_analyses(include_pages=False),
    )
    return {"analysis": analysis, "chunks": chunks, "graph_stats": graph.get("stats", {})}


@app.get("/api/documents/{name}/file")
def download_document(name: str):
    path = _resolve_doc_path(name)
    return FileResponse(path, filename=path.name)


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    saved, rejected = [], []
    Path(DATA_PATH).mkdir(parents=True, exist_ok=True)
    for f in files:
        name = _safe_filename(f.filename)
        ext = Path(name).suffix.lower()
        if not name or ext not in ALLOWED_EXTENSIONS:
            rejected.append({"name": f.filename, "reason": "Unsupported type (use .txt, .pdf, .md)"})
            continue
        content = await f.read()
        if len(content) > MAX_UPLOAD_BYTES:
            rejected.append({"name": name, "reason": "File larger than 25 MB"})
            continue
        (Path(DATA_PATH) / name).write_bytes(content)
        saved.append(name)
    return {"saved": saved, "rejected": rejected}


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    path = _resolve_doc_path(name)
    path.unlink()
    telemetry.delete_document_analysis(path.name)
    rebuild_graph_from_analyses(telemetry.list_document_analyses(include_pages=False))
    return {"deleted": path.name}


@app.post("/api/ingest")
async def ingest():
    try:
        chunks = await run_in_threadpool(ingest_documents)
    except Exception as exc:  # surface embedding / chroma problems to the UI
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")
    graph_stats = load_graph_payload().get("stats", {})
    return {
        "chunks": chunks or 0,
        "documents": len(_list_documents()),
        "graph_nodes": graph_stats.get("node_count", 0),
        "graph_edges": graph_stats.get("edge_count", 0),
    }


@app.get("/api/graph")
def knowledge_graph(
    doc: str | None = Query(default=None),
    type: str | None = Query(default=None),
    q: str | None = Query(default=None),
):
    return load_graph_payload(doc_filter=doc, entity_type=type, query=q)


@app.get("/api/graph/node/{node_id}")
def knowledge_graph_node(node_id: str):
    detail = get_node_detail(node_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Entity not found")
    return detail


@app.get("/api/metrics")
def metrics():
    summary = telemetry.get_metrics_summary()
    docs = _list_documents()
    analyses = telemetry.list_document_analyses(include_pages=False)
    graph_stats = load_graph_payload().get("stats", {})
    summary["health"] = {
        "api_key_configured": bool(GEMINI_API_KEY),
        "llm_model": LLM_MODEL,
        "embedding_model": get_embedding_model_name(),
        "embeddings_loaded": is_embeddings_loaded(),
        "retrieval_mode": "Hybrid (Dense Vector + BM25 RRF)",
        "documents": len(docs),
        "analyzed_documents": len(analyses),
        "chunks": count_chunks(),
        "graph_nodes": graph_stats.get("node_count", 0),
        "graph_edges": graph_stats.get("edge_count", 0),
        "storage_kb": _storage_footprint_kb(),
        "max_retries": MAX_RETRIES,
        "retrieval_k": RETRIEVAL_K,
    }
    return summary


@app.post("/api/metrics/reset")
def reset_metrics():
    telemetry.clear_query_runs()
    return {"reset": True}


class QueryRequest(BaseModel):
    question: str


@app.post("/api/query/stream")
def query_stream(req: QueryRequest):
    """
    Runs the self-healing graph and streams one SSE event per node execution,
    followed by a final event with the answer, sources, and timings.
    """
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set. Add it to your .env file.")

    def event_stream():
        graph = get_graph()
        inputs = {"question": question, "documents": [], "graph_hits": [], "generation": "", "retry_count": 0}
        state = dict(inputs)
        used_fallback = False
        steps = 0
        trace_steps = []
        retrieved_total = 0
        relevant_kept = 0
        t_start = time.perf_counter()
        t_node = t_start
        yield _sse({"type": "start", "question": question})

        try:
            for update in graph.stream(inputs, stream_mode="updates"):
                for node, delta in update.items():
                    delta = delta or {}
                    prev_docs = state.get("documents", [])
                    state.update(delta)
                    steps += 1
                    now = time.perf_counter()
                    duration_ms = round((now - t_node) * 1000, 1)
                    t_node = now
                    detail = {}

                    if node == "retrieve":
                        docs = delta.get("documents", [])
                        retrieved_total += len(docs)
                        detail = {
                            "count": len(docs),
                            "documents": [_serialize_doc(d) for d in docs],
                            "graph_hits": delta.get("graph_hits", []),
                            "question": state.get("question"),
                        }
                    elif node == "grade_documents":
                        kept = delta.get("documents", [])
                        relevant_kept += len(kept)
                        detail = {
                            "relevant": bool(delta.get("is_relevant")),
                            "kept": len(kept),
                            "total": len(prev_docs),
                            "documents": [_serialize_doc(d, 300) for d in kept],
                        }
                    elif node == "generate":
                        detail = {"draft": delta.get("generation", "")}
                    elif node == "grade_answer":
                        detail = {
                            "grounded": bool(delta.get("is_grounded")),
                            "answers_question": bool(delta.get("answers_question")),
                        }
                    elif node == "rewrite_query":
                        detail = {
                            "new_question": delta.get("question"),
                            "retry": delta.get("retry_count"),
                        }
                    elif node == "fallback_response":
                        used_fallback = True

                    trace_steps.append(
                        {
                            "index": steps,
                            "node": node,
                            "duration_ms": duration_ms,
                            "summary": {k: v for k, v in detail.items() if k not in ("documents", "draft")},
                        }
                    )
                    yield _sse(
                        {
                            "type": "step",
                            "node": node,
                            "index": steps,
                            "duration_ms": duration_ms,
                            "detail": detail,
                        }
                    )

            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            verified = (
                not used_fallback
                and bool(state.get("is_grounded"))
                and bool(state.get("answers_question"))
            )
            retries = int(state.get("retry_count", 0))
            sources = [] if used_fallback else _dedupe_sources(state.get("documents", []))

            if used_fallback:
                run_status = "fallback"
            elif verified and retries > 0:
                run_status = "self_healed"
            elif verified:
                run_status = "verified"
            else:
                run_status = "unverified"

            telemetry.record_query_run(
                question=question,
                final_question=state.get("question"),
                status=run_status,
                verified=verified,
                fallback=used_fallback,
                retries=retries,
                total_ms=total_ms,
                retrieved_total=retrieved_total,
                relevant_kept=relevant_kept,
                source_count=len(sources),
                steps=trace_steps,
                sources=sources,
            )

            yield _sse(
                {
                    "type": "final",
                    "answer": state.get("generation", ""),
                    "verified": verified,
                    "fallback": used_fallback,
                    "retries": retries,
                    "total_ms": total_ms,
                    "final_question": state.get("question"),
                    "sources": sources,
                }
            )
        except Exception as exc:
            logger.exception("Pipeline error")
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                msg = "Gemini rate limit reached (free-tier quota). Wait a minute and try again."
            elif "API key" in msg or "API_KEY" in msg or "403" in msg or "401" in msg:
                msg = "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            telemetry.record_query_run(
                question=question,
                final_question=state.get("question"),
                status="error",
                verified=False,
                fallback=False,
                retries=int(state.get("retry_count", 0)),
                total_ms=total_ms,
                retrieved_total=retrieved_total,
                relevant_kept=relevant_kept,
                source_count=0,
                steps=trace_steps,
                sources=[],
                error_message=msg,
            )
            yield _sse({"type": "error", "message": msg})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
