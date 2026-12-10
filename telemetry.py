"""
SQLite persistence for RAG query telemetry, per-node timings, and cached document analyses.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import STATE_DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    Path(STATE_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(STATE_DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create SQLite tables if they do not exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS query_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                final_question TEXT,
                status TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0,
                fallback INTEGER NOT NULL DEFAULT 0,
                retries INTEGER NOT NULL DEFAULT 0,
                total_ms REAL NOT NULL DEFAULT 0,
                retrieved_total INTEGER NOT NULL DEFAULT 0,
                relevant_kept INTEGER NOT NULL DEFAULT 0,
                source_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                steps_json TEXT NOT NULL DEFAULT '[]',
                sources_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS document_analyses (
                filename TEXT PRIMARY KEY,
                file_hash TEXT NOT NULL,
                file_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                page_count INTEGER NOT NULL DEFAULT 0,
                word_count INTEGER NOT NULL DEFAULT 0,
                char_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL DEFAULT '',
                key_topics_json TEXT NOT NULL DEFAULT '[]',
                top_terms_json TEXT NOT NULL DEFAULT '[]',
                pages_json TEXT NOT NULL DEFAULT '[]',
                entities_json TEXT NOT NULL DEFAULT '[]',
                relations_json TEXT NOT NULL DEFAULT '[]',
                analysis_mode TEXT NOT NULL DEFAULT 'heuristic',
                analyzed_at TEXT NOT NULL
            );
            """
        )


def record_query_run(
    *,
    question: str,
    final_question: str | None,
    status: str,
    verified: bool,
    fallback: bool,
    retries: int,
    total_ms: float,
    retrieved_total: int,
    relevant_kept: int,
    source_count: int,
    steps: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    error_message: str | None = None,
) -> int:
    """Persist a completed or failed query run for the metrics dashboard."""
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO query_runs (
                created_at, question, final_question, status, verified, fallback,
                retries, total_ms, retrieved_total, relevant_kept, source_count,
                error_message, steps_json, sources_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now_iso(),
                question,
                final_question,
                status,
                int(verified),
                int(fallback),
                int(retries),
                round(float(total_ms), 2),
                int(retrieved_total),
                int(relevant_kept),
                int(source_count),
                error_message,
                json.dumps(steps, ensure_ascii=False),
                json.dumps(sources, ensure_ascii=False),
            ),
        )
        return int(cur.lastrowid or 0)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def get_metrics_summary(limit: int = 25) -> dict[str, Any]:
    """Return aggregated RAG metrics, per-node timings, and recent run traces."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM query_runs ORDER BY id DESC LIMIT 200"
        ).fetchall()

    total = len(rows)
    counts = {"verified": 0, "self_healed": 0, "fallback": 0, "unverified": 0, "error": 0}
    latencies: list[float] = []
    precision_samples: list[float] = []
    node_totals: dict[str, list[float]] = {}
    last_error = None

    recent_runs = []
    for i, r in enumerate(rows):
        st = r["status"]
        counts[st] = counts.get(st, 0) + 1
        if st != "error" and r["total_ms"] > 0:
            latencies.append(float(r["total_ms"]))
        if r["retrieved_total"] > 0:
            precision_samples.append(min(1.0, r["relevant_kept"] / r["retrieved_total"]))
        if st == "error" and last_error is None:
            last_error = {"at": r["created_at"], "message": r["error_message"] or "Pipeline error"}

        steps = json.loads(r["steps_json"] or "[]")
        for s in steps:
            node = s.get("node")
            dur = s.get("duration_ms")
            if node and isinstance(dur, (int, float)):
                node_totals.setdefault(node, []).append(float(dur))

        if i < limit:
            recent_runs.append(
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "question": r["question"],
                    "final_question": r["final_question"],
                    "status": st,
                    "verified": bool(r["verified"]),
                    "fallback": bool(r["fallback"]),
                    "retries": r["retries"],
                    "total_ms": r["total_ms"],
                    "retrieved_total": r["retrieved_total"],
                    "relevant_kept": r["relevant_kept"],
                    "source_count": r["source_count"],
                    "error_message": r["error_message"],
                    "steps": steps,
                    "sources": json.loads(r["sources_json"] or "[]"),
                }
            )

    non_err = max(1, total - counts["error"])
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    avg_precision = round((sum(precision_samples) / len(precision_samples)) * 100, 1) if precision_samples else 0.0

    avg_node_ms = {
        node: {
            "avg_ms": round(sum(vals) / len(vals), 1),
            "calls": len(vals),
        }
        for node, vals in node_totals.items()
    }

    return {
        "total_queries": total,
        "counts": counts,
        "rates": {
            "first_pass_pct": round((counts["verified"] / non_err) * 100, 1) if total else 0.0,
            "self_heal_pct": round((counts["self_healed"] / non_err) * 100, 1) if total else 0.0,
            "fallback_pct": round((counts["fallback"] / non_err) * 100, 1) if total else 0.0,
            "error_pct": round((counts["error"] / total) * 100, 1) if total else 0.0,
            "avg_retrieval_precision_pct": avg_precision,
        },
        "latency": {
            "avg_ms": avg_latency,
            "p95_ms": _percentile(latencies, 95),
            "by_node": avg_node_ms,
        },
        "last_error": last_error,
        "recent_runs": recent_runs,
    }


def clear_query_runs() -> None:
    """Clear recorded query telemetry."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM query_runs")


def save_document_analysis(record: dict[str, Any]) -> None:
    """Insert or update cached analysis metadata for an indexed document."""
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO document_analyses (
                filename, file_hash, file_type, size_bytes, page_count,
                word_count, char_count, chunk_count, summary,
                key_topics_json, top_terms_json, pages_json,
                entities_json, relations_json, analysis_mode, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(filename) DO UPDATE SET
                file_hash=excluded.file_hash,
                file_type=excluded.file_type,
                size_bytes=excluded.size_bytes,
                page_count=excluded.page_count,
                word_count=excluded.word_count,
                char_count=excluded.char_count,
                chunk_count=excluded.chunk_count,
                summary=excluded.summary,
                key_topics_json=excluded.key_topics_json,
                top_terms_json=excluded.top_terms_json,
                pages_json=excluded.pages_json,
                entities_json=excluded.entities_json,
                relations_json=excluded.relations_json,
                analysis_mode=excluded.analysis_mode,
                analyzed_at=excluded.analyzed_at
            """,
            (
                record["filename"],
                record["file_hash"],
                record["file_type"],
                int(record.get("size_bytes", 0)),
                int(record.get("page_count", 0)),
                int(record.get("word_count", 0)),
                int(record.get("char_count", 0)),
                int(record.get("chunk_count", 0)),
                record.get("summary", ""),
                json.dumps(record.get("key_topics", []), ensure_ascii=False),
                json.dumps(record.get("top_terms", []), ensure_ascii=False),
                json.dumps(record.get("pages", []), ensure_ascii=False),
                json.dumps(record.get("entities", []), ensure_ascii=False),
                json.dumps(record.get("relations", []), ensure_ascii=False),
                record.get("analysis_mode", "heuristic"),
                record.get("analyzed_at") or _utc_now_iso(),
            ),
        )


def _decode_analysis_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "filename": row["filename"],
        "file_hash": row["file_hash"],
        "file_type": row["file_type"],
        "size_bytes": row["size_bytes"],
        "page_count": row["page_count"],
        "word_count": row["word_count"],
        "char_count": row["char_count"],
        "chunk_count": row["chunk_count"],
        "summary": row["summary"],
        "key_topics": json.loads(row["key_topics_json"] or "[]"),
        "top_terms": json.loads(row["top_terms_json"] or "[]"),
        "pages": json.loads(row["pages_json"] or "[]"),
        "entities": json.loads(row["entities_json"] or "[]"),
        "relations": json.loads(row["relations_json"] or "[]"),
        "analysis_mode": row["analysis_mode"],
        "analyzed_at": row["analyzed_at"],
    }


def get_document_analysis(filename: str) -> dict[str, Any] | None:
    """Fetch stored document analysis for a specific filename."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM document_analyses WHERE filename = ?",
            (filename,),
        ).fetchone()
    return _decode_analysis_row(row) if row else None


def list_document_analyses(include_pages: bool = False) -> list[dict[str, Any]]:
    """List all analyzed documents ordered by filename."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM document_analyses ORDER BY filename COLLATE NOCASE"
        ).fetchall()
    out = []
    for row in rows:
        item = _decode_analysis_row(row)
        if not include_pages:
            item.pop("pages", None)
        out.append(item)
    return out


def delete_document_analysis(filename: str) -> None:
    """Remove stored analysis for a deleted document."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM document_analyses WHERE filename = ?", (filename,))


def prune_document_analyses(valid_filenames: set[str]) -> None:
    """Delete cached analyses for files no longer present in data/."""
    init_db()
    with _connect() as conn:
        rows = conn.execute("SELECT filename FROM document_analyses").fetchall()
        stale = [r["filename"] for r in rows if r["filename"] not in valid_filenames]
        if stale:
            conn.executemany(
                "DELETE FROM document_analyses WHERE filename = ?",
                [(name,) for name in stale],
            )
