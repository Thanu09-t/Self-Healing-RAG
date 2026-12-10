"""
Document intelligence extractor: deterministic stats + page text + cached Gemini
summary, key topics, and knowledge-graph entity/relation extraction.
"""
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from config import DATA_PATH, GEMINI_API_KEY, LLM_MODEL
from telemetry import (
    list_document_analyses,
    prune_document_analyses,
    save_document_analysis,
)

logger = logging.getLogger("rag.analyzer")

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".md"}

STOPWORDS = {
    "about", "above", "after", "again", "against", "all", "also", "among", "and",
    "any", "are", "been", "before", "being", "below", "between", "both", "but",
    "can", "could", "did", "does", "doing", "down", "during", "each", "few",
    "for", "from", "further", "had", "has", "have", "having", "here", "how",
    "into", "its", "just", "more", "most", "not", "now", "off", "once", "only",
    "other", "our", "out", "over", "own", "page", "same", "she", "should",
    "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "too", "under", "until",
    "very", "was", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "your", "using", "used", "use",
    "based", "system", "data", "project", "work", "report",
}

EXTRACTION_PROMPT = PromptTemplate(
    template="""You are an expert technical analyst building a Document Intelligence & Knowledge Graph index.
Analyze the following document and return ONLY valid JSON matching this schema:
{{
  "summary": "2-3 concise sentences summarizing what this document covers.",
  "key_topics": ["Topic 1", "Topic 2", "Topic 3", "Topic 4"],
  "entities": [
    {{"name": "Canonical Entity Name", "type": "Project|Technology|Organization|Person|Concept|Metric|Location", "description": "Short 1-sentence description"}}
  ],
  "relations": [
    {{"source": "Entity Name A", "target": "Entity Name B", "relation": "SHORT_VERB_PHRASE", "evidence": "Short supporting phrase from the text"}}
  ]
}}

Rules:
- Extract 6 to 16 high-signal entities (projects, tools/models/frameworks, organizations, core concepts, metrics).
- Extract 6 to 18 meaningful directed relations between those exact entity names so the knowledge graph is connected.
- Keep relation names short and uppercase like USES, BUILT_WITH, PART_OF, IMPLEMENTS, DEVELOPED_AT, EVALUATES.
- Return raw JSON only (no markdown code fences, no commentary).

Document filename: {filename}
Document text:
{text}""",
    input_variables=["filename", "text"],
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_file_pages(path: Path) -> list[dict[str, Any]]:
    """Load a .pdf, .txt, or .md file into normalized 1-based page entries."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
        pages = []
        for idx, d in enumerate(docs, start=1):
            pnum = d.metadata.get("page")
            page_no = (pnum + 1) if isinstance(pnum, int) else idx
            pages.append({"page": page_no, "text": (d.page_content or "").strip()})
        return pages

    docs = TextLoader(str(path), encoding="utf-8").load()
    full_text = "\n\n".join(d.page_content or "" for d in docs).strip()
    return [{"page": 1, "text": full_text}]


def _sample_text_for_llm(pages: list[dict[str, Any]], max_chars: int = 16000) -> str:
    """Collect a balanced sample across document pages within max_chars."""
    non_empty = [p for p in pages if p["text"]]
    if not non_empty:
        return ""
    joined = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in non_empty)
    if len(joined) <= max_chars:
        return joined

    # Take start, middle, and end pages proportionally so whole doc is represented
    budget_per_page = max(600, max_chars // min(len(non_empty), 10))
    step = max(1, len(non_empty) // 10)
    selected = non_empty[::step][:10]
    if non_empty[-1] not in selected:
        selected[-1] = non_empty[-1]
    parts = [f"[Page {p['page']}]\n{p['text'][:budget_per_page]}" for p in selected]
    return "\n\n".join(parts)[:max_chars]


def _heuristic_analysis(filename: str, pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic offline fallback when LLM analysis is unavailable or rate-limited."""
    full_text = "\n".join(p["text"] for p in pages if p["text"])
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", full_text)
    freq = Counter(w.lower() for w in words if w.lower() not in STOPWORDS)
    top_terms = [term for term, _ in freq.most_common(12)]

    # Summary: first 2 informative sentences
    collapsed = re.sub(r"\s+", " ", full_text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", collapsed) if len(s.strip()) > 30]
    summary = " ".join(sentences[:2])[:450] if sentences else collapsed[:350]
    if not summary:
        summary = f"Indexed document '{filename}' with {len(pages)} page(s)."

    # Extract capitalized multi-word terms / acronyms as lightweight entities
    candidates = re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+){0,2}|[A-Z]{2,6})\b", full_text)
    cand_counts = Counter(c.strip() for c in candidates if len(c.strip()) > 2 and c.strip().lower() not in STOPWORDS)
    entities = [
        {"name": name, "type": "Concept", "description": f"Frequently referenced term ({count} mentions) in {filename}."}
        for name, count in cand_counts.most_common(10)
    ]
    relations = []
    if len(entities) >= 2:
        hub = entities[0]["name"]
        for other in entities[1:6]:
            relations.append(
                {
                    "source": hub,
                    "target": other["name"],
                    "relation": "RELATED_TO",
                    "evidence": f"Co-occurs in {filename}",
                }
            )

    return {
        "summary": summary,
        "key_topics": top_terms[:5],
        "entities": entities,
        "relations": relations,
        "analysis_mode": "heuristic",
    }


def _parse_json_payload(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def _llm_analysis(filename: str, pages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Run a single batched Gemini call to extract summary, topics, entities, and relations."""
    if not GEMINI_API_KEY:
        return None
    sample = _sample_text_for_llm(pages)
    if not sample.strip():
        return None

    try:
        llm = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=GEMINI_API_KEY, temperature=0)
        chain = EXTRACTION_PROMPT | llm | StrOutputParser()
        raw = chain.invoke({"filename": filename, "text": sample})
        parsed = _parse_json_payload(str(raw))

        summary = str(parsed.get("summary") or "").strip()
        topics = [str(t).strip() for t in (parsed.get("key_topics") or []) if str(t).strip()][:8]

        entities = []
        seen_names = set()
        for ent in parsed.get("entities") or []:
            if not isinstance(ent, dict):
                continue
            name = str(ent.get("name") or "").strip()
            if not name or name.lower() in seen_names:
                continue
            seen_names.add(name.lower())
            entities.append(
                {
                    "name": name,
                    "type": str(ent.get("type") or "Concept").strip(),
                    "description": str(ent.get("description") or "").strip(),
                }
            )

        relations = []
        for rel in parsed.get("relations") or []:
            if not isinstance(rel, dict):
                continue
            src = str(rel.get("source") or "").strip()
            dst = str(rel.get("target") or "").strip()
            label = str(rel.get("relation") or "RELATED_TO").strip().upper().replace(" ", "_")
            if src and dst and src.lower() != dst.lower():
                relations.append(
                    {
                        "source": src,
                        "target": dst,
                        "relation": label[:40],
                        "evidence": str(rel.get("evidence") or "").strip()[:220],
                    }
                )

        if not summary and not entities:
            return None

        return {
            "summary": summary,
            "key_topics": topics,
            "entities": entities[:20],
            "relations": relations[:25],
            "analysis_mode": "gemini",
        }
    except Exception as exc:
        logger.warning("Gemini document analysis failed for %s (%s); using heuristic fallback.", filename, exc)
        return None


def analyze_document(
    path: Path,
    chunk_count: int = 0,
    force: bool = False,
    use_llm: bool = True,
) -> dict[str, Any]:
    """
    Analyze a document file, reusing cached SQLite intelligence when the file hash
    is unchanged unless force=True or upgrading from heuristic to Gemini.
    """
    filename = path.name
    file_hash = _sha256_file(path)
    existing_map = {d["filename"]: d for d in list_document_analyses(include_pages=True)}
    cached = existing_map.get(filename)

    if cached and cached.get("file_hash") == file_hash and not force:
        already_upgraded = cached.get("analysis_mode") == "gemini" or not (use_llm and GEMINI_API_KEY)
        if already_upgraded:
            if chunk_count and cached.get("chunk_count") != chunk_count:
                cached["chunk_count"] = chunk_count
                save_document_analysis(cached)
            return cached

    pages = extract_file_pages(path)
    full_text = "\n".join(p["text"] for p in pages)
    word_count = len(re.findall(r"\S+", full_text))
    char_count = len(full_text)

    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", full_text.lower())
    term_counts = Counter(t for t in tokens if t not in STOPWORDS)
    top_terms = [{"term": term, "count": count} for term, count in term_counts.most_common(12)]

    intel = _llm_analysis(filename, pages) if (use_llm and GEMINI_API_KEY) else None
    if intel is None:
        intel = _heuristic_analysis(filename, pages)

    record = {
        "filename": filename,
        "file_hash": file_hash,
        "file_type": path.suffix.lower().lstrip("."),
        "size_bytes": path.stat().st_size,
        "page_count": len(pages),
        "word_count": word_count,
        "char_count": char_count,
        "chunk_count": int(chunk_count),
        "summary": intel["summary"],
        "key_topics": intel["key_topics"],
        "top_terms": top_terms,
        "pages": pages,
        "entities": intel["entities"],
        "relations": intel["relations"],
        "analysis_mode": intel["analysis_mode"],
    }
    save_document_analysis(record)
    return record


def sync_data_directory_analyses(
    chunk_counts_by_file: dict[str, int] | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Ensure every document in DATA_PATH has a fresh cached analysis and prune deleted ones."""
    data_dir = Path(DATA_PATH)
    data_dir.mkdir(parents=True, exist_ok=True)
    chunk_counts_by_file = chunk_counts_by_file or {}

    files = [
        p
        for p in sorted(data_dir.iterdir())
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    ]
    prune_document_analyses({p.name for p in files})

    analyses = []
    for p in files:
        analyses.append(
            analyze_document(
                p,
                chunk_count=chunk_counts_by_file.get(p.name, 0),
                force=force,
                use_llm=True,
            )
        )
    return analyses
