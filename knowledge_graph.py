"""
NetworkX-backed Knowledge Graph store and query helper built from document analyses.
"""
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

import networkx as nx

from config import GRAPH_PATH

STOPWORDS = {
    "about", "what", "which", "where", "when", "who", "how", "does", "with",
    "from", "into", "that", "this", "these", "those", "main", "topics",
    "covered", "documents", "document", "explain", "tell", "give", "the", "and",
}


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return cleaned or "entity"


def _empty_payload() -> dict[str, Any]:
    return {
        "nodes": [],
        "edges": [],
        "stats": {
            "node_count": 0,
            "edge_count": 0,
            "components": 0,
            "documents_linked": 0,
            "type_counts": {},
            "top_entities": [],
        },
    }


def rebuild_graph_from_analyses(analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a unified NetworkX knowledge graph from cached document analyses and save JSON."""
    G = nx.DiGraph()
    edge_agg: dict[tuple[str, str, str], dict[str, Any]] = {}

    for doc in analyses:
        fname = doc.get("filename", "Unknown")
        for ent in doc.get("entities") or []:
            label = str(ent.get("name") or "").strip()
            if not label:
                continue
            nid = _slug(label)
            etype = str(ent.get("type") or "Concept").strip() or "Concept"
            desc = str(ent.get("description") or "").strip()

            if G.has_node(nid):
                node = G.nodes[nid]
                node["mentions"] += 1
                if fname not in node["documents"]:
                    node["documents"].append(fname)
                if len(desc) > len(node["description"]):
                    node["description"] = desc
                if node["type"] == "Concept" and etype != "Concept":
                    node["type"] = etype
                if len(label) > len(node["label"]) and label[0].isupper():
                    node["label"] = label
            else:
                G.add_node(
                    nid,
                    id=nid,
                    label=label,
                    type=etype,
                    description=desc,
                    documents=[fname],
                    mentions=1,
                )

        for rel in doc.get("relations") or []:
            src_name = str(rel.get("source") or "").strip()
            dst_name = str(rel.get("target") or "").strip()
            rlabel = str(rel.get("relation") or "RELATED_TO").strip().upper().replace(" ", "_")
            ev = str(rel.get("evidence") or "").strip()
            if not src_name or not dst_name:
                continue

            src_id = _slug(src_name)
            dst_id = _slug(dst_name)
            if src_id == dst_id:
                continue

            for nid, fallback_label in ((src_id, src_name), (dst_id, dst_name)):
                if not G.has_node(nid):
                    G.add_node(
                        nid,
                        id=nid,
                        label=fallback_label,
                        type="Concept",
                        description="",
                        documents=[fname],
                        mentions=1,
                    )
                elif fname not in G.nodes[nid]["documents"]:
                    G.nodes[nid]["documents"].append(fname)

            key = (src_id, dst_id, rlabel)
            if key in edge_agg:
                edge_agg[key]["weight"] += 1
                if fname not in edge_agg[key]["documents"]:
                    edge_agg[key]["documents"].append(fname)
                if ev and not edge_agg[key]["evidence"]:
                    edge_agg[key]["evidence"] = ev
            else:
                edge_agg[key] = {
                    "source": src_id,
                    "target": dst_id,
                    "relation": rlabel,
                    "documents": [fname],
                    "evidence": ev,
                    "weight": 1,
                }

    for (src_id, dst_id, rlabel), data in edge_agg.items():
        if G.has_edge(src_id, dst_id):
            existing = G.edges[src_id, dst_id]
            if rlabel not in existing["relations"]:
                existing["relations"].append(rlabel)
            existing["weight"] += data["weight"]
            for d in data["documents"]:
                if d not in existing["documents"]:
                    existing["documents"].append(d)
        else:
            G.add_edge(
                src_id,
                dst_id,
                relation=rlabel,
                relations=[rlabel],
                documents=list(data["documents"]),
                evidence=data["evidence"],
                weight=data["weight"],
            )

    centrality = nx.degree_centrality(G) if G.number_of_nodes() > 0 else {}
    nodes_out = []
    type_counts: Counter[str] = Counter()
    all_docs: set[str] = set()

    for nid, attrs in G.nodes(data=True):
        deg = int(G.degree(nid))
        cent = round(float(centrality.get(nid, 0.0)), 4)
        type_counts[attrs["type"]] += 1
        all_docs.update(attrs["documents"])
        nodes_out.append(
            {
                "id": nid,
                "label": attrs["label"],
                "type": attrs["type"],
                "description": attrs["description"],
                "documents": attrs["documents"],
                "mentions": attrs["mentions"],
                "degree": deg,
                "centrality": cent,
            }
        )

    nodes_out.sort(key=lambda n: (n["degree"], n["mentions"], n["label"]), reverse=True)
    edges_out = list(edge_agg.values())
    components = nx.number_weakly_connected_components(G) if G.number_of_nodes() > 0 else 0

    payload = {
        "nodes": nodes_out,
        "edges": edges_out,
        "stats": {
            "node_count": len(nodes_out),
            "edge_count": len(edges_out),
            "components": int(components),
            "documents_linked": len(all_docs),
            "type_counts": dict(type_counts),
            "top_entities": [
                {"id": n["id"], "label": n["label"], "type": n["type"], "degree": n["degree"]}
                for n in nodes_out[:8]
            ],
        },
    }

    Path(GRAPH_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(GRAPH_PATH).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _load_raw_graph() -> dict[str, Any]:
    path = Path(GRAPH_PATH)
    if not path.is_file():
        return _empty_payload()
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _empty_payload()


def load_graph_payload(
    doc_filter: str | None = None,
    entity_type: str | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """Return full or filtered knowledge graph nodes, edges, and summary stats."""
    data = _load_raw_graph()
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    if not doc_filter and not entity_type and not query:
        return data

    q_lower = (query or "").strip().lower()
    matched_ids = set()
    for n in nodes:
        if doc_filter and doc_filter not in (n.get("documents") or []):
            continue
        if entity_type and (n.get("type") or "").lower() != entity_type.lower():
            continue
        if q_lower:
            hay = f"{n.get('label', '')} {n.get('description', '')} {n.get('type', '')}".lower()
            if q_lower not in hay:
                continue
        matched_ids.add(n["id"])

    # Keep 1-hop neighbors when filtering by query text so context remains visible
    visible_ids = set(matched_ids)
    if q_lower and matched_ids:
        for e in edges:
            if e["source"] in matched_ids or e["target"] in matched_ids:
                visible_ids.add(e["source"])
                visible_ids.add(e["target"])

    filtered_nodes = [n for n in nodes if n["id"] in visible_ids]
    filtered_edges = [
        e for e in edges
        if e["source"] in visible_ids and e["target"] in visible_ids
        and (not doc_filter or doc_filter in (e.get("documents") or []))
    ]
    return {
        "nodes": filtered_nodes,
        "edges": filtered_edges,
        "stats": data.get("stats", _empty_payload()["stats"]),
    }


def get_node_detail(node_id: str) -> dict[str, Any] | None:
    """Return a node and its incoming/outgoing relationships."""
    data = _load_raw_graph()
    nodes_by_id = {n["id"]: n for n in data.get("nodes", [])}
    node = nodes_by_id.get(node_id)
    if not node:
        return None

    neighbors = []
    for e in data.get("edges", []):
        if e["source"] == node_id and e["target"] in nodes_by_id:
            tgt = nodes_by_id[e["target"]]
            neighbors.append(
                {
                    "direction": "outgoing",
                    "relation": e["relation"],
                    "target_id": tgt["id"],
                    "target_label": tgt["label"],
                    "target_type": tgt["type"],
                    "evidence": e.get("evidence", ""),
                    "documents": e.get("documents", []),
                }
            )
        elif e["target"] == node_id and e["source"] in nodes_by_id:
            src = nodes_by_id[e["source"]]
            neighbors.append(
                {
                    "direction": "incoming",
                    "relation": e["relation"],
                    "target_id": src["id"],
                    "target_label": src["label"],
                    "target_type": src["type"],
                    "evidence": e.get("evidence", ""),
                    "documents": e.get("documents", []),
                }
            )

    return {"node": node, "connections": neighbors}


def query_graph_facts(question: str, max_facts: int = 6) -> list[dict[str, Any]]:
    """Find knowledge-graph triples relevant to a natural-language question."""
    data = _load_raw_graph()
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    if not nodes or not edges:
        return []

    tokens = {
        t for t in re.findall(r"[a-z0-9]{3,}", (question or "").lower())
        if t not in STOPWORDS
    }
    if not tokens:
        return []

    nodes_by_id = {n["id"]: n for n in nodes}
    scored_nodes: dict[str, int] = {}
    for n in nodes:
        text = f"{n.get('label', '')} {n.get('description', '')}".lower()
        hits = sum(1 for tok in tokens if tok in text)
        if hits > 0:
            scored_nodes[n["id"]] = hits

    if not scored_nodes:
        return []

    facts = []
    for e in edges:
        score = scored_nodes.get(e["source"], 0) + scored_nodes.get(e["target"], 0)
        if score <= 0:
            continue
        src = nodes_by_id.get(e["source"])
        dst = nodes_by_id.get(e["target"])
        if not src or not dst:
            continue
        facts.append(
            {
                "score": score,
                "source": src["label"],
                "relation": e["relation"],
                "target": dst["label"],
                "documents": e.get("documents", []),
                "evidence": e.get("evidence", ""),
            }
        )

    facts.sort(key=lambda f: f["score"], reverse=True)
    return facts[:max_facts]
