"""Build a sharded, ultra-fast Edge Index (`data/edge/`) for Cloudflare Workers.

Splits the 2,812+ atom corpus into:
  - `data/edge/core.json` (~1.2-1.6 MB): compact BM25 vocab + doc headers +
    top synonyms + 32-dim int8 atom vectors (`JSON.parse` in ~5ms on V8!).
  - `data/edge/shards/s{0..N}.json` (~80 KB each, 100 atoms per shard):
    lazy-fetched on demand by the Worker and cached in Cloudflare KV.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_index import RAW_DIR, ROOT_DIR, load_synonyms, tokenize

EDGE_DIR = ROOT_DIR / "data" / "edge"
SHARDS_DIR = EDGE_DIR / "shards"
EDGE_VEC_DIM = 32
SHARD_SIZE = 100

GENERIC_NON_ENTITIES = {
    "常见误区", "注意事项", "避坑", "方法", "技巧", "建议", "攻略", "指南",
    "缺点", "优点", "区别", "对比", "原因", "原理", "例子", "案例", "问题",
    "怎么选", "怎么办", "如何", "总结", "清单", "步骤", "方案", "心态",
    "沟通", "规划", "选择", "时间", "效率", "成本", "风险", "安全",
}


def hash_token_into_vec(term: str, weight: float, out_vec: list[float], dim: int = EDGE_VEC_DIM) -> None:
    h1 = 2166136261 & 0xFFFFFFFF
    h2 = 3361493399 & 0xFFFFFFFF
    for ch in term:
        c = ord(ch)
        h1 = ((h1 ^ c) * 16777619) & 0xFFFFFFFF
        h2 = ((h2 ^ (c + 31)) * 2246822519) & 0xFFFFFFFF
    for k in range(4):
        mix = ((h1 ^ ((h2 + k * 0x9E3779B9) & 0xFFFFFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
        slot = mix & (dim - 1)
        sign = 1.0 if (mix & 0x80000000) != 0 else -1.0
        out_vec[slot] += sign * weight
        h1 = ((h1 << 7) | (h1 >> 25)) & 0xFFFFFFFF


def build_sharded_edge_index() -> dict[str, Any]:
    t0 = time.time()
    atoms_path = RAW_DIR / "atoms.jsonl"
    syns_path = RAW_DIR / "synonyms.jsonl"

    raw_atoms = [
        json.loads(line)
        for line in atoms_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n_docs = len(raw_atoms)
    synonym_graph = load_synonyms(syns_path)

    postings: dict[str, list[Any]] = defaultdict(list)
    doc_lengths: list[float] = []
    doc_tf_maps: list[dict[str, float]] = []
    doc_headers: list[list[Any]] = []
    entity_counts: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    roles: Counter[str] = Counter()

    if SHARDS_DIR.exists():
        shutil.rmtree(SHARDS_DIR)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    # Write 100-atom shards
    n_shards = (n_docs + SHARD_SIZE - 1) // SHARD_SIZE
    for s_idx in range(n_shards):
        start = s_idx * SHARD_SIZE
        end = min(n_docs, start + SHARD_SIZE)
        shard_atoms = []
        for doc_id in range(start, end):
            a = raw_atoms[doc_id]
            shard_atoms.append(
                {
                    "doc_id": doc_id,
                    "topic": a.get("topic", "未分类"),
                    "entities": a.get("entities", []),
                    "intent": a.get("intent", "explain"),
                    "role": a.get("role", "core"),
                    "queries": a.get("queries", [])[:6],
                    "content": a.get("content", ""),
                    "followups": a.get("followups", [])[:3],
                    "quality": round(float(a.get("quality", 0.9)), 2),
                }
            )
        (SHARDS_DIR / f"s{s_idx}.json").write_text(
            json.dumps(shard_atoms, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    # Build lean high-signal inverted index (queries + entities + topic, bigrams + ASCII)
    entity_tokens: set[str] = set()
    for doc_id, atom in enumerate(raw_atoms):
        topic = str(atom.get("topic", "未分类"))
        domains[topic.split("/")[0]] += 1
        role = str(atom.get("role", "core"))
        roles[role] += 1
        intent = str(atom.get("intent", "explain"))
        quality = round(float(atom.get("quality", 0.9)), 2)

        ents = [str(e).strip() for e in atom.get("entities", []) if str(e).strip()]
        for e in ents:
            if len(e) >= 2 and e not in GENERIC_NON_ENTITIES:
                entity_counts[e] += 1
            for tok in tokenize(e):
                if len(tok) >= 2:
                    entity_tokens.add(tok)

        # Compact doc header array: [topic, intent, role, entities_lower, quality]
        doc_headers.append([topic, intent, role, [e.lower() for e in ents], quality])

        tf_map: dict[str, float] = defaultdict(float)

        def add_strong_tokens(txt: str, w: float) -> None:
            for tok in tokenize(txt):
                # Keep ASCII words & CJK bigrams (drop noisy single CJK chars to keep core.json < 2MB)
                if len(tok) == 1 and ord(tok[0]) >= 0x4E00:
                    continue
                tf_map[tok] += w

        for q in atom.get("queries", []):
            add_strong_tokens(str(q), 3.5)
        for ent in ents:
            add_strong_tokens(ent, 3.2)
        add_strong_tokens(topic, 2.2)

        dl = sum(tf_map.values())
        doc_lengths.append(round(dl, 1))
        doc_tf_maps.append(tf_map)

        for tok, wtf in tf_map.items():
            postings[tok].append(doc_id)
            postings[tok].append(round(wtf, 1))

    avg_doc_len = sum(doc_lengths) / max(1, n_docs)

    # Keep high-signal terms (df >= 3 or entity/ASCII) with flat postings [idf, doc0, wtf0, ...]
    # Flat arrays eliminate 25k nested array allocations -> 2x faster V8 JSON.parse!
    vocab: dict[str, list[Any]] = {}
    for term, plist in postings.items():
        df = len(plist) // 2
        if df >= 3 or term in entity_tokens or (term.isascii() and df >= 2):
            idf = max(0.05, math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))
            pairs = [(plist[i], plist[i + 1]) for i in range(0, len(plist), 2)]
            if df > 48:
                pairs.sort(key=lambda x: x[1], reverse=True)
                pairs = pairs[:48]
            flat: list[Any] = [round(idf, 2)]
            for did, wtf in pairs:
                flat.append(did)
                flat.append(int(round(wtf)))
            vocab[term] = flat

    # Compact int8 32-dim atom vectors encoded as single base64 blob (~112 KB)
    all_vec_bytes = bytearray(n_docs * EDGE_VEC_DIM)
    for doc_id, tf_map in enumerate(doc_tf_maps):
        vec = [0.0] * EDGE_VEC_DIM
        for tok, wtf in tf_map.items():
            v_entry = vocab.get(tok)
            if not v_entry:
                continue
            hash_token_into_vec(tok, math.log1p(wtf) * v_entry[0], vec, EDGE_VEC_DIM)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        base = doc_id * EDGE_VEC_DIM
        for d in range(EDGE_VEC_DIM):
            q = max(-127, min(127, int(round((vec[d] / norm) * 127.0))))
            all_vec_bytes[base + d] = q & 0xFF
    atom_vecs_b64 = base64.b64encode(bytes(all_vec_bytes)).decode("ascii")

    # Compact synonyms: keep edges whose target has at least one term in vocab, top 2,500 keys
    syn_items: list[tuple[int, str, list[list[Any]]]] = []
    for k, edges in synonym_graph.items():
        if len(k) < 2:
            continue
        good_edges = []
        for e in edges[:4]:
            tgt = e["target"]
            if any(t in vocab for t in tokenize(tgt) if len(t) >= 2):
                good_edges.append([tgt, round(float(e["weight"]), 2), e["kind"]])
        if good_edges:
            # Prioritize high-weight colloquial/bilingual bridges
            score = int(max(x[1] for x in good_edges) * 100) + len(good_edges) * 5
            syn_items.append((score, k, good_edges))
    syn_items.sort(key=lambda x: x[0], reverse=True)
    syn_compact = [[k, edges] for _, k, edges in syn_items[:2800]]

    # Top known entities (clean, non-generic, sorted longest first)
    known_entities = sorted(
        [e for e, c in entity_counts.items() if c >= 1 and len(e) >= 2],
        key=lambda s: (-len(s), -entity_counts[s]),
    )[:1800]

    meta = {
        "version": "2.0.0",
        "engine": "NullLLM Cloudflare Edge Sharded Zero-Neural Engine",
        "atom_count": n_docs,
        "shard_size": SHARD_SIZE,
        "shard_count": n_shards,
        "vocab_size": len(vocab),
        "vec_dim": EDGE_VEC_DIM,
        "synonym_terms": len(syn_compact),
        "avg_doc_len": round(avg_doc_len, 2),
        "domains": dict(domains.most_common()),
        "roles": dict(roles.most_common()),
        "build_seconds": round(time.time() - t0, 3),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    core = {
        "meta": meta,
        "vec_dim": EDGE_VEC_DIM,
        "shard_size": SHARD_SIZE,
        "doc_lengths": doc_lengths,
        "doc_headers": doc_headers,
        "vocab": vocab,
        "synonyms": syn_compact,
        "known_entities": known_entities,
        "atom_vecs_b64": atom_vecs_b64,
    }

    core_path = EDGE_DIR / "core.json"
    raw_core = json.dumps(core, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    core["meta"]["index_bytes"] = len(raw_core) + sum(p.stat().st_size for p in SHARDS_DIR.iterdir())
    raw_core = json.dumps(core, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    core_path.write_bytes(raw_core)

    summary = {
        "core_mb": round(len(raw_core) / (1024 * 1024), 2),
        "shards": n_shards,
        "avg_shard_kb": round(
            sum(p.stat().st_size for p in SHARDS_DIR.iterdir()) / max(1, n_shards) / 1024, 1
        ),
        "atoms": n_docs,
        "vocab_size": len(vocab),
        "synonym_terms": len(syn_compact),
        "known_entities": len(known_entities),
    }
    print(f"[BuildShardedEdge] Ready: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


if __name__ == "__main__":
    build_sharded_edge_index()
