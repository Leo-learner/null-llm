"""Compile raw JSONL atoms & synonyms into mmap-ready binary index shards for Rust.

Zero neural networks used here:
  1. Unified bilingual tokenizer (ASCII words + CJK unigrams & bigrams)
  2. Field-weighted BM25 inverted index (`bm25_vocab.bin`, `bm25_postings.bin`, `doc_lengths.bin`)
  3. Zero-neural Static Token Embeddings via PPMI + Deterministic Random Projection +
     Subspace Power Iteration (`token_vecs.bin`, `atom_vecs.bin`)
  4. Bidirectional Synonym & Concept Expansion Graph (`synonyms.json`)
  5. Offset-indexed zero-copy Atom binary store (`atoms.bin`, `atoms_offsets.bin`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
INDEX_DIR = ROOT_DIR / "data" / "index"

VEC_DIM = 64

STOP_CHARS = set("的了是在我有和就不人也都一个上也很到说要去你会着没有看好好吧呢啊呀吗哦嘛哈嗯啦么之与及或被把给让从向对为以于")
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and",
    "in", "that", "it", "for", "on", "with", "as", "at", "by", "this", "from",
    "or", "but", "not", "you", "your", "i", "me", "my", "we", "they", "do", "does",
}


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


def tokenize(text: str) -> list[str]:
    """Unified bilingual tokenizer (mirrored identically in Rust runtime)."""
    text = text.lower()
    tokens: list[str] = []
    ascii_buf: list[str] = []
    cjk_buf: list[str] = []

    def flush_ascii() -> None:
        if not ascii_buf:
            return
        w = "".join(ascii_buf).strip("._+-")
        ascii_buf.clear()
        if w and w not in STOP_WORDS and (len(w) > 1 or w.isdigit()):
            tokens.append(w)

    def flush_cjk() -> None:
        if not cjk_buf:
            return
        n = len(cjk_buf)
        # Emit bigrams first (high precision for Chinese phrases)
        for i in range(n - 1):
            tokens.append(cjk_buf[i] + cjk_buf[i + 1])
        # Emit non-stop unigrams (recall safety net)
        for ch in cjk_buf:
            if ch not in STOP_CHARS:
                tokens.append(ch)
        cjk_buf.clear()

    for ch in text:
        if is_cjk(ch):
            flush_ascii()
            cjk_buf.append(ch)
        elif ch.isascii() and (ch.isalnum() or ch in "+#._-"):
            flush_cjk()
            ascii_buf.append(ch)
        else:
            flush_ascii()
            flush_cjk()

    flush_ascii()
    flush_cjk()
    return tokens


def deterministic_unit_vec(seed_str: str, dim: int = VEC_DIM) -> list[float]:
    """Deterministic Gaussian-like unit vector from SHA-256 (zero external deps)."""
    vals: list[float] = []
    block = 0
    while len(vals) < dim:
        digest = hashlib.sha256(f"{seed_str}#{block}".encode("utf-8")).digest()
        for i in range(0, len(digest), 2):
            if len(vals) >= dim:
                break
            u = int.from_bytes(digest[i : i + 2], "little") / 65535.0
            vals.append(u * 2.0 - 1.0)
        block += 1
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


def normalize_vec(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm < 1e-9:
        return [0.0] * len(vec)
    inv = 1.0 / norm
    return [v * inv for v in vec]


def build_static_embeddings(
    doc_weighted_tfs: list[dict[str, float]],
    idf_map: dict[str, float],
    synonym_graph: dict[str, list[dict[str, Any]]],
    dim: int = VEC_DIM,
) -> tuple[dict[str, list[float]], list[list[float]]]:
    """Compute zero-neural static token embeddings via Iterative Random-Indexing + PPMI Smoothing.

    Why this works so well:
      - Round 0: Assign each document + each synonym cluster a deterministic random basis vector.
      - Round 1: Each token vector = IDF-weighted sum of documents & synonym clusters it appears in.
      - Round 2: Each document vector = TF*IDF-weighted sum of its token vectors (L2-normalized).
      - Round 3: Propagate synonym edges & refine token vectors once more so co-occurring
        and synonymous terms converge tightly in cosine space — 100% linear algebra, 0 neural nets!
    """
    n_docs = len(doc_weighted_tfs)
    # Round 0: document random signatures
    doc_vecs: list[list[float]] = [
        deterministic_unit_vec(f"doc:{i}", dim) for i in range(n_docs)
    ]

    # Build inverted map for fast matrix-vector propagation
    term_postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for doc_id, tf_map in enumerate(doc_weighted_tfs):
        for term, wtf in tf_map.items():
            term_postings[term].append((doc_id, wtf))

    # Round 1: token vectors = sum over co-occurring docs (PPMI-like log-weighted)
    token_vecs: dict[str, list[float]] = {}
    for term, postings in term_postings.items():
        acc = [0.0] * dim
        for doc_id, wtf in postings:
            w = math.log1p(wtf)
            dv = doc_vecs[doc_id]
            for d in range(dim):
                acc[d] += w * dv[d]
        token_vecs[term] = normalize_vec(acc)

    # Inject synonym-graph semantic bridges directly into token space
    # (so colloquial words like "睡不着" and canonical "失眠" align tightly!)
    for _ in range(2):
        # Smooth token vectors across synonym edges
        updated_tokens: dict[str, list[float]] = {}
        for term, vec in token_vecs.items():
            edges = synonym_graph.get(term)
            if not edges:
                updated_tokens[term] = vec
                continue
            acc = [v * 1.0 for v in vec]
            for edge in edges:
                target = edge["target"]
                w = float(edge["weight"]) * 0.85
                for t_tok in tokenize(target):
                    tv = token_vecs.get(t_tok)
                    if tv is not None:
                        for d in range(dim):
                            acc[d] += w * tv[d]
            updated_tokens[term] = normalize_vec(acc)
        token_vecs = updated_tokens

        # Recompute document centroid vectors from token vectors (weighted by log(1+tf) * idf)
        new_doc_vecs: list[list[float]] = []
        for tf_map in doc_weighted_tfs:
            acc = [0.0] * dim
            for term, wtf in tf_map.items():
                tv = token_vecs.get(term)
                if tv is None:
                    continue
                w = math.log1p(wtf) * idf_map.get(term, 1.0)
                for d in range(dim):
                    acc[d] += w * tv[d]
            new_doc_vecs.append(normalize_vec(acc))
        doc_vecs = new_doc_vecs

        # Refine token vectors from smoothed document centroids (2-hop latent semantics!)
        refined_tokens: dict[str, list[float]] = {}
        for term, postings in term_postings.items():
            prev = token_vecs[term]
            acc = [v * 0.35 for v in prev]
            for doc_id, wtf in postings:
                w = math.log1p(wtf)
                dv = doc_vecs[doc_id]
                for d in range(dim):
                    acc[d] += w * dv[d]
            refined_tokens[term] = normalize_vec(acc)
        token_vecs = refined_tokens

    # Final pass: exact document vectors aligned to final token_vecs
    final_doc_vecs: list[list[float]] = []
    for tf_map in doc_weighted_tfs:
        acc = [0.0] * dim
        for term, wtf in tf_map.items():
            tv = token_vecs.get(term)
            if tv is None:
                continue
            w = math.log1p(wtf) * idf_map.get(term, 1.0)
            for d in range(dim):
                acc[d] += w * tv[d]
        final_doc_vecs.append(normalize_vec(acc))

    return token_vecs, final_doc_vecs


def load_synonyms(syn_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load and build bidirectional synonym/concept expansion graph."""
    graph: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    # Built-in universal Chinese/English conversational bridges
    builtin = [
        ("区别", ["对比", "差异", "不同", "vs", "哪个好"], 0.82, "synonym"),
        ("对比", ["区别", "差异", "怎么选", "优缺点"], 0.82, "synonym"),
        ("怎么选", ["对比", "区别", "推荐", "哪个好"], 0.80, "colloquial"),
        ("难学", ["学习曲线", "门槛", "入门", "上手", "劝退"], 0.80, "colloquial"),
        ("怎么办", ["方法", "步骤", "解决", "如何", "改善"], 0.80, "colloquial"),
        ("为什么", ["原理", "原因", "机制", "怎么回事"], 0.78, "synonym"),
        ("例子", ["举例", "案例", "类比", "示范", "example"], 0.84, "synonym"),
        ("坑", ["误区", "注意事项", "陷阱", "避坑", "缺点"], 0.82, "colloquial"),
        ("睡不着", ["失眠", "入睡困难", "熬夜", "睡眠"], 0.88, "colloquial"),
        ("减肥", ["减脂", "瘦身", "热量缺口", "运动"], 0.88, "synonym"),
        ("撸铁", ["力量训练", "健身", "增肌", "无氧"], 0.86, "colloquial"),
        ("拖延", ["拖延症", "不想干活", "摆烂", "专注力"], 0.84, "colloquial"),
        ("你好", ["hi", "hello", "早安", "在吗", "打招呼"], 0.85, "bilingual"),
        ("你是谁", ["自我介绍", "nullllm", "介绍一下你自己", "纯数据"], 0.85, "synonym"),
        ("好累", ["压力", "焦虑", "疲惫", "崩溃", "情绪"], 0.84, "colloquial"),
    ]
    for term, exps, w, kind in builtin:
        t_low = term.lower()
        for e in exps:
            e_low = e.lower()
            if e_low != t_low:
                graph[t_low][e_low] = {"target": e_low, "weight": w, "kind": kind}
                if t_low not in graph[e_low]:
                    graph[e_low][t_low] = {"target": t_low, "weight": round(w * 0.68, 3), "kind": kind}

    if syn_path.exists():
        for line in syn_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            term = str(obj.get("term", "")).strip().lower()
            weight = float(obj.get("weight", 0.75))
            kind = str(obj.get("kind", "synonym"))
            if not term:
                continue
            for exp in obj.get("expansions", []):
                e = str(exp).strip().lower()
                if not e or e == term:
                    continue
                prev = graph[term].get(e)
                if prev is None or weight > prev["weight"]:
                    graph[term][e] = {"target": e, "weight": round(weight, 3), "kind": kind}
                # Reverse bridge (except hypernyms which are narrower -> broader)
                if kind != "hypernym":
                    rev_w = round(weight * 0.65, 3)
                    prev_rev = graph[e].get(term)
                    if prev_rev is None or rev_w > prev_rev["weight"]:
                        graph[e][term] = {"target": term, "weight": rev_w, "kind": kind}

    return {k: list(v.values()) for k, v in graph.items()}


def compile_index(raw_dir: Path = RAW_DIR, out_dir: Path = INDEX_DIR) -> dict[str, Any]:
    t0 = time.time()
    atoms_path = raw_dir / "atoms.jsonl"
    synonyms_path = raw_dir / "synonyms.jsonl"

    if not atoms_path.exists():
        raise FileNotFoundError(f"No atoms.jsonl found at {atoms_path}. Run synthesize.py first.")

    atoms: list[dict[str, Any]] = []
    for line in atoms_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if obj.get("content") and obj.get("queries"):
                atoms.append(obj)
        except json.JSONDecodeError:
            continue

    if not atoms:
        raise ValueError("atoms.jsonl contains 0 valid atoms.")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_docs = len(atoms)
    print(f"[BuildIndex] Compiling {n_docs} atoms into {out_dir}...", flush=True)

    # 1. Write atoms.bin + atoms_offsets.bin (zero-copy mmap store)
    atoms_bin_path = out_dir / "atoms.bin"
    offsets_bin_path = out_dir / "atoms_offsets.bin"
    domain_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()

    with atoms_bin_path.open("wb") as abf, offsets_bin_path.open("wb") as obf:
        offset = 0
        for idx, atom in enumerate(atoms):
            atom["doc_id"] = idx
            topic = str(atom.get("topic", "未分类"))
            domain = topic.split("/")[0]
            domain_counts[domain] += 1
            role_counts[str(atom.get("role", "core"))] += 1

            raw_bytes = json.dumps(atom, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            abf.write(raw_bytes)
            obf.write(struct.pack("<QI", offset, len(raw_bytes)))
            offset += len(raw_bytes)

    # 2. Field-weighted tokenization & BM25 statistics
    # Field weights: queries (3.5) > entities (3.2) > topic (2.2) > content (1.0)
    doc_weighted_tfs: list[dict[str, float]] = []
    doc_lengths: list[float] = []
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for doc_id, atom in enumerate(atoms):
        tf_map: dict[str, float] = defaultdict(float)

        for q in atom.get("queries", []):
            for tok in tokenize(str(q)):
                tf_map[tok] += 3.5

        for ent in atom.get("entities", []):
            for tok in tokenize(str(ent)):
                tf_map[tok] += 3.2

        for rel in atom.get("related_entities", []):
            for tok in tokenize(str(rel)):
                tf_map[tok] += 1.4

        for tok in tokenize(str(atom.get("topic", ""))):
            tf_map[tok] += 2.2

        for tok in tokenize(str(atom.get("content", ""))):
            tf_map[tok] += 1.0

        doc_len = sum(tf_map.values())
        doc_lengths.append(doc_len)
        doc_weighted_tfs.append(dict(tf_map))

        for tok, wtf in tf_map.items():
            postings[tok].append((doc_id, wtf))

    avg_doc_len = sum(doc_lengths) / max(1, n_docs)

    # Compute BM25 IDF
    idf_map: dict[str, float] = {}
    for term, plist in postings.items():
        df = len(plist)
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        idf_map[term] = max(0.05, idf)

    # Write doc_lengths.bin
    with (out_dir / "doc_lengths.bin").open("wb") as dlf:
        dlf.write(struct.pack("<I", n_docs))
        for dl in doc_lengths:
            dlf.write(struct.pack("<f", dl))

    # Write bm25_postings.bin + bm25_vocab.bin
    sorted_terms = sorted(postings.keys())
    with (out_dir / "bm25_postings.bin").open("wb") as pf, (out_dir / "bm25_vocab.bin").open("wb") as vf:
        vf.write(struct.pack("<I", len(sorted_terms)))
        p_offset = 0
        for term in sorted_terms:
            plist = postings[term]
            for doc_id, wtf in plist:
                pf.write(struct.pack("<If", doc_id, wtf))
            term_bytes = term.encode("utf-8")
            vf.write(struct.pack("<H", len(term_bytes)))
            vf.write(term_bytes)
            vf.write(struct.pack("<fQI", idf_map[term], p_offset, len(plist)))
            p_offset += len(plist) * 8  # 8 bytes per (u32, f32)

    # 3. Synonym & Concept Expansion Graph
    synonym_graph = load_synonyms(synonyms_path)
    (out_dir / "synonyms.json").write_text(
        json.dumps(synonym_graph, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 4. Zero-Neural Static Token Embeddings (PPMI + Random-Indexing + Synonym Smoothing)
    token_vecs, atom_vecs = build_static_embeddings(
        doc_weighted_tfs=doc_weighted_tfs,
        idf_map=idf_map,
        synonym_graph=synonym_graph,
        dim=VEC_DIM,
    )

    with (out_dir / "token_vecs.bin").open("wb") as tvf:
        tvf.write(struct.pack("<II", VEC_DIM, len(token_vecs)))
        vec_fmt = f"<{VEC_DIM}f"
        for term, vec in token_vecs.items():
            tb = term.encode("utf-8")
            tvf.write(struct.pack("<H", len(tb)))
            tvf.write(tb)
            tvf.write(struct.pack(vec_fmt, *vec))

    with (out_dir / "atom_vecs.bin").open("wb") as avf:
        avf.write(struct.pack("<II", VEC_DIM, len(atom_vecs)))
        vec_fmt = f"<{VEC_DIM}f"
        for vec in atom_vecs:
            avf.write(struct.pack(vec_fmt, *vec))

    # 5. Collect index byte sizes & write meta.json
    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file() and p.name != "meta.json")
    meta = {
        "version": "1.0.0",
        "engine": "NullLLM Zero-Neural mmap Index",
        "atom_count": n_docs,
        "vocab_size": len(sorted_terms),
        "vec_dim": VEC_DIM,
        "synonym_terms": len(synonym_graph),
        "avg_doc_len": round(avg_doc_len, 4),
        "index_bytes": total_bytes,
        "domains": dict(domain_counts.most_common()),
        "roles": dict(role_counts.most_common()),
        "build_seconds": round(time.time() - t0, 3),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[BuildIndex] Compiled successfully: {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile NullLLM mmap binary index.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args()
    compile_index(raw_dir=args.raw_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
