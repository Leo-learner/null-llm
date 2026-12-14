"""Export a compact, edge-optimized index bundle for Cloudflare Workers deployment.

Produces `worker/public/edge-pack.json` + copies Web UI assets into `worker/public/`
so the entire Zero-Neural engine + Chat UI + X-Ray panel deploys as a single
Cloudflare Worker with Static Assets (< 1 ms edge retrieval, 0 GPU, 0 LLM).
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import struct
from pathlib import Path
from typing import Any

from build_index import INDEX_DIR, RAW_DIR, ROOT_DIR, VEC_DIM, compile_index, tokenize

WORKER_DIR = ROOT_DIR / "worker"
PUBLIC_DIR = WORKER_DIR / "public"
WEB_DIR = ROOT_DIR / "web"


def read_token_vecs(path: Path) -> tuple[int, dict[str, list[float]]]:
    data = path.read_bytes()
    dim, count = struct.unpack_from("<II", data, 0)
    off = 8
    vecs: dict[str, list[float]] = {}
    fmt = f"<{dim}f"
    vec_bytes = dim * 4
    for _ in range(count):
        (tlen,) = struct.unpack_from("<H", data, off)
        off += 2
        term = data[off : off + tlen].decode("utf-8")
        off += tlen
        vecs[term] = list(struct.unpack_from(fmt, data, off))
        off += vec_bytes
    return dim, vecs


def read_atom_vecs(path: Path) -> tuple[int, list[list[float]]]:
    data = path.read_bytes()
    dim, count = struct.unpack_from("<II", data, 0)
    off = 8
    fmt = f"<{dim}f"
    vec_bytes = dim * 4
    out: list[list[float]] = []
    for _ in range(count):
        out.append(list(struct.unpack_from(fmt, data, off)))
        off += vec_bytes
    return dim, out


def quantize_vec_b64(vec: list[float]) -> str:
    """Quantize L2-normalized float vector into base64-encoded signed int8 bytes."""
    raw = bytes(max(-127, min(127, int(round(v * 127.0)))) & 0xFF for v in vec)
    return base64.b64encode(raw).decode("ascii")


def export_edge() -> dict[str, Any]:
    if not (INDEX_DIR / "meta.json").exists():
        compile_index(RAW_DIR, INDEX_DIR)

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

    # Copy Web Chat UI static files into worker/public/
    for fname in ("index.html", "styles.css", "app.js"):
        shutil.copy2(WEB_DIR / fname, PUBLIC_DIR / fname)

    meta = json.loads((INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
    synonyms = json.loads((INDEX_DIR / "synonyms.json").read_text(encoding="utf-8"))

    # Load atoms from atoms.bin + atoms_offsets.bin
    atoms_bin = (INDEX_DIR / "atoms.bin").read_bytes()
    offsets_bin = (INDEX_DIR / "atoms_offsets.bin").read_bytes()
    n_docs = len(offsets_bin) // 12
    atoms: list[dict[str, Any]] = []
    for i in range(n_docs):
        off, length = struct.unpack_from("<QI", offsets_bin, i * 12)
        atoms.append(json.loads(atoms_bin[off : off + length].decode("utf-8")))

    # Load BM25 vocab + postings
    vocab_bin = (INDEX_DIR / "bm25_vocab.bin").read_bytes()
    postings_bin = (INDEX_DIR / "bm25_postings.bin").read_bytes()
    (vocab_count,) = struct.unpack_from("<I", vocab_bin, 0)
    v_off = 4
    vocab: dict[str, list[Any]] = {}
    for _ in range(vocab_count):
        (tlen,) = struct.unpack_from("<H", vocab_bin, v_off)
        v_off += 2
        term = vocab_bin[v_off : v_off + tlen].decode("utf-8")
        v_off += tlen
        idf, p_off, p_cnt = struct.unpack_from("<fQI", vocab_bin, v_off)
        v_off += 16
        # Compact flat posting pairs: [doc_id, round(wtf, 1), ...]
        plist: list[Any] = []
        for j in range(p_cnt):
            did, wtf = struct.unpack_from("<If", postings_bin, p_off + j * 8)
            plist.append(did)
            plist.append(round(wtf, 1))
        vocab[term] = [round(idf, 3), plist]

    # Load doc_lengths
    dl_bin = (INDEX_DIR / "doc_lengths.bin").read_bytes()
    (dl_n,) = struct.unpack_from("<I", dl_bin, 0)
    doc_lengths = [round(struct.unpack_from("<f", dl_bin, 4 + i * 4)[0], 2) for i in range(dl_n)]

    # Load static embeddings & quantize to int8 (4x smaller, <0.5% cosine delta)
    dim, raw_token_vecs = read_token_vecs(INDEX_DIR / "token_vecs.bin")
    _, raw_atom_vecs = read_atom_vecs(INDEX_DIR / "atom_vecs.bin")

    # Keep static vectors for high-signal tokens (df >= 2 or appearing in queries/entities/synonyms)
    priority_terms: set[str] = set()
    for sk in synonyms.keys():
        for tok in tokenize(sk):
            priority_terms.add(tok)
    for a in atoms:
        for ent in a.get("entities", []):
            for tok in tokenize(str(ent)):
                priority_terms.add(tok)
        for q in a.get("queries", []):
            for tok in tokenize(str(q)):
                priority_terms.add(tok)

    token_vecs_b64: dict[str, str] = {}
    for term, vec in raw_token_vecs.items():
        entry = vocab.get(term)
        df = len(entry[1]) // 2 if entry else 0
        if df >= 2 or term in priority_terms:
            token_vecs_b64[term] = quantize_vec_b64(vec)

    atom_vecs_b64 = [quantize_vec_b64(v) for v in raw_atom_vecs]

    pack = {
        "meta": meta,
        "vec_dim": dim,
        "doc_lengths": doc_lengths,
        "atoms": atoms,
        "vocab": vocab,
        "synonyms": synonyms,
        "token_vecs_b64": token_vecs_b64,
        "atom_vecs_b64": atom_vecs_b64,
    }

    pack_path = PUBLIC_DIR / "edge-pack.json"
    raw_json = json.dumps(pack, ensure_ascii=False, separators=(",", ":"))
    pack_path.write_text(raw_json, encoding="utf-8")

    summary = {
        "pack_path": str(pack_path),
        "pack_bytes": len(raw_json.encode("utf-8")),
        "atoms": len(atoms),
        "vocab_terms": len(vocab),
        "quantized_token_vecs": len(token_vecs_b64),
        "vec_dim": dim,
    }
    print(f"[ExportEdge] Ready: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


if __name__ == "__main__":
    export_edge()
