"""Self-evolving data flywheel: synthesize new atoms for runtime-logged knowledge gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from opencode_client import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    OpenCodeClient,
)
from schema import Atom, SynonymEdge
from synthesize import (
    ATOMS_PATH,
    SYNONYMS_PATH,
    load_existing_hashes,
    load_progress,
    save_progress,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
GAPS_PATH = ROOT_DIR / "data" / "gaps.jsonl"
GAPS_ARCHIVE_PATH = ROOT_DIR / "data" / "gaps_filled.jsonl"


def build_gap_prompt(queries: list[str]) -> str:
    q_list = "\n".join(f"- {q}" for q in queries)
    return f"""你是 NullLLM 的离线知识补全引擎。用户在真实对话中提出了以下现有静态知识库未覆盖的问题：
{q_list}

请针对这些问题（如果属于相近主题可合并，否则分别覆盖），生成高密度、可拼装的结构化原子知识块（atoms）和同义词映射（synonyms），确保下次用户用类似或追问的方式提问时能获得接近顶级生成式 AI 的回答体验。

要求：
1. 为每个核心问题生成 3~5 条互补的 atom（如 `hook` + `core` + `steps`/`example` + `caveat`）。
2. 每条 atom 包含 6~8 个自然多样的中英文 `queries` 问法变体。
3. 附带 6~10 条关键 `synonyms` 映射。
4. 严格只输出合法 JSON 对象，格式与标准 schema 完全一致：
{{"atoms": [...], "synonyms": [...]}}
不要任何 Markdown 代码块或额外解释。"""


def fill_gaps(
    client: OpenCodeClient,
    max_queries: int = 12,
) -> dict[str, int]:
    if not GAPS_PATH.exists():
        print("[FillGaps] No gaps.jsonl found yet. Nothing to fill.", flush=True)
        return {"processed_queries": 0, "added_atoms": 0}

    lines = [ln.strip() for ln in GAPS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        print("[FillGaps] gaps.jsonl is empty.", flush=True)
        return {"processed_queries": 0, "added_atoms": 0}

    unique_queries: list[str] = []
    seen_q: set[str] = set()
    kept_entries: list[str] = []
    processed_entries: list[str] = []

    for ln in lines:
        try:
            obj = json.loads(ln)
            q = str(obj.get("query", "")).strip()
        except Exception:
            continue
        if not q:
            continue
        norm = q.lower()
        if norm in seen_q:
            processed_entries.append(ln)
            continue
        if len(unique_queries) < max_queries:
            seen_q.add(norm)
            unique_queries.append(q)
            processed_entries.append(ln)
        else:
            kept_entries.append(ln)

    if not unique_queries:
        return {"processed_queries": 0, "added_atoms": 0}

    print(f"[FillGaps] Synthesizing coverage for {len(unique_queries)} gap queries...", flush=True)
    added_atoms = 0
    progress = load_progress()
    seen_hashes = load_existing_hashes()

    # Batch in groups of 4 queries for rich coverage
    batch_size = 4
    for i in range(0, len(unique_queries), batch_size):
        batch = unique_queries[i : i + batch_size]
        prompt = build_gap_prompt(batch)
        try:
            payload, model_used = client.generate_json(prompt, retries=2)
        except Exception as exc:
            print(f"[FillGaps] Batch failed: {exc}", file=sys.stderr, flush=True)
            continue

        raw_atoms = payload.get("atoms", []) if isinstance(payload, dict) else []
        raw_syns = payload.get("synonyms", []) if isinstance(payload, dict) else []

        with ATOMS_PATH.open("a", encoding="utf-8") as af:
            for raw in raw_atoms:
                next_id = int(progress.get("next_atom_id", 1))
                atom = Atom.from_raw(raw, atom_id=next_id, source_model=model_used)
                if atom is None:
                    continue
                h = hashlib.md5(atom.content.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                af.write(json.dumps(atom.to_dict(), ensure_ascii=False) + "\n")
                progress["next_atom_id"] = next_id + 1
                added_atoms += 1

        with SYNONYMS_PATH.open("a", encoding="utf-8") as sf:
            for raw_s in raw_syns:
                if not isinstance(raw_s, dict):
                    continue
                term = str(raw_s.get("term", "")).strip()
                exps = [str(x).strip() for x in raw_s.get("expansions", []) if str(x).strip()]
                if not term or not exps:
                    continue
                edge = SynonymEdge(
                    term=term,
                    expansions=exps,
                    weight=float(raw_s.get("weight", 0.75)),
                    kind=str(raw_s.get("kind", "synonym")),
                )
                sf.write(json.dumps(edge.to_dict(), ensure_ascii=False) + "\n")

        save_progress(progress)
        print(f"[FillGaps] Covered batch {batch} -> +{len(raw_atoms)} raw atoms via {model_used}", flush=True)

    # Archive processed gaps and rewrite remaining queue
    with GAPS_ARCHIVE_PATH.open("a", encoding="utf-8") as arch:
        for ln in processed_entries:
            arch.write(ln + "\n")
    GAPS_PATH.write_text("\n".join(kept_entries) + ("\n" if kept_entries else ""), encoding="utf-8")

    print(
        f"[FillGaps] Done! Processed {len(unique_queries)} unique gap queries, added {added_atoms} atoms.",
        flush=True,
    )
    return {"processed_queries": len(unique_queries), "added_atoms": added_atoms}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill runtime-logged knowledge gaps via OpenCode.")
    parser.add_argument("--max-queries", type=int, default=12)
    parser.add_argument("--primary-model", type=str, default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--fallback-model", type=str, default=DEFAULT_FALLBACK_MODEL)
    args = parser.parse_args()

    client = OpenCodeClient(
        primary_model=args.primary_model,
        fallback_model=args.fallback_model,
    )
    fill_gaps(client, max_queries=args.max_queries)


if __name__ == "__main__":
    main()
