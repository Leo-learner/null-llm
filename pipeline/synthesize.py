"""Offline AI synthesis pipeline for NullLLM via OpenCode.

Generates structured atomic knowledge/dialogue blocks (`atoms.jsonl`) and
synonym/concept graph edges (`synonyms.jsonl`) with checkpointing, concurrency,
deduplication, and automatic failover from Muse Ember 1.1 Free to DeepSeek V4.1 Flash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from opencode_client import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    OpenCodeClient,
)
from schema import Atom, SynonymEdge
from taxonomy import SEED_TOPICS, TopicSeed

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
ATOMS_PATH = RAW_DIR / "atoms.jsonl"
SYNONYMS_PATH = RAW_DIR / "synonyms.jsonl"
PROGRESS_PATH = RAW_DIR / "progress.json"


def build_topic_prompt(seed: TopicSeed, atoms_per_topic: int = 8) -> str:
    if seed.kind == "chitchat":
        role_guide = (
            "生成以 `chitchat` 角色为主的原子对话块（也可包含少量 `hook`/`example`），"
            "每条回复要自然、温暖、像聪明有趣的真人聊天，不要使用刻板的客服腔或冗长列表。"
        )
    elif seed.kind == "compare":
        role_guide = (
            "必须均衡覆盖以下 role：`hook`（一句话结论）、`compare`（多维对比）、`core`（原理解释）、"
            "`steps`（上手/决策步骤）、`example`（生动类比或案例）、`caveat`（常见误区/选型陷阱）。"
        )
    else:
        role_guide = (
            "必须均衡覆盖以下 role：`hook`（一句话直击结论）、`core`（核心原理，可2条不同侧面）、"
            "`steps`（实操步骤）、`example`（生动例子或类比）、`caveat`（常见误区/边界条件）、"
            "以及 1 条针对常见追问或细分场景的原子块。"
        )

    return f"""你是 NullLLM（纯数据驱动、零推理大模型的类生成式对话引擎）的离线知识图谱合成专家。
请针对以下主题，生成高质量、高密度、可自由组合拼装的结构化原子数据块，以及同义词/口语映射表。

【主题信息】
- 领域：{seed.domain}
- 主题：{seed.topic}
- 核心实体：{", ".join(seed.entities)}
- 覆盖重点：{seed.focus}

【严格要求】
1. 生成正好 {atoms_per_topic} 条 `atoms`（原子知识/对话块）。
2. {role_guide}
3. 每条 atom 的 `queries` 必须包含 **6~10 个高度多样化的自然问法**，覆盖：
   - 书面问法、大白话口语问法、极简关键词问法、带情绪或场景的问法、以及 1~2 个对应英文问法（双语覆盖）。
4. 每条 atom 的 `content` 必须信息密度高、表达像顶级大模型一样流畅自然（100~280字为佳），且**既能独立成篇回答，又能与其他 role 的块无缝拼接**（不要写“如上所述”之类的硬依赖）。
5. 每条 atom 给出 2~3 个自然的 `followups`（用户下一步最可能追问的问题）。
6. 生成 8~14 条 `synonyms`（同义词/口语映射/中英映射/上位概念），把用户可能说的俗语、错别字、英文简称映射到标准核心词。

【输出格式】
严格只输出一个合法 JSON 对象（不要任何 Markdown 代码块标记、不要前后解释文字）：
{{
  "atoms": [
    {{
      "topic": "{seed.topic}",
      "entities": ["实体1", "实体2"],
      "intent": "explain | howto | compare | advice | example | troubleshoot | opinion | chitchat",
      "role": "hook | core | steps | compare | example | caveat | chitchat",
      "queries": ["自然问法1", "口语问法2", "关键词问法3", "english query 4", "..."],
      "content": "高质量、自然流畅的正文内容（可用简洁 Markdown 加粗或要点）",
      "followups": ["自然追问建议1", "自然追问建议2"],
      "related_entities": ["相关实体1", "相关实体2"],
      "lang": "zh",
      "quality": 0.95
    }}
  ],
  "synonyms": [
    {{
      "term": "口语词或别名",
      "expansions": ["标准词1", "标准词2"],
      "weight": 0.78,
      "kind": "colloquial | synonym | bilingual | hypernym"
    }}
  ]
}}"""


def load_progress() -> dict[str, Any]:
    if PROGRESS_PATH.exists():
        try:
            return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"completed_ids": [], "next_atom_id": 1}


def save_progress(progress: dict[str, Any]) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROGRESS_PATH)


def load_existing_hashes() -> set[str]:
    hashes: set[str] = set()
    if ATOMS_PATH.exists():
        for line in ATOMS_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                h = hashlib.md5(obj.get("content", "").strip().encode("utf-8")).hexdigest()
                hashes.add(h)
            except Exception:
                continue
    return hashes


def synthesize_seeds(
    seeds: list[TopicSeed],
    client: OpenCodeClient,
    workers: int = 4,
    atoms_per_topic: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    progress = load_progress()
    completed = set(progress.get("completed_ids", []))
    seen_hashes = load_existing_hashes()
    io_lock = threading.Lock()

    todo = [s for s in seeds if force or s.id not in completed]
    if not todo:
        print("All requested topics are already synthesized! Use --force to regenerate.", flush=True)
        return {"added_atoms": 0, "added_synonyms": 0, "completed_topics": len(completed)}

    print(
        f"[Synthesize] Starting {len(todo)}/{len(seeds)} topics "
        f"(workers={workers}, primary={client.primary_model}, fallback={client.fallback_model})",
        flush=True,
    )

    added_atoms = 0
    added_synonyms = 0
    failed_topics: list[str] = []
    t0 = time.time()

    def process_one(seed: TopicSeed) -> tuple[TopicSeed, list[dict[str, Any]], list[dict[str, Any]], str]:
        prompt = build_topic_prompt(seed, atoms_per_topic=atoms_per_topic)
        payload, model_used = client.generate_json(prompt, retries=2)
        if isinstance(payload, list):
            raw_atoms = payload
            raw_syns: list[dict[str, Any]] = []
        elif isinstance(payload, dict):
            raw_atoms = payload.get("atoms", [])
            raw_syns = payload.get("synonyms", [])
        else:
            raise ValueError(f"Unexpected payload type: {type(payload)}")
        return seed, raw_atoms, raw_syns, model_used

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(process_one, seed): seed for seed in todo}
        done_count = 0
        for fut in as_completed(future_map):
            seed = future_map[fut]
            done_count += 1
            try:
                _, raw_atoms, raw_syns, model_used = fut.result()
            except Exception as exc:
                failed_topics.append(seed.id)
                print(
                    f"[Synthesize] [{done_count}/{len(todo)}] FAILED {seed.id}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            with io_lock:
                topic_atoms_added = 0
                with ATOMS_PATH.open("a", encoding="utf-8") as af:
                    for raw in raw_atoms:
                        next_id = int(progress.get("next_atom_id", 1))
                        atom = Atom.from_raw(raw, atom_id=next_id, source_model=model_used)
                        if atom is None:
                            continue
                        content_hash = hashlib.md5(atom.content.encode("utf-8")).hexdigest()
                        if content_hash in seen_hashes:
                            continue
                        seen_hashes.add(content_hash)
                        af.write(json.dumps(atom.to_dict(), ensure_ascii=False) + "\n")
                        progress["next_atom_id"] = next_id + 1
                        topic_atoms_added += 1
                        added_atoms += 1

                topic_syns_added = 0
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
                        topic_syns_added += 1
                        added_synonyms += 1

                if topic_atoms_added > 0:
                    completed.add(seed.id)
                    progress["completed_ids"] = sorted(completed)
                    save_progress(progress)

                elapsed = time.time() - t0
                print(
                    f"[Synthesize] [{done_count}/{len(todo)}] {seed.id} -> "
                    f"+{topic_atoms_added} atoms, +{topic_syns_added} synonyms "
                    f"(model={model_used}, elapsed={elapsed:.1f}s)",
                    flush=True,
                )

    summary = {
        "added_atoms": added_atoms,
        "added_synonyms": added_synonyms,
        "failed_topics": failed_topics,
        "calls_by_model": client.stats.calls_by_model,
        "fallback_triggered": client.stats.fallback_triggered,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[Synthesize] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def expand_domain_topics(domain: str, count: int, client: OpenCodeClient) -> list[TopicSeed]:
    """Use OpenCode to recursively generate new subtopics for scaling the corpus."""
    prompt = f"""你是开放域知识图谱规划师。请为领域「{domain}」生成 {count} 个高价值、用户最常问的细分主题，用于离线构建纯数据问答库。
严格输出 JSON 数组，每个元素包含：
- id: 简短英文下划线ID（如 {domain[:4]}_subtopic_1）
- domain: "{domain}"
- topic: "{domain}/具体主题名"
- entities: 4~6个核心实体词列表
- focus: 一句话说明应覆盖的核心问题、对比与实操场景
- kind: "knowledge" 或 "compare" 或 "chitchat"
只输出合法 JSON 数组，不要 Markdown 标记。"""
    data, model_used = client.generate_json(prompt, retries=2)
    print(f"[Expand] Generated {len(data)} subtopics for '{domain}' via {model_used}", flush=True)
    seeds: list[TopicSeed] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        seeds.append(
            TopicSeed(
                id=str(item.get("id", f"exp_{int(time.time())}_{i}")).strip(),
                domain=str(item.get("domain", domain)).strip(),
                topic=str(item.get("topic", f"{domain}/主题{i}")).strip(),
                entities=tuple(str(x).strip() for x in item.get("entities", []) if str(x).strip()),
                focus=str(item.get("focus", "")).strip(),
                kind=str(item.get("kind", "knowledge")).strip(),
            )
        )
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize NullLLM atomic corpus via OpenCode.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent OpenCode calls")
    parser.add_argument("--atoms-per-topic", type=int, default=8, help="Atoms generated per topic")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of seed topics (0 = all)")
    parser.add_argument("--force", action="store_true", help="Regenerate already completed topics")
    parser.add_argument("--expand-domain", type=str, default="", help="Dynamically expand a domain into new subtopics")
    parser.add_argument("--expand-count", type=int, default=6, help="Number of expanded subtopics")
    parser.add_argument("--primary-model", type=str, default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--fallback-model", type=str, default=DEFAULT_FALLBACK_MODEL)
    args = parser.parse_args()

    client = OpenCodeClient(
        primary_model=args.primary_model,
        fallback_model=args.fallback_model,
    )

    if args.expand_domain:
        seeds = expand_domain_topics(args.expand_domain, args.expand_count, client)
    else:
        seeds = SEED_TOPICS[: args.limit] if args.limit > 0 else SEED_TOPICS

    synthesize_seeds(
        seeds=seeds,
        client=client,
        workers=args.workers,
        atoms_per_topic=args.atoms_per_topic,
        force=args.force,
    )


if __name__ == "__main__":
    main()
