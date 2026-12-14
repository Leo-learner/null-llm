"""Core data schema and validation for NullLLM atomic knowledge & dialogue corpus."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

VALID_INTENTS = {
    "explain",      # 概念解释 / 是什么
    "howto",        # 操作步骤 / 怎么做
    "compare",      # 对比分析 / A和B区别 / 怎么选
    "advice",       # 建议决策 / 推荐 / 值不值得
    "example",      # 举例说明 / 案例 / 代码示例
    "troubleshoot", # 问题排查 / 解决痛点
    "opinion",      # 观点探讨 / 深度思考
    "chitchat",     # 日常闲聊 / 打招呼 / 情绪陪伴 / 身份回应
}

VALID_ROLES = {
    "hook",      # 一句话直击核心结论 / TL;DR
    "core",      # 核心原理解释 / 主体论点
    "steps",     # 结构化实操步骤 / 清单
    "compare",   # 多维度横向对比
    "example",   # 生动例子 / 类比 / 代码片段
    "caveat",    # 常见误区 / 注意事项 / 适用边界
    "chitchat",  # 自然对话回复
}

VALID_LANGS = {"zh", "en", "bi"}


@dataclass
class Atom:
    """An atomic composable knowledge or dialogue block."""

    id: int
    topic: str
    entities: list[str]
    intent: str
    role: str
    queries: list[str]
    content: str
    followups: list[str] = field(default_factory=list)
    related_entities: list[str] = field(default_factory=list)
    lang: str = "zh"
    quality: float = 0.9
    source_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_raw(cls, raw: dict[str, Any], atom_id: int, source_model: str = "") -> "Atom | None":
        if not isinstance(raw, dict):
            return None
        topic = str(raw.get("topic", "")).strip()
        content = str(raw.get("content", "")).strip()
        if not topic or not content or len(content) < 8:
            return None

        intent = str(raw.get("intent", "explain")).strip().lower()
        if intent not in VALID_INTENTS:
            intent = "explain"

        role = str(raw.get("role", "core")).strip().lower()
        if role not in VALID_ROLES:
            role = "chitchat" if intent == "chitchat" else "core"

        lang = str(raw.get("lang", "zh")).strip().lower()
        if lang not in VALID_LANGS:
            lang = "zh"

        def clean_list(val: Any) -> list[str]:
            if not isinstance(val, list):
                return []
            seen: set[str] = set()
            out: list[str] = []
            for item in val:
                s = str(item).strip()
                if s and s.lower() not in seen:
                    seen.add(s.lower())
                    out.append(s)
            return out

        queries = clean_list(raw.get("queries", []))
        if not queries:
            return None
        entities = clean_list(raw.get("entities", []))
        followups = clean_list(raw.get("followups", []))[:4]
        related_entities = clean_list(raw.get("related_entities", []))[:8]

        try:
            quality = float(raw.get("quality", 0.9))
            quality = max(0.1, min(1.0, quality))
        except (TypeError, ValueError):
            quality = 0.9

        return cls(
            id=atom_id,
            topic=topic,
            entities=entities,
            intent=intent,
            role=role,
            queries=queries,
            content=content,
            followups=followups,
            related_entities=related_entities,
            lang=lang,
            quality=quality,
            source_model=source_model or str(raw.get("source_model", "")),
        )


@dataclass
class SynonymEdge:
    """Weighted synonym or concept-expansion edge."""

    term: str
    expansions: list[str]
    weight: float = 0.72
    kind: str = "synonym"  # "synonym" | "colloquial" | "hypernym" | "bilingual"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
