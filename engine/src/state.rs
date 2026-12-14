//! Multi-turn conversation state stack, coreference rewriter, intent detector,
//! and compound-query decomposer — 100% deterministic, zero neural nets.

use crate::index::NullIndex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConversationState {
    pub active_topic: String,
    pub entity_stack: Vec<String>,
    pub last_intent: String,
    pub turn_count: usize,
    pub shown_doc_ids: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryAnalysis {
    pub original_query: String,
    pub rewritten_query: String,
    pub sub_queries: Vec<String>,
    pub detected_intent: String,
    pub detected_entities: Vec<String>,
    pub coreference_resolved: bool,
    pub resolution_note: String,
    pub tone: String, // "concise" | "detailed" | "casual" | "standard"
}

/// Reconstruct lightweight conversation state from OpenAI-style `messages` history
/// (plus optional persistent session state).
pub fn build_state_from_history(
    history: &[ChatMessage],
    prior_state: Option<&ConversationState>,
    index: &NullIndex,
) -> ConversationState {
    let mut state = prior_state.cloned().unwrap_or_default();

    // Scan history excluding the latest user message to refresh entity stack
    let hist_len = history.len();
    let scan_end = hist_len.saturating_sub(1);
    let mut turn_entities: Vec<String> = Vec::new();
    let mut user_turns = 0usize;

    for msg in &history[..scan_end] {
        if msg.role == "user" {
            user_turns += 1;
            let ents = index.extract_entities(&msg.content);
            if !ents.is_empty() {
                // Keep most recent turn's entities in order at the front!
                turn_entities = ents;
            }
            let intent = detect_intent(&msg.content);
            if intent != "chitchat" {
                state.last_intent = intent;
            }
        } else if msg.role == "assistant" && turn_entities.is_empty() {
            let ents = index.extract_entities(&msg.content);
            if !ents.is_empty() {
                turn_entities = ents;
            }
        }
    }

    if !turn_entities.is_empty() {
        // Merge: newest entities first (preserving their left-to-right order for "第一个/第二个")
        let mut merged = turn_entities;
        for old in &state.entity_stack {
            if !merged.iter().any(|x| x.eq_ignore_ascii_case(old)) {
                merged.push(old.clone());
            }
        }
        merged.truncate(8);
        state.entity_stack = merged;
    }

    state.turn_count = user_turns + 1;
    state
}

/// Detect user's primary conversational intent using curated linguistic rules.
pub fn detect_intent(query: &str) -> String {
    let q = query.trim().to_lowercase();

    // 1. Chitchat / greeting / persona / emotional check
    let chitchat_exact = [
        "你好", "您好", "嗨", "哈喽", "早安", "早上好", "晚安", "在吗", "hi", "hello", "hey",
        "谢谢", "感谢", "多谢", "thanks", "thank you", "再见", "拜拜", "bye",
    ];
    if chitchat_exact.iter().any(|&p| q == p || (q.chars().count() <= 8 && q.starts_with(p))) {
        return "chitchat".to_string();
    }
    let chitchat_signals = [
        "你是谁", "你是什么", "介绍一下你自己", "你和chatgpt", "你是不是大模型", "你能做什么",
        "好累", "好焦虑", "心情不好", "开心", "讲个笑话", "冷笑话", "无聊", "陪我聊聊",
        "who are you", "what are you", "tell me a joke",
    ];
    if chitchat_signals.iter().any(|&p| q.contains(p)) {
        return "chitchat".to_string();
    }

    // 2. Compare intent
    let compare_signals = [
        "区别", "对比", "不同", "差异", "哪个好", "选哪个", "怎么选", "还是", " vs ", "versus",
        "compare", "difference between", "优缺点对比",
    ];
    if compare_signals.iter().any(|&p| q.contains(p)) {
        return "compare".to_string();
    }

    // 3. Example intent
    let example_signals = [
        "举个例子", "举例", "例子", "案例", "类比", "示范", "代码示例", "打个比方", "example",
    ];
    if example_signals.iter().any(|&p| q.contains(p)) {
        return "example".to_string();
    }

    // 4. Troubleshoot intent
    let trouble_signals = [
        "怎么办", "报错", "失败", "冲突", "解决", "排查", "救回", "睡不着", "失眠", "反弹", "卡顿", "慢查询",
        "troubleshoot", "fix", "how to solve",
    ];
    if trouble_signals.iter().any(|&p| q.contains(p)) {
        return "troubleshoot".to_string();
    }

    // 5. How-to / Steps intent
    let howto_signals = [
        "怎么", "如何", "步骤", "教程", "入门", "上手", "攻略", "指南", "方法", "技巧", "计划", "清单",
        "how to", "guide", "steps",
    ];
    if howto_signals.iter().any(|&p| q.contains(p)) {
        return "howto".to_string();
    }

    // 6. Advice / Decision intent
    let advice_signals = [
        "值得", "推荐", "建议", "适合", "要不要", "该不该", "难学吗", "难不难", "劝退", "好用吗",
        "should i", "worth", "recommend", "advice",
    ];
    if advice_signals.iter().any(|&p| q.contains(p)) {
        return "advice".to_string();
    }

    // 7. Opinion / Deep discussion
    let opinion_signals = ["意义", "未来", "会不会取代", "怎么看", "观点", "思考", "本质"];
    if opinion_signals.iter().any(|&p| q.contains(p)) {
        return "opinion".to_string();
    }

    "explain".to_string()
}

pub fn detect_tone(query: &str) -> String {
    let q = query.to_lowercase();
    if q.contains("简短") || q.contains("一句话") || q.contains("太长不看") || q.contains("tldr") || q.contains("brief") {
        return "concise".to_string();
    }
    if q.contains("详细") || q.contains("展开") || q.contains("深度") || q.contains("全面") || q.contains("detail") {
        return "detailed".to_string();
    }
    if q.contains("大白话") || q.contains("通俗") || q.contains("像给小学生") || q.contains("简单说说") {
        return "casual".to_string();
    }
    "standard".to_string()
}

/// Analyze query: resolve multi-turn coreferences (e.g. "那第二个难学吗？" -> "Rust 难学吗？"),
/// detect intent/entities, and decompose compound queries into sub-queries.
pub fn analyze_query(
    query: &str,
    state: &ConversationState,
    index: &NullIndex,
) -> QueryAnalysis {
    let original = query.trim().to_string();
    let mut rewritten = original.clone();
    let mut coref_resolved = false;
    let mut resolution_note = String::new();

    let mut current_entities = index.extract_entities(&original);
    let tone = detect_tone(&original);

    // Coreference & ellipsis resolution using ConversationState.entity_stack
    if !state.entity_stack.is_empty() {
        let lower = original.to_lowercase();

        // Explicit ordinal references: "第一个 / 前者" vs "第二个 / 后者"
        let second_markers = ["第二个", "后者", "第2个", "the second", "the latter"];
        let first_markers = ["第一个", "前者", "第1个", "the first", "the former"];
        let pronoun_markers = ["它", "这个", "那个", "这玩意", "它们", "这俩", "两者", "他"];
        let ellipsis_markers = [
            "展开说说", "详细说说", "细说", "举个例子", "有什么缺点", "有什么坑", "注意事项",
            "怎么入门", "怎么开始", "怎么上手", "难学吗", "难不难", "还有呢", "然后呢", "为什么",
            "give me an example", "tell me more", "pros and cons",
        ];

        if second_markers.iter().any(|m| lower.contains(m)) && state.entity_stack.len() >= 2 {
            let target = &state.entity_stack[1];
            for m in second_markers {
                if rewritten.contains(m) {
                    rewritten = rewritten.replace(m, target);
                }
            }
            if !rewritten.to_lowercase().contains(&target.to_lowercase()) {
                rewritten = format!("{} {}", target, rewritten);
            }
            coref_resolved = true;
            resolution_note = format!("指代消解：「第二个/后者」→「{}」", target);
            current_entities = vec![target.clone()];
        } else if first_markers.iter().any(|m| lower.contains(m)) {
            let target = &state.entity_stack[0];
            for m in first_markers {
                if rewritten.contains(m) {
                    rewritten = rewritten.replace(m, target);
                }
            }
            if !rewritten.to_lowercase().contains(&target.to_lowercase()) {
                rewritten = format!("{} {}", target, rewritten);
            }
            coref_resolved = true;
            resolution_note = format!("指代消解：「第一个/前者」→「{}」", target);
            current_entities = vec![target.clone()];
        } else if current_entities.is_empty()
            && (pronoun_markers.iter().any(|m| lower.contains(m))
                || ellipsis_markers.iter().any(|m| lower.contains(m))
                || (original.chars().count() <= 10 && detect_intent(&original) != "chitchat"))
        {
            let ctx_entities: Vec<String> = if lower.contains("它们") || lower.contains("这俩") || lower.contains("两者") {
                state.entity_stack.iter().take(2).cloned().collect()
            } else {
                state.entity_stack.iter().take(1).cloned().collect()
            };
            let ctx_prefix = ctx_entities.join(" ");
            let mut replaced = rewritten.clone();
            for p in ["它们", "这俩", "两者", "它", "这个", "那个"] {
                if replaced.contains(p) {
                    replaced = replaced.replace(p, &ctx_prefix);
                    break;
                }
            }
            if !replaced.to_lowercase().contains(&ctx_entities[0].to_lowercase()) {
                replaced = format!("{} {}", ctx_prefix, replaced);
            }
            rewritten = replaced;
            coref_resolved = true;
            resolution_note = format!("上下文补全：承接上文实体 [{}]", ctx_entities.join(", "));
            current_entities = ctx_entities;
        }
    }

    let detected_intent = detect_intent(&rewritten);
    let sub_queries = decompose_query(&rewritten);

    QueryAnalysis {
        original_query: original,
        rewritten_query: rewritten,
        sub_queries,
        detected_intent,
        detected_entities: current_entities,
        coreference_resolved: coref_resolved,
        resolution_note,
        tone,
    }
}

/// Split compound user questions into distinct retrievable sub-queries.
pub fn decompose_query(query: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut current = String::new();

    for ch in query.chars() {
        if matches!(ch, '？' | '?' | '；' | ';' | '\n') {
            let trimmed = current.trim().to_string();
            if trimmed.chars().count() >= 3 {
                parts.push(trimmed);
            }
            current.clear();
        } else {
            current.push(ch);
        }
    }
    let tail = current.trim().to_string();
    if tail.chars().count() >= 3 {
        parts.push(tail);
    }

    // Also split on explicit conjunctions like "另外" / "顺便" / "以及" if long
    if parts.len() == 1 && query.chars().count() >= 18 {
        for sep in ["另外", "顺便问下", "顺便", "同时", "并且", "还有就是"] {
            if let Some(pos) = parts[0].find(sep) {
                let left = parts[0][..pos].trim().trim_end_matches(&['，', ','][..]).to_string();
                let right = parts[0][pos + sep.len()..].trim().trim_start_matches(&['，', ','][..]).to_string();
                if left.chars().count() >= 4 && right.chars().count() >= 4 {
                    return vec![left, right];
                }
            }
        }
    }

    if parts.is_empty() {
        vec![query.trim().to_string()]
    } else {
        parts.truncate(3);
        parts
    }
}
