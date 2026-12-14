//! Compositional Discourse Assembler & Self-Evolving Gap Logger.
//!
//! Turns retrieved atomic knowledge/dialogue blocks into a coherent, deduplicated,
//! natural multi-paragraph response — with 0 LLM calls and 0 neural inference.

use crate::index::NullIndex;
use crate::retriever::{RetrievalResult, ScoredCandidate, SynonymExpansionTrace};
use crate::state::{ConversationState, QueryAnalysis};
use crate::tokenizer::jaccard_similarity;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscourseStep {
    pub slot: String,
    pub doc_id: u32,
    pub topic: String,
    pub role: String,
    pub score: f32,
    pub bm25: f32,
    pub graph: f32,
    pub static_vec: f32,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XRayTrace {
    pub latency_ms: f64,
    pub analysis_ms: f64,
    pub retrieval_ms: f64,
    pub assembly_ms: f64,
    pub gpu_usage_pct: f32,
    pub llm_calls: u32,
    pub neural_ops: u32,
    pub confidence: f32,
    pub mode: String, // "composed" | "hedged" | "fallback" | "chitchat"
    pub original_query: String,
    pub rewritten_query: String,
    pub sub_queries: Vec<String>,
    pub detected_intent: String,
    pub detected_entities: Vec<String>,
    pub coreference_resolved: bool,
    pub resolution_note: String,
    pub expanded_terms: Vec<SynonymExpansionTrace>,
    pub static_vec_token_hits: usize,
    pub discourse_plan: Vec<DiscourseStep>,
    pub state_stack: ConversationState,
    pub gap_logged: bool,
    pub suggested_followups: Vec<String>,
}

pub struct AssembledResponse {
    pub reply: String,
    pub used_doc_ids: Vec<u32>,
    pub active_topic: String,
    pub updated_entities: Vec<String>,
    pub discourse_steps: Vec<DiscourseStep>,
    pub mode: String,
    pub gap_logged: bool,
    pub suggested_followups: Vec<String>,
}

const HIGH_CONF_THRESHOLD: f32 = 0.42;
const LOW_CONF_THRESHOLD: f32 = 0.27;

fn discourse_slots_for_intent(intent: &str) -> &'static [&'static str] {
    match intent {
        "chitchat" => &["chitchat", "hook"],
        "compare" => &["hook", "compare", "core", "caveat"],
        "howto" => &["hook", "steps", "caveat", "example"],
        "troubleshoot" => &["hook", "steps", "core", "caveat"],
        "example" => &["example", "core", "hook"],
        "advice" => &["hook", "core", "compare", "caveat"],
        "opinion" => &["hook", "core", "example", "caveat"],
        _ => &["hook", "core", "example", "caveat"],
    }
}

fn max_blocks_for_tone(intent: &str, tone: &str) -> usize {
    if intent == "chitchat" {
        return 1;
    }
    match tone {
        "concise" => 1,
        "detailed" => 4,
        _ => 3,
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '\n') {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Remove sentences that substantially overlap with already-emitted text.
fn deduplicate_against_emitted(content: &str, emitted_sentences: &mut Vec<String>) -> String {
    let mut kept_lines: Vec<String> = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if kept_lines.last().map(|l| !l.is_empty()).unwrap_or(false) {
                kept_lines.push(String::new());
            }
            continue;
        }
        let sents = split_sentences(trimmed);
        let mut line_out = String::new();
        for s in sents {
            let is_dup = emitted_sentences
                .iter()
                .any(|prev| s.chars().count() >= 12 && jaccard_similarity(&s, prev) > 0.56);
            if !is_dup {
                emitted_sentences.push(s.clone());
                line_out.push_str(&s);
            }
        }
        if !line_out.is_empty() {
            kept_lines.push(line_out);
        }
    }
    kept_lines.join("\n").trim().to_string()
}

fn snippet_preview(s: &str, max_chars: usize) -> String {
    let clean: String = s.chars().filter(|&c| c != '\n' && c != '\r').take(max_chars).collect();
    if s.chars().count() > max_chars {
        format!("{}…", clean)
    } else {
        clean
    }
}

fn log_gap(gaps_path: &Path, query: &str, rewritten: &str, confidence: f32, top_topic: &str) -> bool {
    if let Some(parent) = gaps_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let record = serde_json::json!({
        "timestamp": Utc::now().to_rfc3339(),
        "query": query,
        "rewritten_query": rewritten,
        "confidence": (confidence * 1000.0).round() / 1000.0,
        "closest_topic": top_topic,
    });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(gaps_path) {
        if writeln!(f, "{}", record).is_ok() {
            return true;
        }
    }
    false
}

/// Assemble a fluent multi-block response from retrieved candidates.
pub fn assemble(
    analysis: &QueryAnalysis,
    retrieval: &RetrievalResult,
    _state: &ConversationState,
    index: &NullIndex,
    gaps_path: &Path,
) -> AssembledResponse {
    let confidence = retrieval.confidence;

    // Case 1: Low confidence -> Honest fallback + Concept suggestions + Log to Gap Queue
    if retrieval.candidates.is_empty() || confidence < LOW_CONF_THRESHOLD {
        let top_topic = retrieval
            .candidates
            .first()
            .map(|c| c.atom.topic.as_str())
            .unwrap_or("none");
        let gap_logged = log_gap(
            gaps_path,
            &analysis.original_query,
            &analysis.rewritten_query,
            confidence,
            top_topic,
        );

        // Suggest related existing topics/followups from closest candidates or popular domains
        let mut suggestions: Vec<String> = Vec::new();
        for cand in retrieval.candidates.iter().take(3) {
            if let Some(q) = cand.atom.queries.first() {
                if !suggestions.contains(q) {
                    suggestions.push(q.clone());
                }
            }
        }
        if suggestions.is_empty() {
            let mut domains: Vec<_> = index.meta.domains.keys().cloned().collect();
            domains.sort();
            for d in domains.into_iter().take(3) {
                suggestions.push(format!("聊聊「{}」相关的话题", d));
            }
        }

        let mut reply = format!(
            "我当前的纯数据静态索引里还没有足够高置信度的内容来回答「**{}**」（当前检索置信度 `{:.0}%`）。\n\n\
             由于 NullLLM 运行时完全不使用生成式大模型，为了避免生搬硬套或胡说八道，我不会强行编造答案。",
            analysis.original_query,
            confidence * 100.0
        );
        if gap_logged {
            reply.push_str("\n\n> 已自动将此问题写入 **离线补数队列 (`data/gaps.jsonl`)**，运行 `python3 pipeline/fill_gaps.py && python3 pipeline/build_index.py` 后即可永久掌握该知识点。");
        }
        if !suggestions.is_empty() {
            reply.push_str("\n\n目前你可以试试这些已高密度覆盖的相关问题：\n");
            for s in &suggestions {
                reply.push_str(&format!("- {}\n", s));
            }
        }

        return AssembledResponse {
            reply: reply.trim().to_string(),
            used_doc_ids: Vec::new(),
            active_topic: String::new(),
            updated_entities: analysis.detected_entities.clone(),
            discourse_steps: Vec::new(),
            mode: "fallback".to_string(),
            gap_logged,
            suggested_followups: suggestions,
        };
    }

    // Case 2: Medium or High confidence -> Topic-coherent Compositional Discourse Assembly
    let anchor = &retrieval.candidates[0];
    let anchor_topic = anchor.atom.topic.clone();
    let anchor_domain = anchor_topic.split('/').next().unwrap_or("").to_string();
    let anchor_ents: HashSet<String> = anchor
        .atom
        .entities
        .iter()
        .map(|e| e.to_lowercase())
        .collect();

    let desired_slots = discourse_slots_for_intent(&analysis.detected_intent);
    let max_blocks = max_blocks_for_tone(&analysis.detected_intent, &analysis.tone);

    // Filter candidates for topical coherence with the anchor (or explicit multi-query overlap)
    let is_compound = analysis.sub_queries.len() > 1;
    let coherent_pool: Vec<&ScoredCandidate> = retrieval
        .candidates
        .iter()
        .filter(|c| {
            if c.doc_id == anchor.doc_id {
                return true;
            }
            if c.total_score < anchor.total_score * 0.48 {
                return false;
            }
            let same_topic = c.atom.topic == anchor_topic;
            let ent_overlap = c
                .atom
                .entities
                .iter()
                .any(|e| anchor_ents.contains(&e.to_lowercase()));
            let same_domain = c.atom.topic.split('/').next().unwrap_or("") == anchor_domain;
            same_topic || ent_overlap || (is_compound && c.total_score >= anchor.total_score * 0.68) || (same_domain && c.total_score >= anchor.total_score * 0.72)
        })
        .collect();

    // Select complementary atoms following the Discourse Plan
    let mut selected: Vec<(&str, &ScoredCandidate)> = Vec::new();
    let mut used_ids: HashSet<u32> = HashSet::new();

    // Always consider placing the top-scoring anchor into its natural slot first if it's chitchat or exact match
    if analysis.detected_intent == "chitchat" {
        selected.push((anchor.atom.role.as_str(), anchor));
        used_ids.insert(anchor.doc_id);
    } else {
        for &slot in desired_slots {
            if selected.len() >= max_blocks {
                break;
            }
            if let Some(best_for_slot) = coherent_pool
                .iter()
                .copied()
                .find(|c| !used_ids.contains(&c.doc_id) && c.atom.role == slot)
            {
                selected.push((slot, best_for_slot));
                used_ids.insert(best_for_slot.doc_id);
            }
        }
        // Guarantee the #1 anchor is included if its role wasn't in the primary slot list
        if !used_ids.contains(&anchor.doc_id) {
            selected.insert(0, (anchor.atom.role.as_str(), anchor));
            used_ids.insert(anchor.doc_id);
            selected.truncate(max_blocks);
        }
        // If we still only have 1 block and user didn't ask for concise, add a strong complementary block
        if selected.len() < max_blocks.min(2) {
            if let Some(extra) = coherent_pool
                .iter()
                .copied()
                .find(|c| !used_ids.contains(&c.doc_id) && c.total_score >= anchor.total_score * 0.62)
            {
                selected.push((extra.atom.role.as_str(), extra));
                used_ids.insert(extra.doc_id);
            }
        }
    }

    // Stitch selected blocks with sentence-level deduplication & natural discourse transitions
    let mut emitted_sentences: Vec<String> = Vec::new();
    let mut paragraphs: Vec<String> = Vec::new();
    let mut discourse_steps: Vec<DiscourseStep> = Vec::new();
    let mut used_doc_ids: Vec<u32> = Vec::new();
    let mut followup_pool: Vec<String> = Vec::new();
    let mut entity_pool: Vec<String> = analysis.detected_entities.clone();

    let hedged = confidence < HIGH_CONF_THRESHOLD && analysis.detected_intent != "chitchat";
    let mut gap_logged = false;
    if hedged {
        gap_logged = log_gap(
            gaps_path,
            &analysis.original_query,
            &analysis.rewritten_query,
            confidence,
            &anchor_topic,
        );
        paragraphs.push(
            "*（当前数据对这个细分角度的直接覆盖度中等，先为你整合最相关的知识点，同时已自动登记到离线补数队列）*"
                .to_string(),
        );
    } else if analysis.coreference_resolved && !analysis.detected_entities.is_empty() && analysis.detected_intent != "chitchat" {
        let primary_ent = &analysis.detected_entities[0];
        let first_text = selected.first().map(|(_, c)| c.atom.content.as_str()).unwrap_or("");
        if !first_text.to_lowercase().contains(&primary_ent.to_lowercase()) {
            paragraphs.push(format!("接着刚才提到的 **{}**：", primary_ent));
        }
    }

    for (idx, (slot, cand)) in selected.iter().enumerate() {
        let deduped = deduplicate_against_emitted(&cand.atom.content, &mut emitted_sentences);
        if deduped.is_empty() {
            continue;
        }

        let formatted = if idx > 0
            && !deduped.starts_with('#')
            && !deduped.starts_with("**")
            && !deduped.starts_with('-')
            && !deduped.starts_with('1')
        {
            match *slot {
                "example" => format!("**举个具体例子：**\n{}", deduped),
                "caveat" => format!("**常见误区与注意事项：**\n{}", deduped),
                "steps" => format!("**实操建议：**\n{}", deduped),
                "compare" => format!("**核心维度对比：**\n{}", deduped),
                _ => deduped,
            }
        } else {
            deduped
        };

        paragraphs.push(formatted);
        used_doc_ids.push(cand.doc_id);
        discourse_steps.push(DiscourseStep {
            slot: (*slot).to_string(),
            doc_id: cand.doc_id,
            topic: cand.atom.topic.clone(),
            role: cand.atom.role.clone(),
            score: (cand.total_score * 1000.0).round() / 1000.0,
            bm25: (cand.bm25_score * 1000.0).round() / 1000.0,
            graph: (cand.graph_score * 1000.0).round() / 1000.0,
            static_vec: (cand.static_vec_score * 1000.0).round() / 1000.0,
            snippet: snippet_preview(&cand.atom.content, 72),
        });

        for fu in &cand.atom.followups {
            if !followup_pool.contains(fu) && followup_pool.len() < 3 {
                followup_pool.push(fu.clone());
            }
        }
        for ent in &cand.atom.entities {
            if !entity_pool.iter().any(|x| x.eq_ignore_ascii_case(ent)) && entity_pool.len() < 6 {
                entity_pool.push(ent.clone());
            }
        }
    }

    // Add a light conversational follow-up bridge at the end (if non-concise & non-chitchat)
    if analysis.detected_intent != "chitchat" && analysis.tone != "concise" {
        if let Some(first_fu) = followup_pool.first() {
            paragraphs.push(format!("如果你感兴趣，我们还可以继续聊聊：**{}**", first_fu));
        }
    }

    let mode = if analysis.detected_intent == "chitchat" {
        "chitchat"
    } else if hedged {
        "hedged"
    } else {
        "composed"
    };

    AssembledResponse {
        reply: paragraphs.join("\n\n"),
        used_doc_ids,
        active_topic: anchor_topic,
        updated_entities: entity_pool,
        discourse_steps,
        mode: mode.to_string(),
        gap_logged,
        suggested_followups: followup_pool,
    }
}
