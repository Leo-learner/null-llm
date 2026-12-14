//! 3-Signal Zero-Neural Hybrid Retrieval Engine:
//!   Signal 1: Field-weighted BM25 over mmap postings
//!   Signal 2: Offline Synonym & Concept Expansion Graph
//!   Signal 3: Static Token Embedding Lookup + Pooling + Cosine Similarity (0 neural ops)

use crate::index::{Atom, NullIndex};
use crate::state::{ConversationState, QueryAnalysis};
use crate::tokenizer::tokenize;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynonymExpansionTrace {
    pub source: String,
    pub target: String,
    pub weight: f32,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredCandidate {
    pub doc_id: u32,
    pub total_score: f32,
    pub bm25_score: f32,
    pub graph_score: f32,
    pub static_vec_score: f32,
    pub entity_boost: f32,
    pub intent_boost: f32,
    pub atom: Atom,
}

#[derive(Debug, Clone)]
pub struct RetrievalResult {
    pub candidates: Vec<ScoredCandidate>,
    pub expanded_terms: Vec<SynonymExpansionTrace>,
    pub static_vec_token_hits: usize,
    pub confidence: f32,
}

const BM25_K1: f32 = 1.5;
const BM25_B: f32 = 0.65;

/// Run 3-signal zero-neural hybrid retrieval over the mmap index.
pub fn retrieve(
    index: &NullIndex,
    analysis: &QueryAnalysis,
    state: &ConversationState,
    top_k: usize,
) -> RetrievalResult {
    let n_docs = index.atom_count();
    if n_docs == 0 {
        return RetrievalResult {
            candidates: Vec::new(),
            expanded_terms: Vec::new(),
            static_vec_token_hits: 0,
            confidence: 0.0,
        };
    }

    // Collect tokens across rewritten query + sub-queries
    let mut query_terms: HashMap<String, f32> = HashMap::new();
    let base_tokens = tokenize(&analysis.rewritten_query);
    for tok in &base_tokens {
        *query_terms.entry(tok.clone()).or_insert(0.0) += 1.0;
    }
    for ent in &analysis.detected_entities {
        for tok in tokenize(ent) {
            *query_terms.entry(tok).or_insert(0.0) += 0.85;
        }
    }

    // Signal 2 preparation: expand query via offline Synonym & Concept Graph
    let mut graph_terms: HashMap<String, f32> = HashMap::new();
    let mut expansion_traces: Vec<SynonymExpansionTrace> = Vec::new();
    let mut seen_edges: HashSet<(String, String)> = HashSet::new();

    // Check both phrase-level (substring match against synonym keys) and token-level
    let q_lower = analysis.rewritten_query.to_lowercase();
    for (syn_key, targets) in &index.synonyms {
        let key_chars = syn_key.chars().count();
        let matched = if key_chars >= 2 {
            q_lower.contains(syn_key.as_str())
        } else {
            query_terms.contains_key(syn_key)
        };
        if matched {
            for edge in targets {
                if seen_edges.insert((syn_key.clone(), edge.target.clone())) {
                    if expansion_traces.len() < 16 {
                        expansion_traces.push(SynonymExpansionTrace {
                            source: syn_key.clone(),
                            target: edge.target.clone(),
                            weight: edge.weight,
                            kind: edge.kind.clone(),
                        });
                    }
                    for tok in tokenize(&edge.target) {
                        if !query_terms.contains_key(&tok) {
                            let e = graph_terms.entry(tok).or_insert(0.0);
                            if edge.weight > *e {
                                *e = edge.weight;
                            }
                        }
                    }
                }
            }
        }
    }

    // Signal 1: BM25 over original + entity tokens
    let mut bm25_scores: HashMap<u32, f32> = HashMap::new();
    let mut strong_term_hits: HashMap<u32, usize> = HashMap::new();
    let mut max_possible_bm25 = 0.0f32;
    let mut total_strong_query_terms = 0usize;
    let avg_dl = index.meta.avg_doc_len.max(1.0);

    for (term, q_weight) in &query_terms {
        let is_strong = term.chars().count() >= 2;
        if is_strong {
            total_strong_query_terms += 1;
        }
        if let Some(&entry) = index.vocab.get(term) {
            max_possible_bm25 += entry.idf * q_weight.min(2.0);
            for (doc_id, wtf) in index.iter_postings(entry) {
                let dl = index.doc_lengths[doc_id as usize];
                let norm = 1.0 - BM25_B + BM25_B * (dl / avg_dl);
                let tf_sat = (wtf * (BM25_K1 + 1.0)) / (wtf + BM25_K1 * norm);
                *bm25_scores.entry(doc_id).or_insert(0.0) += entry.idf * tf_sat * q_weight.min(2.0);
                if is_strong {
                    *strong_term_hits.entry(doc_id).or_insert(0) += 1;
                }
            }
        } else {
            // Penalize OOV strong terms (prevents out-of-distribution queries from getting inflated BM25)
            let oov_idf = if is_strong { 4.2 } else { 1.5 };
            max_possible_bm25 += oov_idf * q_weight.min(2.0);
        }
    }

    // Signal 2: BM25 over synonym-expanded graph terms (discounted by edge weight)
    let mut graph_scores: HashMap<u32, f32> = HashMap::new();
    for (term, edge_weight) in &graph_terms {
        if let Some(&entry) = index.vocab.get(term) {
            for (doc_id, wtf) in index.iter_postings(entry) {
                let dl = index.doc_lengths[doc_id as usize];
                let norm = 1.0 - BM25_B + BM25_B * (dl / avg_dl);
                let tf_sat = (wtf * (BM25_K1 + 1.0)) / (wtf + BM25_K1 * norm);
                *graph_scores.entry(doc_id).or_insert(0.0) += entry.idf * tf_sat * (*edge_weight) * 0.65;
            }
        }
    }

    // Signal 3: Zero-neural Static Token Embedding Lookup + Pooling
    let mut vec_query_tokens: Vec<(String, f32)> = query_terms
        .iter()
        .map(|(k, &w)| (k.clone(), w))
        .collect();
    for (k, &w) in &graph_terms {
        vec_query_tokens.push((k.clone(), w * 0.55));
    }
    let (query_vec, static_vec_hits) = index.embed_query_static(&vec_query_tokens);

    // Gather candidate pool: union of BM25 + Graph hits, plus top Static-Vec fallback if sparse
    let mut candidate_ids: HashSet<u32> = HashSet::with_capacity(256);
    for &id in bm25_scores.keys() {
        candidate_ids.insert(id);
    }
    for &id in graph_scores.keys() {
        candidate_ids.insert(id);
    }
    // If lexical/graph pool is small (or index <= 50_000), also score static vec across docs for semantic rescue
    if static_vec_hits > 0 && (candidate_ids.len() < 40 || n_docs <= 10_000) {
        let mut vec_top: Vec<(u32, f32)> = (0..n_docs as u32)
            .map(|doc_id| (doc_id, index.dot_atom_vec(doc_id, &query_vec)))
            .filter(|&(_, s)| s > 0.22)
            .collect();
        vec_top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (doc_id, _) in vec_top.into_iter().take(48) {
            candidate_ids.insert(doc_id);
        }
    }

    let bm25_norm = (max_possible_bm25 * 1.45).max(4.0);
    let max_graph = graph_scores
        .values()
        .copied()
        .fold(0.0f32, f32::max)
        .max(4.0);
    let shown_set: HashSet<u32> = state.shown_doc_ids.iter().copied().collect();
    let detected_ents_lower: Vec<String> = analysis
        .detected_entities
        .iter()
        .map(|e| e.to_lowercase())
        .collect();

    // Score and rank candidates
    let mut raw_ranked: Vec<(u32, f32, f32, f32, f32, f32, f32)> = Vec::with_capacity(candidate_ids.len());
    for doc_id in candidate_ids {
        let header = &index.doc_headers[doc_id as usize];
        let raw_bm25 = *bm25_scores.get(&doc_id).unwrap_or(&0.0);
        let raw_graph = *graph_scores.get(&doc_id).unwrap_or(&0.0);

        let bm25_s = (raw_bm25 / bm25_norm).min(1.25);
        let graph_s = (raw_graph / max_graph).min(1.0) * if raw_graph > 0.0 { 1.0 } else { 0.0 };
        let vec_s = if static_vec_hits > 0 {
            index.dot_atom_vec(doc_id, &query_vec).max(0.0)
        } else {
            0.0
        };

        // Entity match bonus
        let mut entity_hits = 0usize;
        for de in &detected_ents_lower {
            if header.entities_lower.iter().any(|he| he == de || he.contains(de) || de.contains(he)) {
                entity_hits += 1;
            }
        }
        let entity_boost = if !detected_ents_lower.is_empty() {
            (entity_hits as f32 / detected_ents_lower.len() as f32) * 0.28
        } else {
            0.0
        };

        // Intent alignment bonus
        let intent_boost = if header.intent == analysis.detected_intent {
            0.12
        } else if (analysis.detected_intent == "howto" && header.role == "steps")
            || (analysis.detected_intent == "compare" && header.role == "compare")
            || (analysis.detected_intent == "example" && header.role == "example")
            || (analysis.detected_intent == "chitchat" && header.role == "chitchat")
        {
            0.10
        } else {
            0.0
        };

        // Penalize chitchat leaking into knowledge queries and vice versa
        let domain_mismatch_penalty = if analysis.detected_intent != "chitchat" && header.role == "chitchat" {
            0.55
        } else if analysis.detected_intent == "chitchat" && header.role != "chitchat" {
            0.65
        } else {
            1.0
        };

        // Multi-turn topic continuity boost when coreference/ellipsis resolved
        let topic_boost = if analysis.coreference_resolved
            && !state.active_topic.is_empty()
            && header.topic == state.active_topic
        {
            0.26
        } else {
            0.0
        };

        // Multi-turn novelty decay so follow-up turns prefer unseen complementary blocks
        let novelty_factor = if shown_set.contains(&doc_id) { 0.72 } else { 1.0 };

        let combined = (bm25_s * 0.48 + graph_s * 0.16 + vec_s * 0.36 + entity_boost + intent_boost + topic_boost)
            * (0.85 + 0.15 * header.quality)
            * domain_mismatch_penalty
            * novelty_factor;

        raw_ranked.push((
            doc_id,
            combined,
            bm25_s,
            graph_s,
            vec_s,
            entity_boost,
            intent_boost,
        ));
    }

    raw_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Hydrate top-K atoms directly from mmap (only touches top-K pages!)
    let mut candidates: Vec<ScoredCandidate> = Vec::with_capacity(top_k);
    for (doc_id, total_score, bm25_score, graph_score, static_vec_score, entity_boost, intent_boost) in
        raw_ranked.into_iter().take(top_k)
    {
        if let Some(atom) = index.get_atom(doc_id) {
            // Check exact query string similarity bonus for short/colloquial queries
            let mut exact_bonus = 0.0f32;
            for q in &atom.queries {
                let ql = q.to_lowercase();
                if ql == q_lower {
                    exact_bonus = 0.35;
                    break;
                } else if ql.contains(&q_lower) || q_lower.contains(&ql) {
                    exact_bonus = exact_bonus.max(0.16);
                }
            }
            let boosted = (total_score + exact_bonus).min(1.35);
            candidates.push(ScoredCandidate {
                doc_id,
                total_score: boosted,
                bm25_score,
                graph_score,
                static_vec_score,
                entity_boost: entity_boost + exact_bonus,
                intent_boost,
                atom,
            });
        }
    }

    candidates.sort_by(|a, b| {
        b.total_score
            .partial_cmp(&a.total_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Calibrated confidence in [0.0, 1.0] with OOD strong-term coverage guard
    let confidence = if let Some(top) = candidates.first() {
        let lexical_anchor = (top.bm25_score + top.graph_score * 0.7 + top.entity_boost).min(1.0);
        let hits = *strong_term_hits.get(&top.doc_id).unwrap_or(&0) as f32;
        let coverage = if total_strong_query_terms > 0 {
            (hits / (total_strong_query_terms as f32)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        // If no known entity matched and strong-term coverage is very low, dampen confidence sharply
        let ood_guard = if top.entity_boost >= 0.14 || top.graph_score >= 0.35 || analysis.detected_intent == "chitchat" {
            1.0
        } else {
            (0.28 + 0.72 * (coverage * 2.4).min(1.0)).min(1.0)
        };
        let raw_conf = (top.total_score * 0.72 + lexical_anchor * 0.28) * ood_guard;
        raw_conf.clamp(0.0, 1.0)
    } else {
        0.0
    };

    RetrievalResult {
        candidates,
        expanded_terms: expansion_traces,
        static_vec_token_hits: static_vec_hits,
        confidence,
    }
}
