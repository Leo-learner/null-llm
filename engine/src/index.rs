//! Zero-copy mmap binary index loader for NullLLM.
//!
//! Designed to scale from megabytes to hundreds of gigabytes with minimal resident RAM:
//! `atoms.bin`, `atoms_offsets.bin`, `bm25_postings.bin`, and `atom_vecs.bin` are all memory-mapped.

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Atom {
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub doc_id: u32,
    pub topic: String,
    #[serde(default)]
    pub entities: Vec<String>,
    pub intent: String,
    pub role: String,
    #[serde(default)]
    pub queries: Vec<String>,
    pub content: String,
    #[serde(default)]
    pub followups: Vec<String>,
    #[serde(default)]
    pub related_entities: Vec<String>,
    #[serde(default = "default_lang")]
    pub lang: String,
    #[serde(default = "default_quality")]
    pub quality: f32,
    #[serde(default)]
    pub source_model: String,
}

fn default_lang() -> String {
    "zh".to_string()
}

fn default_quality() -> f32 {
    0.9
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynonymTarget {
    pub target: String,
    pub weight: f32,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexMeta {
    pub version: String,
    pub engine: String,
    pub atom_count: usize,
    pub vocab_size: usize,
    pub vec_dim: usize,
    pub synonym_terms: usize,
    pub avg_doc_len: f32,
    pub index_bytes: u64,
    pub domains: HashMap<String, usize>,
    pub roles: HashMap<String, usize>,
    pub build_seconds: f64,
    pub built_at: String,
}

#[derive(Debug, Clone, Copy)]
pub struct VocabEntry {
    pub idf: f32,
    pub postings_offset: u64,
    pub postings_count: u32,
}

pub struct NullIndex {
    pub meta: IndexMeta,
    atoms_mmap: Mmap,
    offsets_mmap: Mmap,
    postings_mmap: Mmap,
    atom_vecs_mmap: Mmap,
    pub vec_dim: usize,
    pub doc_lengths: Vec<f32>,
    pub vocab: HashMap<String, VocabEntry>,
    pub token_vecs: HashMap<String, Vec<f32>>,
    pub synonyms: HashMap<String, Vec<SynonymTarget>>,
    /// Known entity dictionary sorted by length descending (for fast multi-turn entity extraction).
    pub known_entities: Vec<String>,
    /// Lightweight per-doc header cache (entities, topic, role, intent, quality) for fast re-ranking.
    pub doc_headers: Vec<DocHeader>,
}

#[derive(Debug, Clone)]
pub struct DocHeader {
    pub topic: String,
    pub intent: String,
    pub role: String,
    pub entities_lower: Vec<String>,
    pub quality: f32,
}

fn mmap_file(path: &Path) -> io::Result<Mmap> {
    let file = File::open(path)?;
    // SAFETY: Index files are read-only compiled snapshots.
    unsafe { Mmap::map(&file) }
}

fn read_u16_le(r: &mut impl Read) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_le(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

impl NullIndex {
    pub fn load(index_dir: &Path) -> io::Result<Self> {
        let meta_text = std::fs::read_to_string(index_dir.join("meta.json"))?;
        let meta: IndexMeta = serde_json::from_str(&meta_text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let atoms_mmap = mmap_file(&index_dir.join("atoms.bin"))?;
        let offsets_mmap = mmap_file(&index_dir.join("atoms_offsets.bin"))?;
        let postings_mmap = mmap_file(&index_dir.join("bm25_postings.bin"))?;
        let atom_vecs_mmap = mmap_file(&index_dir.join("atom_vecs.bin"))?;

        // Read doc_lengths.bin
        let mut dl_file = File::open(index_dir.join("doc_lengths.bin"))?;
        let n_docs = read_u32_le(&mut dl_file)? as usize;
        let mut doc_lengths = Vec::with_capacity(n_docs);
        for _ in 0..n_docs {
            doc_lengths.push(read_f32_le(&mut dl_file)?);
        }

        // Read bm25_vocab.bin
        let mut v_file = File::open(index_dir.join("bm25_vocab.bin"))?;
        let vocab_count = read_u32_le(&mut v_file)? as usize;
        let mut vocab = HashMap::with_capacity(vocab_count);
        for _ in 0..vocab_count {
            let len = read_u16_le(&mut v_file)? as usize;
            let mut buf = vec![0u8; len];
            v_file.read_exact(&mut buf)?;
            let term = String::from_utf8(buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let idf = read_f32_le(&mut v_file)?;
            let postings_offset = read_u64_le(&mut v_file)?;
            let postings_count = read_u32_le(&mut v_file)?;
            vocab.insert(
                term,
                VocabEntry {
                    idf,
                    postings_offset,
                    postings_count,
                },
            );
        }

        // Read token_vecs.bin (static lookup table: zero neural inference)
        let mut tv_file = File::open(index_dir.join("token_vecs.bin"))?;
        let vec_dim = read_u32_le(&mut tv_file)? as usize;
        let tv_count = read_u32_le(&mut tv_file)? as usize;
        let mut token_vecs = HashMap::with_capacity(tv_count);
        for _ in 0..tv_count {
            let len = read_u16_le(&mut tv_file)? as usize;
            let mut buf = vec![0u8; len];
            tv_file.read_exact(&mut buf)?;
            let term = String::from_utf8(buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let mut vec = Vec::with_capacity(vec_dim);
            for _ in 0..vec_dim {
                vec.push(read_f32_le(&mut tv_file)?);
            }
            token_vecs.insert(term, vec);
        }

        // Read synonyms.json
        let syn_text = std::fs::read_to_string(index_dir.join("synonyms.json"))?;
        let synonyms: HashMap<String, Vec<SynonymTarget>> = serde_json::from_str(&syn_text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mut idx = Self {
            meta,
            atoms_mmap,
            offsets_mmap,
            postings_mmap,
            atom_vecs_mmap,
            vec_dim,
            doc_lengths,
            vocab,
            token_vecs,
            synonyms,
            known_entities: Vec::new(),
            doc_headers: Vec::with_capacity(n_docs),
        };

        // Build compact in-memory entity dictionary & doc headers from mmap
        const GENERIC_NON_ENTITIES: &[&str] = &[
            "常见误区", "注意事项", "避坑", "方法", "技巧", "建议", "攻略", "指南",
            "缺点", "优点", "区别", "对比", "原因", "原理", "例子", "案例", "问题",
            "怎么选", "怎么办", "如何", "总结", "清单", "步骤", "方案", "心态",
            "沟通", "规划", "选择", "时间", "效率", "成本", "风险", "安全",
        ];
        let mut entity_set: HashSet<String> = HashSet::new();
        for doc_id in 0..n_docs as u32 {
            if let Some(atom) = idx.get_atom(doc_id) {
                let mut ents_lower = Vec::with_capacity(atom.entities.len());
                for e in &atom.entities {
                    let trimmed = e.trim();
                    if trimmed.chars().count() >= 2 && !GENERIC_NON_ENTITIES.contains(&trimmed) {
                        entity_set.insert(trimmed.to_string());
                    }
                    ents_lower.push(trimmed.to_lowercase());
                }
                idx.doc_headers.push(DocHeader {
                    topic: atom.topic,
                    intent: atom.intent,
                    role: atom.role,
                    entities_lower: ents_lower,
                    quality: atom.quality,
                });
            }
        }
        let mut known_entities: Vec<String> = entity_set.into_iter().collect();
        known_entities.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()));
        idx.known_entities = known_entities;

        Ok(idx)
    }

    #[inline]
    pub fn atom_count(&self) -> usize {
        self.doc_lengths.len()
    }

    /// Fetch an Atom by doc_id directly from mmap (zero full-corpus RAM load).
    pub fn get_atom(&self, doc_id: u32) -> Option<Atom> {
        let entry_off = (doc_id as usize) * 12;
        if entry_off + 12 > self.offsets_mmap.len() {
            return None;
        }
        let offset = u64::from_le_bytes(
            self.offsets_mmap[entry_off..entry_off + 8].try_into().ok()?,
        ) as usize;
        let len = u32::from_le_bytes(
            self.offsets_mmap[entry_off + 8..entry_off + 12].try_into().ok()?,
        ) as usize;
        if offset + len > self.atoms_mmap.len() {
            return None;
        }
        serde_json::from_slice(&self.atoms_mmap[offset..offset + len]).ok()
    }

    /// Iterate postings `(doc_id, weighted_tf)` directly from mmap slice.
    pub fn iter_postings(&self, entry: VocabEntry) -> impl Iterator<Item = (u32, f32)> + '_ {
        let start = entry.postings_offset as usize;
        let byte_len = (entry.postings_count as usize) * 8;
        let slice = if start + byte_len <= self.postings_mmap.len() {
            &self.postings_mmap[start..start + byte_len]
        } else {
            &[]
        };
        slice.chunks_exact(8).map(|chunk| {
            let doc_id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let wtf = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            (doc_id, wtf)
        })
    }

    /// Compute cosine dot-product between query static vector and `doc_id` vector in `atom_vecs.bin` mmap.
    #[inline]
    pub fn dot_atom_vec(&self, doc_id: u32, query_vec: &[f32]) -> f32 {
        let dim = self.vec_dim;
        let header_bytes = 8; // dim: u32, count: u32
        let start = header_bytes + (doc_id as usize) * dim * 4;
        let end = start + dim * 4;
        if end > self.atom_vecs_mmap.len() || query_vec.len() != dim {
            return 0.0;
        }
        let bytes = &self.atom_vecs_mmap[start..end];
        let mut sum = 0.0f32;
        for (i, &q) in query_vec.iter().enumerate() {
            let off = i * 4;
            let v = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            sum += q * v;
        }
        sum
    }

    /// Look up query static embedding via pure hash lookup + IDF-weighted addition (0 neural ops).
    pub fn embed_query_static(&self, tokens: &[(String, f32)]) -> (Vec<f32>, usize) {
        let mut acc = vec![0.0f32; self.vec_dim];
        let mut hits = 0usize;
        for (tok, weight) in tokens {
            if let Some(vec) = self.token_vecs.get(tok) {
                let idf = self.vocab.get(tok).map(|v| v.idf).unwrap_or(1.0);
                let w = *weight * idf;
                for (a, &v) in acc.iter_mut().zip(vec.iter()) {
                    *a += w * v;
                }
                hits += 1;
            }
        }
        let norm: f32 = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-6 {
            let inv = 1.0 / norm;
            for a in &mut acc {
                *a *= inv;
            }
        }
        (acc, hits)
    }

    /// Extract known entities mentioned in text, preserving order of appearance.
    pub fn extract_entities(&self, text: &str) -> Vec<String> {
        let lower = text.to_lowercase();
        let mut found: Vec<(usize, String)> = Vec::new();
        for ent in &self.known_entities {
            let el = ent.to_lowercase();
            if el.len() < 2 {
                continue;
            }
            if let Some(pos) = lower.find(&el) {
                // Avoid duplicate/subsumed entities
                let already = found.iter().any(|(_, existing)| {
                    let exl = existing.to_lowercase();
                    exl == el || exl.contains(&el)
                });
                if !already {
                    found.push((pos, ent.clone()));
                }
            }
            if found.len() >= 8 {
                break;
            }
        }
        found.sort_by_key(|(pos, _)| *pos);
        found.into_iter().map(|(_, e)| e).collect()
    }
}
