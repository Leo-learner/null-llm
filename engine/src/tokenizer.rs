//! Unified bilingual tokenizer — bit-for-bit identical logic to `pipeline/build_index.py`.
//! Zero neural models, zero external NLP dictionaries.

use std::collections::HashSet;

const STOP_CHARS: &str = "的了是在我有和就不人也都一个上也很到说要去你会着没有看好好吧呢啊呀吗哦嘛哈嗯啦么之与及或被把给让从向对为以于";

const STOP_WORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and",
    "in", "that", "it", "for", "on", "with", "as", "at", "by", "this", "from",
    "or", "but", "not", "you", "your", "i", "me", "my", "we", "they", "do", "does",
];

#[inline]
pub fn is_cjk(ch: char) -> bool {
    let code = ch as u32;
    (0x4E00..=0x9FFF).contains(&code)
        || (0x3400..=0x4DBF).contains(&code)
        || (0xF900..=0xFAFF).contains(&code)
}

#[inline]
fn is_stop_char(ch: char) -> bool {
    STOP_CHARS.contains(ch)
}

#[inline]
fn is_stop_word(w: &str) -> bool {
    STOP_WORDS.contains(&w)
}

pub fn tokenize(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut tokens: Vec<String> = Vec::with_capacity(32);
    let mut ascii_buf = String::new();
    let mut cjk_buf: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let trimmed = buf.trim_matches(|c| matches!(c, '.' | '_' | '+' | '-'));
        if !trimmed.is_empty()
            && !is_stop_word(trimmed)
            && (trimmed.len() > 1 || trimmed.chars().all(|c| c.is_ascii_digit()))
        {
            out.push(trimmed.to_string());
        }
        buf.clear();
    };

    let flush_cjk = |buf: &mut Vec<char>, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let n = buf.len();
        for i in 0..n.saturating_sub(1) {
            let mut bi = String::with_capacity(6);
            bi.push(buf[i]);
            bi.push(buf[i + 1]);
            out.push(bi);
        }
        for &ch in buf.iter() {
            if !is_stop_char(ch) {
                out.push(ch.to_string());
            }
        }
        buf.clear();
    };

    for ch in lower.chars() {
        if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut tokens);
            cjk_buf.push(ch);
        } else if ch.is_ascii()
            && (ch.is_ascii_alphanumeric() || matches!(ch, '+' | '#' | '.' | '_' | '-'))
        {
            flush_cjk(&mut cjk_buf, &mut tokens);
            ascii_buf.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut tokens);
            flush_cjk(&mut cjk_buf, &mut tokens);
        }
    }
    flush_ascii(&mut ascii_buf, &mut tokens);
    flush_cjk(&mut cjk_buf, &mut tokens);
    tokens
}

/// Extract character 3-gram shingles for fast near-duplicate sentence detection.
pub fn shingles(text: &str) -> HashSet<String> {
    let chars: Vec<char> = text
        .chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation() && !"，。！？、；：“”‘’（）【】《》—…".contains(*c))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let mut set = HashSet::new();
    if chars.len() < 3 {
        if !chars.is_empty() {
            set.insert(chars.into_iter().collect());
        }
        return set;
    }
    for win in chars.windows(3) {
        set.insert(win.iter().collect());
    }
    set
}

pub fn jaccard_similarity(a: &str, b: &str) -> f32 {
    let sa = shingles(a);
    let sb = shingles(b);
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    let union = sa.union(&sb).count() as f32;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}
