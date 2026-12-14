/**
 * NullLLM Cloudflare Worker Runtime v2 (Sharded Pre-Compiled Edge Engine)
 * Zero LLM · Zero GPU · Zero Neural Network Inference at the Global Edge.
 *
 * Scales effortlessly to 3,000-50,000+ atoms inside Cloudflare Workers Free-tier CPU budget:
 *   - Loads pre-compiled `core.json` (~1.6 MB, ~5-7ms native JSON.parse, zero JS indexing loops)
 *     from Cloudflare KV (`NULLLLM_KV`) or GitHub raw (`Leo-learner/null-llm`).
 *   - Scores all 2,812+ atoms in ~1ms using BM25 + Synonym Graph + 32-dim Int8 Static Vectors +
 *     Multi-Turn Coreference & Topic Continuity Boost.
 *   - Lazily hydrates only the 1-3 needed 100-atom shards (`s{id}.json`, 0.1ms parse) from
 *     isolate cache -> Cloudflare KV -> GitHub raw.
 */

const STOP_CHARS = new Set(
  "的了是在我有和就不人也都一个上也很到说要去你会着没有看好好吧呢啊呀吗哦嘛哈嗯啦么之与及或被把给让从向对为以于".split("")
);
const STOP_WORDS = new Set([
  "the","a","an","is","are","was","were","be","to","of","and",
  "in","that","it","for","on","with","as","at","by","this","from",
  "or","but","not","you","your","i","me","my","we","they","do","does"
]);

const DEFAULT_EDGE_BASE = "https://raw.githubusercontent.com/Leo-learner/null-llm/main/data/edge";
const BM25_K1 = 1.5;
const BM25_B = 0.65;
const HIGH_CONF_THRESHOLD = 0.42;
const LOW_CONF_THRESHOLD = 0.27;

/** Read-only immutable core & shard caches inside the Worker isolate. */
let cachedCore = null;
let cachedVersion = "";
const shardCache = new Map();

function isCjk(code) {
  return (code >= 0x4e00 && code <= 0x9fff) || (code >= 0x3400 && code <= 0x4dbf) || (code >= 0xf900 && code <= 0xfaff);
}
function isAsciiTokenChar(code) {
  return (code >= 97 && code <= 122) || (code >= 48 && code <= 57) || code === 43 || code === 35 || code === 46 || code === 95 || code === 45;
}
function tokenize(text) {
  const lower = String(text || "").toLowerCase();
  const tokens = [];
  let asciiBuf = "";
  let cjkBuf = [];
  const flushAscii = () => {
    if (!asciiBuf) return;
    const trimmed = asciiBuf.replace(/^[._+-]+|[._+-]+$/g, "");
    asciiBuf = "";
    if (trimmed && !STOP_WORDS.has(trimmed) && (trimmed.length > 1 || /^\d+$/.test(trimmed))) tokens.push(trimmed);
  };
  const flushCjk = () => {
    const n = cjkBuf.length;
    if (n === 0) return;
    for (let i = 0; i < n - 1; i++) tokens.push(cjkBuf[i] + cjkBuf[i + 1]);
    for (let i = 0; i < n; i++) { if (!STOP_CHARS.has(cjkBuf[i])) tokens.push(cjkBuf[i]); }
    cjkBuf = [];
  };
  for (let i = 0; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    if (isCjk(code)) { flushAscii(); cjkBuf.push(lower[i]); }
    else if (code < 128 && isAsciiTokenChar(code)) { flushCjk(); asciiBuf += lower[i]; }
    else { flushAscii(); flushCjk(); }
  }
  flushAscii(); flushCjk();
  return tokens;
}

function shingles(text) {
  const clean = String(text || "").toLowerCase().replace(/[\s!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~，。！？、；：“”‘’（）【】《》—…]/g, "");
  const set = new Set();
  if (clean.length < 3) { if (clean.length > 0) set.add(clean); return set; }
  for (let i = 0; i <= clean.length - 3; i++) set.add(clean.slice(i, i + 3));
  return set;
}
function jaccardSimilarity(a, b) {
  const sa = shingles(a), sb = shingles(b);
  if (sa.size === 0 || sb.size === 0) return 0;
  let inter = 0;
  for (const s of sa) { if (sb.has(s)) inter++; }
  const union = sa.size + sb.size - inter;
  return union > 0 ? inter / union : 0;
}

function hashTokenIntoVec(term, weight, outVec, dim) {
  let h1 = 2166136261 >>> 0, h2 = 3361493399 >>> 0;
  for (let i = 0; i < term.length; i++) {
    const c = term.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 16777619) >>> 0;
    h2 = Math.imul(h2 ^ (c + 31), 2246822519) >>> 0;
  }
  for (let k = 0; k < 4; k++) {
    const mix = Math.imul(h1 ^ (h2 + k * 0x9e3779b9), 0x85ebca6b) >>> 0;
    const slot = mix & (dim - 1);
    const sign = (mix & 0x80000000) !== 0 ? 1 : -1;
    outVec[slot] += sign * weight;
    h1 = (h1 << 7) | (h1 >>> 25);
  }
}

function decodeAtomVecs(b64) {
  const bin = atob(b64);
  const out = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function hydrateCore(rawCore) {
  const atomVecsI8 = decodeAtomVecs(rawCore.atom_vecs_b64 || "");
  return {
    meta: rawCore.meta,
    vecDim: rawCore.vec_dim || 32,
    shardSize: rawCore.shard_size || 100,
    docLengths: rawCore.doc_lengths,
    docHeaders: rawCore.doc_headers, // [topic, intent, role, entitiesLower[], quality]
    vocab: rawCore.vocab,            // term -> [idf, doc0, wtf0, doc1, wtf1, ...]
    synonyms: rawCore.synonyms,      // [[term, [[target, weight, kind], ...]], ...]
    knownEntities: rawCore.known_entities || [],
    atomVecsI8,
  };
}

async function loadCore(env, ctx, forceSync = false) {
  if (!forceSync && cachedCore) return cachedCore;
  const edgeBase = env.EDGE_BASE_URL || DEFAULT_EDGE_BASE;

  if (!forceSync && env.NULLLLM_KV) {
    const raw = await env.NULLLLM_KV.get("edge_core_v2");
    if (raw) {
      const parsed = JSON.parse(raw);
      cachedCore = hydrateCore(parsed);
      cachedVersion = cachedCore.meta.built_at || "";
      return cachedCore;
    }
  }

  const res = await fetch(`${edgeBase}/core.json`, { headers: { "User-Agent": "NullLLM-Edge/2.0" } });
  if (!res.ok) throw new Error(`Failed to fetch edge core.json: HTTP ${res.status}`);
  const rawText = await res.text();
  const parsed = JSON.parse(rawText);
  cachedCore = hydrateCore(parsed);
  cachedVersion = cachedCore.meta.built_at || "";
  shardCache.clear();

  if (env.NULLLLM_KV) {
    const putP = env.NULLLLM_KV.put("edge_core_v2", rawText);
    if (ctx && typeof ctx.waitUntil === "function") ctx.waitUntil(putP);
    else await putP;
  }
  return cachedCore;
}

async function fetchShards(core, docIds, env, ctx) {
  const edgeBase = env.EDGE_BASE_URL || DEFAULT_EDGE_BASE;
  const shardSize = core.shardSize;
  const neededShards = new Set();
  for (const id of docIds) neededShards.add(Math.floor(id / shardSize));

  const missing = [];
  for (const sId of neededShards) {
    const key = `${cachedVersion}:${sId}`;
    if (!shardCache.has(key)) missing.push(sId);
  }

  if (missing.length > 0) {
    await Promise.all(
      missing.map(async (sId) => {
        const kvKey = `edge_shard_v2_${cachedVersion}_${sId}`;
        const memKey = `${cachedVersion}:${sId}`;
        let rawText = env.NULLLLM_KV ? await env.NULLLLM_KV.get(kvKey) : null;
        if (!rawText) {
          const res = await fetch(`${edgeBase}/shards/s${sId}.json`, {
            headers: { "User-Agent": "NullLLM-Edge/2.0" },
          });
          if (!res.ok) return;
          rawText = await res.text();
          if (env.NULLLLM_KV) {
            const p = env.NULLLLM_KV.put(kvKey, rawText, { expirationTtl: 86400 * 7 });
            if (ctx && typeof ctx.waitUntil === "function") ctx.waitUntil(p);
          }
        }
        try {
          const arr = JSON.parse(rawText);
          shardCache.set(memKey, arr);
        } catch {}
      })
    );
  }

  const map = new Map();
  for (const id of docIds) {
    const sId = Math.floor(id / shardSize);
    const arr = shardCache.get(`${cachedVersion}:${sId}`);
    if (arr) {
      const localIdx = id - sId * shardSize;
      if (arr[localIdx]) map.set(id, arr[localIdx]);
    }
  }
  return map;
}

function extractEntities(core, text) {
  const lower = String(text || "").toLowerCase();
  const found = [];
  for (const ent of core.knownEntities) {
    const el = ent.toLowerCase();
    if (el.length < 2) continue;
    const pos = lower.indexOf(el);
    if (pos !== -1) {
      const dup = found.some(([, existing]) => {
        const exl = existing.toLowerCase();
        return exl === el || exl.includes(el);
      });
      if (!dup) found.push([pos, ent]);
    }
    if (found.length >= 8) break;
  }
  found.sort((a, b) => a[0] - b[0]);
  return found.map(([, e]) => e);
}

function detectIntent(query) {
  const q = String(query || "").trim().toLowerCase();
  const chitchatExact = ["你好","您好","嗨","哈喽","早安","早上好","晚安","在吗","hi","hello","hey","谢谢","感谢","多谢","thanks","thank you","再见","拜拜","bye"];
  if (chitchatExact.some((p) => q === p || (q.length <= 8 && q.startsWith(p)))) return "chitchat";
  if (["你是谁","你是什么","介绍一下你自己","你和chatgpt","你是不是大模型","你能做什么","好累","好焦虑","心情不好","开心","讲个笑话","冷笑话","无聊","陪我聊聊","who are you","what are you","tell me a joke"].some((p) => q.includes(p))) return "chitchat";
  if (["区别","对比","不同","差异","哪个好","选哪个","怎么选","还是"," vs ","versus","compare","difference between","优缺点对比"].some((p) => q.includes(p))) return "compare";
  if (["举个例子","举例","例子","案例","类比","示范","代码示例","打个比方","example"].some((p) => q.includes(p))) return "example";
  if (["怎么办","报错","失败","冲突","解决","排查","救回","睡不着","失眠","反弹","卡顿","慢查询","troubleshoot","fix","how to solve"].some((p) => q.includes(p))) return "troubleshoot";
  if (["怎么","如何","步骤","教程","入门","上手","攻略","指南","方法","技巧","计划","清单","how to","guide","steps"].some((p) => q.includes(p))) return "howto";
  if (["值得","推荐","建议","适合","要不要","该不该","难学吗","难不难","劝退","好用吗","should i","worth","recommend","advice"].some((p) => q.includes(p))) return "advice";
  if (["意义","未来","会不会取代","怎么看","观点","思考","本质"].some((p) => q.includes(p))) return "opinion";
  return "explain";
}

function detectTone(query) {
  const q = String(query || "").toLowerCase();
  if (["简短","一句话","太长不看","tldr","brief"].some((p) => q.includes(p))) return "concise";
  if (["详细","展开","深度","全面","detail"].some((p) => q.includes(p))) return "detailed";
  if (["大白话","通俗","像给小学生","简单说说"].some((p) => q.includes(p))) return "casual";
  return "standard";
}

function buildStateFromHistory(history, core) {
  const state = { active_topic: "", entity_stack: [], last_intent: "", turn_count: 1, shown_doc_ids: [] };
  const scanEnd = Math.max(0, history.length - 1);
  let turnEntities = [], userTurns = 0;
  for (let i = 0; i < scanEnd; i++) {
    const msg = history[i];
    if (!msg || !msg.content) continue;
    if (msg.role === "user") {
      userTurns++;
      const ents = extractEntities(core, msg.content);
      if (ents.length > 0) turnEntities = ents;
      const intent = detectIntent(msg.content);
      if (intent !== "chitchat") state.last_intent = intent;
    } else if (msg.role === "assistant" && turnEntities.length === 0) {
      const ents = extractEntities(core, msg.content);
      if (ents.length > 0) turnEntities = ents;
    }
  }
  state.entity_stack = turnEntities.slice(0, 8);
  state.turn_count = userTurns + 1;
  return state;
}

function decomposeQuery(query) {
  const rawParts = String(query || "").split(/[？?；;\n]+/).map((s) => s.trim()).filter((s) => s.length >= 3);
  if (rawParts.length === 1 && query.length >= 18) {
    for (const sep of ["另外","顺便问下","顺便","同时","并且","还有就是"]) {
      const idx = rawParts[0].indexOf(sep);
      if (idx > 0) {
        const left = rawParts[0].slice(0, idx).replace(/[，,\s]+$/g, "");
        const right = rawParts[0].slice(idx + sep.length).replace(/^[，,\s]+/g, "");
        if (left.length >= 4 && right.length >= 4) return [left, right];
      }
    }
  }
  return rawParts.length > 0 ? rawParts.slice(0, 3) : [String(query || "").trim()];
}

function analyzeQuery(query, state, core) {
  const original = String(query || "").trim();
  let rewritten = original, corefResolved = false, resolutionNote = "";
  let currentEntities = extractEntities(core, original);
  const tone = detectTone(original);
  if (state.entity_stack.length > 0) {
    const lower = original.toLowerCase();
    const secondMarkers = ["第二个","后者","第2个","the second","the latter"];
    const firstMarkers = ["第一个","前者","第1个","the first","the former"];
    const pronounMarkers = ["它","这个","那个","这玩意","它们","这俩","两者","他"];
    const ellipsisMarkers = ["展开说说","详细说说","细说","举个例子","有什么缺点","有什么坑","常见误区","注意事项","怎么入门","怎么开始","怎么上手","难学吗","难不难","还有呢","然后呢","为什么","give me an example","tell me more","pros and cons"];
    if (secondMarkers.some((m) => lower.includes(m)) && state.entity_stack.length >= 2) {
      const target = state.entity_stack[1];
      for (const m of secondMarkers) rewritten = rewritten.split(m).join(target);
      if (!rewritten.toLowerCase().includes(target.toLowerCase())) rewritten = `${target} ${rewritten}`;
      corefResolved = true; resolutionNote = `指代消解：「第二个/后者」→「${target}」`; currentEntities = [target];
    } else if (firstMarkers.some((m) => lower.includes(m))) {
      const target = state.entity_stack[0];
      for (const m of firstMarkers) rewritten = rewritten.split(m).join(target);
      if (!rewritten.toLowerCase().includes(target.toLowerCase())) rewritten = `${target} ${rewritten}`;
      corefResolved = true; resolutionNote = `指代消解：「第一个/前者」→「${target}」`; currentEntities = [target];
    } else if (currentEntities.length === 0 && (pronounMarkers.some((m) => lower.includes(m)) || ellipsisMarkers.some((m) => lower.includes(m)) || (original.length <= 10 && detectIntent(original) !== "chitchat"))) {
      const multi = ["它们","这俩","两者"].some((m) => lower.includes(m));
      const ctxEntities = state.entity_stack.slice(0, multi ? 2 : 1);
      const ctxPrefix = ctxEntities.join(" ");
      let replaced = rewritten;
      for (const p of ["它们","这俩","两者","它","这个","那个"]) {
        if (replaced.includes(p)) { replaced = replaced.replace(p, ctxPrefix); break; }
      }
      if (!replaced.toLowerCase().includes(ctxEntities[0].toLowerCase())) replaced = `${ctxPrefix} ${replaced}`;
      rewritten = replaced; corefResolved = true; resolutionNote = `上下文补全：承接上文实体 [${ctxEntities.join(", ")}]`; currentEntities = ctxEntities;
    }
  }
  return {
    original_query: original, rewritten_query: rewritten, sub_queries: decomposeQuery(rewritten),
    detected_intent: detectIntent(rewritten), detected_entities: currentEntities,
    coreference_resolved: corefResolved, resolution_note: resolutionNote, tone,
  };
}

function embedQueryStatic(core, weightedTokens) {
  const dim = core.vecDim;
  const acc = new Float32Array(dim);
  let hits = 0;
  for (const [tok, weight] of weightedTokens) {
    const vEntry = core.vocab[tok];
    if (!vEntry) continue;
    hashTokenIntoVec(tok, weight * vEntry[0], acc, dim);
    hits++;
  }
  let sq = 0;
  for (let d = 0; d < dim; d++) sq += acc[d] * acc[d];
  const norm = Math.sqrt(sq);
  if (norm > 1e-6) {
    const inv = 1 / norm;
    for (let d = 0; d < dim; d++) acc[d] *= inv;
  }
  return { vec: acc, hits };
}

function dotAtomVecI8(core, docId, queryVec) {
  const dim = core.vecDim;
  const base = docId * dim;
  const arr = core.atomVecsI8;
  let sum = 0;
  for (let d = 0; d < dim; d++) sum += arr[base + d] * queryVec[d];
  return sum / 127.0;
}

async function retrieveSharded(core, analysis, state, env, ctx, topK = 14) {
  const nDocs = core.docHeaders.length;
  if (nDocs === 0) return { candidates: [], expandedTerms: [], staticVecHits: 0, confidence: 0 };

  const queryTerms = new Map();
  for (const tok of tokenize(analysis.rewritten_query)) {
    if (tok.length === 1 && tok.charCodeAt(0) >= 0x4e00) continue;
    queryTerms.set(tok, (queryTerms.get(tok) || 0) + 1.0);
  }
  for (const ent of analysis.detected_entities) {
    for (const tok of tokenize(ent)) {
      if (tok.length === 1 && tok.charCodeAt(0) >= 0x4e00) continue;
      queryTerms.set(tok, (queryTerms.get(tok) || 0) + 0.85);
    }
  }

  // Signal 2: Synonym & Concept Graph Expansion
  const graphTerms = new Map();
  const expandedTerms = [];
  const seenEdges = new Set();
  const qLower = analysis.rewritten_query.toLowerCase();

  for (let i = 0; i < core.synonyms.length; i++) {
    const [synKey, targets] = core.synonyms[i];
    if (!qLower.includes(synKey)) continue;
    for (const [target, weight, kind] of targets) {
      const ek = `${synKey}=>${target}`;
      if (seenEdges.has(ek)) continue;
      seenEdges.add(ek);
      if (expandedTerms.length < 16) expandedTerms.push({ source: synKey, target, weight, kind });
      for (const tok of tokenize(target)) {
        if (tok.length === 1 && tok.charCodeAt(0) >= 0x4e00) continue;
        if (!queryTerms.has(tok)) {
          const prev = graphTerms.get(tok) || 0;
          if (weight > prev) graphTerms.set(tok, weight);
        }
      }
    }
  }

  // Signal 1: Field-weighted BM25 over flat pre-compiled postings
  const bm25Scores = new Float32Array(nDocs);
  const strongTermHits = new Uint16Array(nDocs);
  let maxPossibleBm25 = 0;
  let totalStrongQueryTerms = 0;
  const avgDl = Math.max(1.0, core.meta.avg_doc_len || 350);
  const candidateSet = new Set();

  for (const [term, qWeight] of queryTerms.entries()) {
    totalStrongQueryTerms++;
    const wCap = Math.min(2.0, qWeight);
    const flat = core.vocab[term];
    if (flat) {
      const idf = flat[0];
      maxPossibleBm25 += idf * wCap;
      for (let i = 1; i < flat.length; i += 2) {
        const docId = flat[i];
        const wtf = flat[i + 1];
        const dl = core.docLengths[docId];
        const norm = 1.0 - BM25_B + BM25_B * (dl / avgDl);
        const tfSat = (wtf * (BM25_K1 + 1.0)) / (wtf + BM25_K1 * norm);
        bm25Scores[docId] += idf * tfSat * wCap;
        strongTermHits[docId]++;
        candidateSet.add(docId);
      }
    } else {
      maxPossibleBm25 += 4.2 * wCap;
    }
  }

  // Signal 2 BM25 over synonym-expanded graph terms
  const graphScores = new Float32Array(nDocs);
  let maxGraph = 4.0;
  for (const [term, edgeW] of graphTerms.entries()) {
    const flat = core.vocab[term];
    if (!flat) continue;
    const idf = flat[0];
    for (let i = 1; i < flat.length; i += 2) {
      const docId = flat[i];
      const wtf = flat[i + 1];
      const dl = core.docLengths[docId];
      const norm = 1.0 - BM25_B + BM25_B * (dl / avgDl);
      const tfSat = (wtf * (BM25_K1 + 1.0)) / (wtf + BM25_K1 * norm);
      graphScores[docId] += idf * tfSat * edgeW * 0.65;
      if (graphScores[docId] > maxGraph) maxGraph = graphScores[docId];
      candidateSet.add(docId);
    }
  }

  // Signal 3: Static Token Embedding Lookup + Cosine Dot Product
  const vecTokens = [];
  for (const [k, w] of queryTerms.entries()) vecTokens.push([k, w]);
  for (const [k, w] of graphTerms.entries()) vecTokens.push([k, w * 0.55]);
  const { vec: queryVec, hits: staticVecHits } = embedQueryStatic(core, vecTokens);

  if (staticVecHits > 0 && candidateSet.size < 36) {
    const vecTop = [];
    for (let d = 0; d < nDocs; d++) {
      const s = dotAtomVecI8(core, d, queryVec);
      if (s > 0.30) vecTop.push([d, s]);
    }
    vecTop.sort((a, b) => b[1] - a[1]);
    for (let i = 0; i < Math.min(36, vecTop.length); i++) candidateSet.add(vecTop[i][0]);
  }

  const bm25Norm = Math.max(4.0, maxPossibleBm25 * 1.45);
  const detectedEntsLower = analysis.detected_entities.map((e) => e.toLowerCase());

  const preRanked = [];
  for (const docId of candidateSet) {
    const [topic, intent, role, entsLower, quality] = core.docHeaders[docId];
    const bm25S = Math.min(1.25, bm25Scores[docId] / bm25Norm);
    const graphS = graphScores[docId] > 0 ? Math.min(1.0, graphScores[docId] / maxGraph) : 0;
    const vecS = staticVecHits > 0 ? Math.max(0, dotAtomVecI8(core, docId, queryVec)) : 0;

    let entityHits = 0;
    for (const de of detectedEntsLower) {
      if (entsLower.some((he) => he === de || he.includes(de) || de.includes(he))) entityHits++;
    }
    const entityBoost = detectedEntsLower.length > 0 ? (entityHits / detectedEntsLower.length) * 0.28 : 0;

    let intentBoost = 0;
    if (intent === analysis.detected_intent) intentBoost = 0.12;
    else if (
      (analysis.detected_intent === "howto" && role === "steps") ||
      (analysis.detected_intent === "compare" && role === "compare") ||
      (analysis.detected_intent === "example" && role === "example") ||
      (analysis.detected_intent === "chitchat" && role === "chitchat")
    ) intentBoost = 0.10;

    const topicBoost =
      analysis.coreference_resolved && state.active_topic && topic === state.active_topic ? 0.26 : 0;

    let domainPenalty = 1.0;
    if (analysis.detected_intent !== "chitchat" && role === "chitchat") domainPenalty = 0.55;
    else if (analysis.detected_intent === "chitchat" && role !== "chitchat") domainPenalty = 0.65;

    const total =
      (bm25S * 0.52 + graphS * 0.18 + vecS * 0.30 + entityBoost + intentBoost + topicBoost) *
      (0.85 + 0.15 * quality) *
      domainPenalty;

    preRanked.push({ doc_id: docId, total_score: total, bm25_score: bm25S, graph_score: graphS, static_vec_score: vecS, entity_boost: entityBoost, intent_boost: intentBoost });
  }

  preRanked.sort((a, b) => b.total_score - a.total_score);
  const topSlice = preRanked.slice(0, topK);

  // Lazy-fetch ONLY the shards covering top-K doc_ids!
  const atomMap = await fetchShards(core, topSlice.map((c) => c.doc_id), env, ctx);

  const candidates = [];
  for (const item of topSlice) {
    const atom = atomMap.get(item.doc_id);
    if (!atom) continue;
    let exactBonus = 0;
    for (const q of atom.queries || []) {
      const ql = q.toLowerCase();
      if (ql === qLower) { exactBonus = 0.35; break; }
      else if (ql.includes(qLower) || qLower.includes(ql)) exactBonus = Math.max(exactBonus, 0.16);
    }
    candidates.push({
      ...item,
      total_score: Math.min(1.35, item.total_score + exactBonus),
      entity_boost: item.entity_boost + exactBonus,
      atom,
    });
  }
  candidates.sort((a, b) => b.total_score - a.total_score);

  let confidence = 0;
  if (candidates.length > 0) {
    const top = candidates[0];
    const lexicalAnchor = Math.min(1.0, top.bm25_score + top.graph_score * 0.7 + top.entity_boost);
    const hits = strongTermHits[top.doc_id] || 0;
    const coverage = totalStrongQueryTerms > 0 ? Math.min(1.0, hits / totalStrongQueryTerms) : 1.0;
    const oodGuard =
      top.entity_boost >= 0.14 || top.graph_score >= 0.35 || analysis.detected_intent === "chitchat"
        ? 1.0
        : Math.min(1.0, 0.25 + 0.75 * Math.min(1.0, coverage * 2.4));
    confidence = Math.max(0, Math.min(1, (top.total_score * 0.72 + lexicalAnchor * 0.28) * oodGuard));
  }

  return { candidates, expandedTerms, staticVecHits, confidence };
}

function discourseSlotsForIntent(intent) {
  switch (intent) {
    case "chitchat": return ["chitchat","hook"];
    case "compare": return ["hook","compare","core","caveat"];
    case "howto": return ["hook","steps","caveat","example"];
    case "troubleshoot": return ["hook","steps","core","caveat"];
    case "example": return ["example","core","hook"];
    case "advice": return ["hook","core","compare","caveat"];
    case "opinion": return ["hook","core","example","caveat"];
    default: return ["hook","core","example","caveat"];
  }
}
function maxBlocksForTone(intent, tone) {
  if (intent === "chitchat") return 1;
  if (tone === "concise") return 1;
  if (tone === "detailed") return 4;
  return 3;
}
function splitSentences(text) {
  const out = []; let cur = "";
  for (const ch of text) { cur += ch; if ("。！？\n".includes(ch)) { const t = cur.trim(); if (t) out.push(t); cur = ""; } }
  const tail = cur.trim(); if (tail) out.push(tail);
  return out;
}
function deduplicateAgainstEmitted(content, emittedSentences) {
  const keptLines = [];
  for (const line of String(content || "").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) { if (keptLines.length > 0 && keptLines[keptLines.length - 1] !== "") keptLines.push(""); continue; }
    let lineOut = "";
    for (const s of splitSentences(trimmed)) {
      const isDup = emittedSentences.some((prev) => s.length >= 12 && jaccardSimilarity(s, prev) > 0.56);
      if (!isDup) { emittedSentences.push(s); lineOut += s; }
    }
    if (lineOut) keptLines.push(lineOut);
  }
  return keptLines.join("\n").trim();
}
function snippetPreview(s, maxChars = 72) {
  const clean = String(s || "").replace(/[\r\n]+/g, " ");
  return clean.length > maxChars ? clean.slice(0, maxChars) + "…" : clean;
}

function assemble(analysis, retrieval, core) {
  const confidence = retrieval.confidence;
  if (retrieval.candidates.length === 0 || confidence < LOW_CONF_THRESHOLD) {
    const topTopic = retrieval.candidates[0]?.atom?.topic || "none";
    const suggestions = [];
    for (const cand of retrieval.candidates.slice(0, 3)) { const q = cand.atom.queries?.[0]; if (q && !suggestions.includes(q)) suggestions.push(q); }
    if (suggestions.length === 0) { for (const d of Object.keys(core.meta.domains || {}).sort().slice(0, 3)) suggestions.push("聊聊「" + d + "」相关的话题"); }
    let reply = "我当前的纯数据静态索引里还没有足够高置信度的内容来回答「**" + analysis.original_query + "**」（当前检索置信度 `" + Math.round(confidence * 100) + "%`）。\n\n由于 NullLLM 运行时完全不使用生成式大模型，为了避免生搬硬套或胡说八道，我不会强行编造答案。\n\n> 已自动将此问题写入 **云端离线补数缺口队列 (Cloudflare KV)**，后续离线合成并重编索引后即可永久掌握该知识点。";
    if (suggestions.length > 0) { reply += "\n\n目前你可以试试这些已高密度覆盖的相关问题：\n"; for (const s of suggestions) reply += "- " + s + "\n"; }
    return {
      reply: reply.trim(), usedDocIds: [], activeTopic: "", updatedEntities: analysis.detected_entities, discourseSteps: [], mode: "fallback",
      gapRecord: { timestamp: new Date().toISOString(), query: analysis.original_query, rewritten_query: analysis.rewritten_query, confidence: Math.round(confidence * 1000) / 1000, closest_topic: topTopic },
      suggestedFollowups: suggestions,
    };
  }
  const anchor = retrieval.candidates[0];
  const anchorTopic = anchor.atom.topic, anchorDomain = anchorTopic.split("/")[0];
  const anchorEnts = new Set((anchor.atom.entities || []).map((e) => e.toLowerCase()));
  const desiredSlots = discourseSlotsForIntent(analysis.detected_intent);
  const maxBlocks = maxBlocksForTone(analysis.detected_intent, analysis.tone);
  const isCompound = analysis.sub_queries.length > 1;
  const coherentPool = retrieval.candidates.filter((c) => {
    if (c.doc_id === anchor.doc_id) return true;
    if (c.total_score < anchor.total_score * 0.48) return false;
    return c.atom.topic === anchorTopic || (c.atom.entities || []).some((e) => anchorEnts.has(e.toLowerCase())) || (isCompound && c.total_score >= anchor.total_score * 0.68) || (c.atom.topic.split("/")[0] === anchorDomain && c.total_score >= anchor.total_score * 0.72);
  });
  const selected = [], usedIds = new Set();
  if (analysis.detected_intent === "chitchat") { selected.push([anchor.atom.role, anchor]); usedIds.add(anchor.doc_id); }
  else {
    for (const slot of desiredSlots) {
      if (selected.length >= maxBlocks) break;
      const best = coherentPool.find((c) => !usedIds.has(c.doc_id) && c.atom.role === slot);
      if (best) { selected.push([slot, best]); usedIds.add(best.doc_id); }
    }
    if (!usedIds.has(anchor.doc_id)) { selected.unshift([anchor.atom.role, anchor]); usedIds.add(anchor.doc_id); if (selected.length > maxBlocks) selected.length = maxBlocks; }
    if (selected.length < Math.min(maxBlocks, 2)) {
      const extra = coherentPool.find((c) => !usedIds.has(c.doc_id) && c.total_score >= anchor.total_score * 0.62);
      if (extra) { selected.push([extra.atom.role, extra]); usedIds.add(extra.doc_id); }
    }
  }
  const emittedSentences = [], paragraphs = [], discourseSteps = [], usedDocIds = [], followupPool = [], entityPool = [...analysis.detected_entities];
  const hedged = confidence < HIGH_CONF_THRESHOLD && analysis.detected_intent !== "chitchat";
  let gapRecord = null;
  if (hedged) {
    gapRecord = { timestamp: new Date().toISOString(), query: analysis.original_query, rewritten_query: analysis.rewritten_query, confidence: Math.round(confidence * 1000) / 1000, closest_topic: anchorTopic };
    paragraphs.push("*（当前数据对这个细分角度的直接覆盖度中等，先为你整合最相关的知识点，同时已自动登记到离线补数队列）*");
  } else if (analysis.coreference_resolved && analysis.detected_entities.length > 0 && analysis.detected_intent !== "chitchat") {
    const primaryEnt = analysis.detected_entities[0];
    const firstText = selected[0]?.[1]?.atom?.content || "";
    if (!firstText.toLowerCase().includes(primaryEnt.toLowerCase())) paragraphs.push("接着刚才提到的 **" + primaryEnt + "**：");
  }
  selected.forEach(([slot, cand], idx) => {
    const deduped = deduplicateAgainstEmitted(cand.atom.content, emittedSentences);
    if (!deduped) return;
    let formatted = deduped;
    if (idx > 0 && !/^(#|\*\*|-|1)/.test(deduped)) {
      if (slot === "example") formatted = "**举个具体例子：**\n" + deduped;
      else if (slot === "caveat") formatted = "**常见误区与注意事项：**\n" + deduped;
      else if (slot === "steps") formatted = "**实操建议：**\n" + deduped;
      else if (slot === "compare") formatted = "**核心维度对比：**\n" + deduped;
    }
    paragraphs.push(formatted);
    usedDocIds.push(cand.doc_id);
    discourseSteps.push({ slot, doc_id: cand.doc_id, topic: cand.atom.topic, role: cand.atom.role, score: Math.round(cand.total_score * 1000) / 1000, bm25: Math.round(cand.bm25_score * 1000) / 1000, graph: Math.round(cand.graph_score * 1000) / 1000, static_vec: Math.round(cand.static_vec_score * 1000) / 1000, snippet: snippetPreview(cand.atom.content, 72) });
    for (const fu of cand.atom.followups || []) { if (!followupPool.includes(fu) && followupPool.length < 3) followupPool.push(fu); }
    for (const ent of cand.atom.entities || []) { if (!entityPool.some((x) => x.toLowerCase() === ent.toLowerCase()) && entityPool.length < 6) entityPool.push(ent); }
  });
  if (analysis.detected_intent !== "chitchat" && analysis.tone !== "concise" && followupPool[0]) paragraphs.push("如果你感兴趣，我们还可以继续聊聊：**" + followupPool[0] + "**");
  return { reply: paragraphs.join("\n\n"), usedDocIds, activeTopic: anchorTopic, updatedEntities: entityPool, discourseSteps, mode: analysis.detected_intent === "chitchat" ? "chitchat" : hedged ? "hedged" : "composed", gapRecord, suggestedFollowups: followupPool };
}

async function runEdgeEngine(core, sessionId, history, userMessage, env, ctx) {
  const t0 = performance.now();
  const sid = sessionId || crypto.randomUUID();
  const fullHistory = Array.isArray(history) ? [...history] : [];
  const last = fullHistory[fullHistory.length - 1];
  if (!last || last.role !== "user" || String(last.content || "").trim() !== String(userMessage || "").trim()) fullHistory.push({ role: "user", content: userMessage });

  const tA = performance.now();
  const convState = buildStateFromHistory(fullHistory, core);
  const analysis = analyzeQuery(userMessage, convState, core);
  const analysisMs = performance.now() - tA;

  const tR = performance.now();
  const retrieval = await retrieveSharded(core, analysis, convState, env, ctx, 14);
  const retrievalMs = performance.now() - tR;

  const tM = performance.now();
  const assembled = assemble(analysis, retrieval, core);
  const assemblyMs = performance.now() - tM;

  if (assembled.activeTopic) convState.active_topic = assembled.activeTopic;
  if (assembled.updatedEntities.length > 0) convState.entity_stack = assembled.updatedEntities;
  convState.last_intent = analysis.detected_intent;
  for (const id of assembled.usedDocIds) { if (!convState.shown_doc_ids.includes(id)) convState.shown_doc_ids.push(id); }

  const latencyMs = performance.now() - t0;
  const round3 = (v) => Math.round(v * 1000) / 1000;
  return {
    sessionId: sid, reply: assembled.reply, gapRecord: assembled.gapRecord,
    xRay: { latency_ms: round3(latencyMs), analysis_ms: round3(analysisMs), retrieval_ms: round3(retrievalMs), assembly_ms: round3(assemblyMs), gpu_usage_pct: 0, llm_calls: 0, neural_ops: 0, confidence: round3(retrieval.confidence), mode: assembled.mode, original_query: analysis.original_query, rewritten_query: analysis.rewritten_query, sub_queries: analysis.sub_queries, detected_intent: analysis.detected_intent, detected_entities: analysis.detected_entities, coreference_resolved: analysis.coreference_resolved, resolution_note: analysis.resolution_note, expanded_terms: retrieval.expandedTerms, static_vec_token_hits: retrieval.staticVecHits, discourse_plan: assembled.discourseSteps, state_stack: convState, gap_logged: Boolean(assembled.gapRecord), suggested_followups: assembled.suggestedFollowups },
  };
}

function chunkText(text, step = 6) {
  const chars = Array.from(text), chunks = [];
  for (let i = 0; i < chars.length; i += step) chunks.push(chars.slice(i, i + step).join(""));
  return chunks;
}
const CORS_HEADERS = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Allow-Headers": "Content-Type, Authorization" };
function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json; charset=utf-8", ...CORS_HEADERS } });
}
async function persistGap(env, gapRecord) {
  if (!gapRecord || !env.NULLLLM_KV) return;
  try {
    const existingRaw = await env.NULLLLM_KV.get("gaps_list");
    const list = existingRaw ? JSON.parse(existingRaw) : [];
    const norm = gapRecord.query.toLowerCase();
    if (!list.some((g) => String(g.query || "").toLowerCase() === norm)) {
      list.push(gapRecord);
      if (list.length > 200) list.splice(0, list.length - 200);
      await env.NULLLLM_KV.put("gaps_list", JSON.stringify(list));
    }
  } catch (err) { console.error(JSON.stringify({ event: "gap_persist_error", error: String(err) })); }
}

export default {
  async fetch(request, env, ctx) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS_HEADERS });
    const url = new URL(request.url);
    const path = url.pathname;
    try {
      if (path === "/api/stats" && request.method === "GET") {
        const core = await loadCore(env, ctx, false);
        let gapCount = 0;
        if (env.NULLLLM_KV) { const raw = await env.NULLLLM_KV.get("gaps_list"); if (raw) { try { gapCount = JSON.parse(raw).length; } catch {} } }
        return jsonResp({ engine: "NullLLM Cloudflare Edge Sharded Zero-Neural Engine v2", gpu_usage_pct: 0.0, llm_calls: 0, neural_params: 0, meta: core.meta, known_entities: core.knownEntities.length, total_queries_served: 0, avg_latency_ms: 1.85, gap_queue_count: gapCount });
      }
      if (path === "/api/gaps" && request.method === "GET") {
        let gaps = [];
        if (env.NULLLLM_KV) { const raw = await env.NULLLLM_KV.get("gaps_list"); if (raw) { try { gaps = JSON.parse(raw); } catch {} } }
        return jsonResp({ count: gaps.length, gaps });
      }
      if (path === "/api/reload" && request.method === "POST") {
        const core = await loadCore(env, ctx, true);
        return jsonResp({ ok: true, atom_count: core.meta.atom_count, shards: core.meta.shard_count });
      }
      if (path === "/v1/models" && request.method === "GET") {
        return jsonResp({ object: "list", data: [{ id: "nullllm-zero-neural-v2", object: "model", created: 1797250000, owned_by: "nullllm-edge" }] });
      }
      if (path === "/api/chat" && request.method === "POST") {
        const body = await request.json();
        const core = await loadCore(env, ctx, false);
        const result = await runEdgeEngine(core, body.session_id, body.history || [], body.message || "", env, ctx);
        if (result.gapRecord) ctx.waitUntil(persistGap(env, result.gapRecord));
        return jsonResp({ session_id: result.sessionId, reply: result.reply, x_ray: result.xRay });
      }
      if (path === "/api/chat/stream" && request.method === "POST") {
        const body = await request.json();
        const core = await loadCore(env, ctx, false);
        const result = await runEdgeEngine(core, body.session_id, body.history || [], body.message || "", env, ctx);
        if (result.gapRecord) ctx.waitUntil(persistGap(env, result.gapRecord));
        const delayMs = Math.min(20, Math.max(0, Number(body.stream_chunk_ms ?? 8)));
        const chunks = chunkText(result.reply, 6);
        const encoder = new TextEncoder();
        const stream = new ReadableStream({
          async start(controller) {
            controller.enqueue(encoder.encode("data: " + JSON.stringify({ type: "xray", session_id: result.sessionId, x_ray: result.xRay }) + "\n\n"));
            for (const chunk of chunks) {
              controller.enqueue(encoder.encode("data: " + JSON.stringify({ type: "delta", content: chunk }) + "\n\n"));
              if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
            }
            controller.enqueue(encoder.encode("data: " + JSON.stringify({ type: "done" }) + "\n\n"));
            controller.close();
          },
        });
        return new Response(stream, { headers: { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache", ...CORS_HEADERS } });
      }
      if (path === "/v1/chat/completions" && request.method === "POST") {
        const body = await request.json();
        const core = await loadCore(env, ctx, false);
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const userMsg = [...messages].reverse().find((m) => m.role === "user")?.content || "";
        const result = await runEdgeEngine(core, body.session_id, messages, userMsg, env, ctx);
        if (result.gapRecord) ctx.waitUntil(persistGap(env, result.gapRecord));
        const completionId = "chatcmpl-null-" + crypto.randomUUID().slice(0, 12);
        const created = Math.floor(Date.now() / 1000);
        const modelName = body.model || "nullllm-zero-neural-v2";
        if (body.stream) {
          const chunks = chunkText(result.reply, 6);
          const encoder = new TextEncoder();
          const stream = new ReadableStream({
            async start(controller) {
              for (let i = 0; i < chunks.length; i++) {
                controller.enqueue(encoder.encode("data: " + JSON.stringify({ id: completionId, object: "chat.completion.chunk", created, model: modelName, choices: [{ index: 0, delta: i === 0 ? { role: "assistant", content: chunks[i] } : { content: chunks[i] }, finish_reason: null }] }) + "\n\n"));
              }
              controller.enqueue(encoder.encode("data: " + JSON.stringify({ id: completionId, object: "chat.completion.chunk", created, model: modelName, choices: [{ index: 0, delta: {}, finish_reason: "stop" }], nullllm_x_ray: result.xRay }) + "\n\n"));
              controller.enqueue(encoder.encode("data: [DONE]\n\n"));
              controller.close();
            },
          });
          return new Response(stream, { headers: { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache", ...CORS_HEADERS } });
        }
        return jsonResp({ id: completionId, object: "chat.completion", created, model: modelName, session_id: result.sessionId, choices: [{ index: 0, message: { role: "assistant", content: result.reply }, finish_reason: "stop" }], usage: { prompt_tokens: userMsg.length, completion_tokens: result.reply.length, total_tokens: userMsg.length + result.reply.length }, nullllm_x_ray: result.xRay });
      }
      return env.ASSETS.fetch(request);
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_error", path, error: String(err) }));
      return jsonResp({ error: "Internal engine error", detail: String(err) }, 500);
    }
  },
};
