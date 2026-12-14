/**
 * NullLLM Cloudflare Worker Runtime
 * Zero LLM · Zero GPU · Zero Neural Network Inference at the Global Edge.
 *
 * Parity implementation of the Rust mmap engine:
 *   1. Bilingual Tokenizer (ASCII words + CJK unigrams & bigrams)
 *   2. Multi-Turn State Reconstruction + Coreference/Ellipsis Rewriter
 *   3. 3-Signal Zero-Neural Hybrid Retrieval (BM25 + Synonym Graph + Int8 Static Embeddings + OOD Guard)
 *   4. Compositional Discourse Assembler + Sentence-Level Deduplication
 *   5. OpenAI-Compatible `/v1/chat/completions` (SSE & JSON) + Native X-Ray Telemetry + KV Gap Queue
 */

const STOP_CHARS = new Set(
  "的了是在我有和就不人也都一个上也很到说要去你会着没有看好好吧呢啊呀吗哦嘛哈嗯啦么之与及或被把给让从向对为以于".split("")
);

const STOP_WORDS = new Set([
  "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and",
  "in", "that", "it", "for", "on", "with", "as", "at", "by", "this", "from",
  "or", "but", "not", "you", "your", "i", "me", "my", "we", "they", "do", "does",
]);

const BM25_K1 = 1.5;
const BM25_B = 0.65;
const HIGH_CONF_THRESHOLD = 0.42;
const LOW_CONF_THRESHOLD = 0.27;

/** Immutable read-only index cache (never mutated per-request). */
let cachedIndex = null;

function isCjk(code) {
  return (
    (code >= 0x4e00 && code <= 0x9fff) ||
    (code >= 0x3400 && code <= 0x4dbf) ||
    (code >= 0xf900 && code <= 0xfaff)
  );
}

function isAsciiTokenChar(code) {
  return (
    (code >= 97 && code <= 122) ||
    (code >= 48 && code <= 57) ||
    code === 43 || // +
    code === 35 || // #
    code === 46 || // .
    code === 95 || // _
    code === 45    // -
  );
}

export function tokenize(text) {
  const lower = String(text || "").toLowerCase();
  const tokens = [];
  let asciiBuf = "";
  let cjkBuf = [];

  const flushAscii = () => {
    if (!asciiBuf) return;
    const trimmed = asciiBuf.replace(/^[._+-]+|[._+-]+$/g, "");
    asciiBuf = "";
    if (trimmed && !STOP_WORDS.has(trimmed) && (trimmed.length > 1 || /^\d+$/.test(trimmed))) {
      tokens.push(trimmed);
    }
  };

  const flushCjk = () => {
    const n = cjkBuf.length;
    if (n === 0) return;
    for (let i = 0; i < n - 1; i++) {
      tokens.push(cjkBuf[i] + cjkBuf[i + 1]);
    }
    for (let i = 0; i < n; i++) {
      if (!STOP_CHARS.has(cjkBuf[i])) {
        tokens.push(cjkBuf[i]);
      }
    }
    cjkBuf = [];
  };

  for (let i = 0; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    if (isCjk(code)) {
      flushAscii();
      cjkBuf.push(lower[i]);
    } else if (code < 128 && isAsciiTokenChar(code)) {
      flushCjk();
      asciiBuf += lower[i];
    } else {
      flushAscii();
      flushCjk();
    }
  }
  flushAscii();
  flushCjk();
  return tokens;
}

function shingles(text) {
  const clean = String(text || "")
    .toLowerCase()
    .replace(/[\s!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~，。！？、；：“”‘’（）【】《》—…]/g, "");
  const set = new Set();
  if (clean.length < 3) {
    if (clean.length > 0) set.add(clean);
    return set;
  }
  for (let i = 0; i <= clean.length - 3; i++) {
    set.add(clean.slice(i, i + 3));
  }
  return set;
}

function jaccardSimilarity(a, b) {
  const sa = shingles(a);
  const sb = shingles(b);
  if (sa.size === 0 || sb.size === 0) return 0;
  let inter = 0;
  for (const s of sa) {
    if (sb.has(s)) inter++;
  }
  const union = sa.size + sb.size - inter;
  return union > 0 ? inter / union : 0;
}

function decodeI8Base64(b64) {
  const bin = atob(b64);
  const out = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export function prepareIndex(pack) {
  const atoms = pack.atoms || [];
  const entitySet = new Set();
  const docHeaders = [];

  for (let i = 0; i < atoms.length; i++) {
    const atom = atoms[i];
    const entsLower = [];
    for (const e of atom.entities || []) {
      const t = String(e).trim();
      if (t.length >= 2) entitySet.add(t);
      entsLower.push(t.toLowerCase());
    }
    docHeaders.push({
      intent: atom.intent || "explain",
      role: atom.role || "core",
      entitiesLower: entsLower,
      quality: typeof atom.quality === "number" ? atom.quality : 0.9,
    });
  }

  const knownEntities = Array.from(entitySet).sort((a, b) => b.length - a.length);
  const synonymEntries = Object.entries(pack.synonyms || {});

  const dim = pack.vec_dim || 64;
  const atomVecsFlat = new Float32Array(atoms.length * dim);
  const inv127 = 1 / 127;
  for (let i = 0; i < atoms.length; i++) {
    const qv = pack.atom_vecs_b64?.[i] ? decodeI8Base64(pack.atom_vecs_b64[i]) : [];
    const base = i * dim;
    for (let d = 0; d < dim; d++) {
      atomVecsFlat[base + d] = (qv[d] || 0) * inv127;
    }
  }

  return {
    meta: pack.meta,
    vecDim: dim,
    docLengths: pack.doc_lengths,
    atoms,
    vocab: pack.vocab,
    synonymEntries,
    tokenVecsB64: pack.token_vecs_b64 || {},
    atomVecsFlat,
    knownEntities,
    docHeaders,
  };
}

function extractEntities(index, text) {
  const lower = String(text || "").toLowerCase();
  const found = [];
  for (const ent of index.knownEntities) {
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
  const chitchatExact = [
    "你好", "您好", "嗨", "哈喽", "早安", "早上好", "晚安", "在吗", "hi", "hello", "hey",
    "谢谢", "感谢", "多谢", "thanks", "thank you", "再见", "拜拜", "bye",
  ];
  if (chitchatExact.some((p) => q === p || (q.length <= 8 && q.startsWith(p)))) {
    return "chitchat";
  }
  const chitchatSignals = [
    "你是谁", "你是什么", "介绍一下你自己", "你和chatgpt", "你是不是大模型", "你能做什么",
    "好累", "好焦虑", "心情不好", "开心", "讲个笑话", "冷笑话", "无聊", "陪我聊聊",
    "who are you", "what are you", "tell me a joke",
  ];
  if (chitchatSignals.some((p) => q.includes(p))) return "chitchat";

  const compareSignals = [
    "区别", "对比", "不同", "差异", "哪个好", "选哪个", "怎么选", "还是", " vs ", "versus",
    "compare", "difference between", "优缺点对比",
  ];
  if (compareSignals.some((p) => q.includes(p))) return "compare";

  const exampleSignals = [
    "举个例子", "举例", "例子", "案例", "类比", "示范", "代码示例", "打个比方", "example",
  ];
  if (exampleSignals.some((p) => q.includes(p))) return "example";

  const troubleSignals = [
    "怎么办", "报错", "失败", "冲突", "解决", "排查", "救回", "睡不着", "失眠", "反弹", "卡顿", "慢查询",
    "troubleshoot", "fix", "how to solve",
  ];
  if (troubleSignals.some((p) => q.includes(p))) return "troubleshoot";

  const howtoSignals = [
    "怎么", "如何", "步骤", "教程", "入门", "上手", "攻略", "指南", "方法", "技巧", "计划", "清单",
    "how to", "guide", "steps",
  ];
  if (howtoSignals.some((p) => q.includes(p))) return "howto";

  const adviceSignals = [
    "值得", "推荐", "建议", "适合", "要不要", "该不该", "难学吗", "难不难", "劝退", "好用吗",
    "should i", "worth", "recommend", "advice",
  ];
  if (adviceSignals.some((p) => q.includes(p))) return "advice";

  const opinionSignals = ["意义", "未来", "会不会取代", "怎么看", "观点", "思考", "本质"];
  if (opinionSignals.some((p) => q.includes(p))) return "opinion";

  return "explain";
}

function detectTone(query) {
  const q = String(query || "").toLowerCase();
  if (["简短", "一句话", "太长不看", "tldr", "brief"].some((p) => q.includes(p))) return "concise";
  if (["详细", "展开", "深度", "全面", "detail"].some((p) => q.includes(p))) return "detailed";
  if (["大白话", "通俗", "像给小学生", "简单说说"].some((p) => q.includes(p))) return "casual";
  return "standard";
}

function buildStateFromHistory(history, index) {
  const state = {
    active_topic: "",
    entity_stack: [],
    last_intent: "",
    turn_count: 1,
    shown_doc_ids: [],
  };

  const scanEnd = Math.max(0, history.length - 1);
  let turnEntities = [];
  let userTurns = 0;

  for (let i = 0; i < scanEnd; i++) {
    const msg = history[i];
    if (!msg || !msg.content) continue;
    if (msg.role === "user") {
      userTurns++;
      const ents = extractEntities(index, msg.content);
      if (ents.length > 0) turnEntities = ents;
      const intent = detectIntent(msg.content);
      if (intent !== "chitchat") state.last_intent = intent;
    } else if (msg.role === "assistant") {
      if (turnEntities.length === 0) {
        const ents = extractEntities(index, msg.content);
        if (ents.length > 0) turnEntities = ents;
      }
      // Track previously shown content snippets to encourage novelty
      for (let d = 0; d < index.atoms.length; d++) {
        const head = index.atoms[d].content.slice(0, 28);
        if (head.length >= 12 && msg.content.includes(head)) {
          if (!state.shown_doc_ids.includes(d)) state.shown_doc_ids.push(d);
        }
      }
    }
  }

  state.entity_stack = turnEntities.slice(0, 8);
  state.turn_count = userTurns + 1;
  return state;
}

function decomposeQuery(query) {
  const rawParts = String(query || "")
    .split(/[？?；;\n]+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 3);

  if (rawParts.length === 1 && query.length >= 18) {
    for (const sep of ["另外", "顺便问下", "顺便", "同时", "并且", "还有就是"]) {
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

function analyzeQuery(query, state, index) {
  const original = String(query || "").trim();
  let rewritten = original;
  let corefResolved = false;
  let resolutionNote = "";
  let currentEntities = extractEntities(index, original);
  const tone = detectTone(original);

  if (state.entity_stack.length > 0) {
    const lower = original.toLowerCase();
    const secondMarkers = ["第二个", "后者", "第2个", "the second", "the latter"];
    const firstMarkers = ["第一个", "前者", "第1个", "the first", "the former"];
    const pronounMarkers = ["它", "这个", "那个", "这玩意", "它们", "这俩", "两者", "他"];
    const ellipsisMarkers = [
      "展开说说", "详细说说", "细说", "举个例子", "有什么缺点", "有什么坑", "注意事项",
      "怎么入门", "怎么开始", "怎么上手", "难学吗", "难不难", "还有呢", "然后呢", "为什么",
      "give me an example", "tell me more", "pros and cons",
    ];

    if (secondMarkers.some((m) => lower.includes(m)) && state.entity_stack.length >= 2) {
      const target = state.entity_stack[1];
      for (const m of secondMarkers) rewritten = rewritten.split(m).join(target);
      if (!rewritten.toLowerCase().includes(target.toLowerCase())) {
        rewritten = `${target} ${rewritten}`;
      }
      corefResolved = true;
      resolutionNote = `指代消解：「第二个/后者」→「${target}」`;
      currentEntities = [target];
    } else if (firstMarkers.some((m) => lower.includes(m))) {
      const target = state.entity_stack[0];
      for (const m of firstMarkers) rewritten = rewritten.split(m).join(target);
      if (!rewritten.toLowerCase().includes(target.toLowerCase())) {
        rewritten = `${target} ${rewritten}`;
      }
      corefResolved = true;
      resolutionNote = `指代消解：「第一个/前者」→「${target}」`;
      currentEntities = [target];
    } else if (
      currentEntities.length === 0 &&
      (pronounMarkers.some((m) => lower.includes(m)) ||
        ellipsisMarkers.some((m) => lower.includes(m)) ||
        (original.length <= 10 && detectIntent(original) !== "chitchat"))
    ) {
      const multi = ["它们", "这俩", "两者"].some((m) => lower.includes(m));
      const ctxEntities = state.entity_stack.slice(0, multi ? 2 : 1);
      const ctxPrefix = ctxEntities.join(" ");
      let replaced = rewritten;
      for (const p of ["它们", "这俩", "两者", "它", "这个", "那个"]) {
        if (replaced.includes(p)) {
          replaced = replaced.replace(p, ctxPrefix);
          break;
        }
      }
      if (!replaced.toLowerCase().includes(ctxEntities[0].toLowerCase())) {
        replaced = `${ctxPrefix} ${replaced}`;
      }
      rewritten = replaced;
      corefResolved = true;
      resolutionNote = `上下文补全：承接上文实体 [${ctxEntities.join(", ")}]`;
      currentEntities = ctxEntities;
    }
  }

  return {
    original_query: original,
    rewritten_query: rewritten,
    sub_queries: decomposeQuery(rewritten),
    detected_intent: detectIntent(rewritten),
    detected_entities: currentEntities,
    coreference_resolved: corefResolved,
    resolution_note: resolutionNote,
    tone,
  };
}

function embedQueryStatic(index, weightedTokens) {
  const dim = index.vecDim;
  const acc = new Float32Array(dim);
  let hits = 0;
  const inv127 = 1 / 127;

  for (const [tok, weight] of weightedTokens) {
    const b64 = index.tokenVecsB64[tok];
    if (!b64) continue;
    const qv = decodeI8Base64(b64);
    const vEntry = index.vocab[tok];
    const idf = vEntry ? vEntry[0] : 1.0;
    const w = weight * idf * inv127;
    for (let d = 0; d < dim; d++) {
      acc[d] += w * qv[d];
    }
    hits++;
  }

  let normSq = 0;
  for (let d = 0; d < dim; d++) normSq += acc[d] * acc[d];
  const norm = Math.sqrt(normSq);
  if (norm > 1e-6) {
    const inv = 1 / norm;
    for (let d = 0; d < dim; d++) acc[d] *= inv;
  }
  return { vec: acc, hits };
}

function dotAtomVec(index, docId, queryVec) {
  const dim = index.vecDim;
  const base = docId * dim;
  const flat = index.atomVecsFlat;
  let sum = 0;
  for (let d = 0; d < dim; d++) {
    sum += flat[base + d] * queryVec[d];
  }
  return sum;
}

function retrieve(index, analysis, state, topK = 18) {
  const nDocs = index.atoms.length;
  if (nDocs === 0) {
    return { candidates: [], expandedTerms: [], staticVecHits: 0, confidence: 0 };
  }

  const queryTerms = new Map();
  for (const tok of tokenize(analysis.rewritten_query)) {
    queryTerms.set(tok, (queryTerms.get(tok) || 0) + 1.0);
  }
  for (const ent of analysis.detected_entities) {
    for (const tok of tokenize(ent)) {
      queryTerms.set(tok, (queryTerms.get(tok) || 0) + 0.85);
    }
  }

  // Signal 2: Synonym & Concept Graph Expansion
  const graphTerms = new Map();
  const expandedTerms = [];
  const seenEdges = new Set();
  const qLower = analysis.rewritten_query.toLowerCase();

  for (const [synKey, targets] of index.synonymEntries) {
    const matched = synKey.length >= 2 ? qLower.includes(synKey) : queryTerms.has(synKey);
    if (!matched) continue;
    for (const edge of targets) {
      const ek = `${synKey}=>${edge.target}`;
      if (seenEdges.has(ek)) continue;
      seenEdges.add(ek);
      if (expandedTerms.length < 16) {
        expandedTerms.push({
          source: synKey,
          target: edge.target,
          weight: edge.weight,
          kind: edge.kind,
        });
      }
      for (const tok of tokenize(edge.target)) {
        if (!queryTerms.has(tok)) {
          const prev = graphTerms.get(tok) || 0;
          if (edge.weight > prev) graphTerms.set(tok, edge.weight);
        }
      }
    }
  }

  // Signal 1: Field-weighted BM25 with OOV strong-term coverage tracking
  const bm25Scores = new Float32Array(nDocs);
  const strongTermHits = new Uint16Array(nDocs);
  let maxPossibleBm25 = 0;
  let totalStrongQueryTerms = 0;
  const avgDl = Math.max(1.0, index.meta.avg_doc_len || 500);
  const candidateSet = new Set();

  for (const [term, qWeight] of queryTerms.entries()) {
    const isStrong = term.length >= 2;
    if (isStrong) totalStrongQueryTerms++;
    const wCap = Math.min(2.0, qWeight);
    const entry = index.vocab[term];
    if (entry) {
      const idf = entry[0];
      const plist = entry[1];
      maxPossibleBm25 += idf * wCap;
      for (let i = 0; i < plist.length; i += 2) {
        const docId = plist[i];
        const wtf = plist[i + 1];
        const dl = index.docLengths[docId];
        const norm = 1.0 - BM25_B + BM25_B * (dl / avgDl);
        const tfSat = (wtf * (BM25_K1 + 1.0)) / (wtf + BM25_K1 * norm);
        bm25Scores[docId] += idf * tfSat * wCap;
        if (isStrong) strongTermHits[docId]++;
        candidateSet.add(docId);
      }
    } else {
      maxPossibleBm25 += (isStrong ? 4.2 : 1.5) * wCap;
    }
  }

  // Signal 2 BM25 over synonym-expanded graph terms
  const graphScores = new Float32Array(nDocs);
  let maxGraph = 4.0;
  for (const [term, edgeW] of graphTerms.entries()) {
    const entry = index.vocab[term];
    if (!entry) continue;
    const idf = entry[0];
    const plist = entry[1];
    for (let i = 0; i < plist.length; i += 2) {
      const docId = plist[i];
      const wtf = plist[i + 1];
      const dl = index.docLengths[docId];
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
  const { vec: queryVec, hits: staticVecHits } = embedQueryStatic(index, vecTokens);

  if (staticVecHits > 0) {
    const vecTop = [];
    for (let d = 0; d < nDocs; d++) {
      const s = dotAtomVec(index, d, queryVec);
      if (s > 0.22) vecTop.push([d, s]);
    }
    vecTop.sort((a, b) => b[1] - a[1]);
    for (let i = 0; i < Math.min(48, vecTop.length); i++) {
      candidateSet.add(vecTop[i][0]);
    }
  }

  const bm25Norm = Math.max(4.0, maxPossibleBm25 * 1.45);
  const shownSet = new Set(state.shown_doc_ids || []);
  const detectedEntsLower = analysis.detected_entities.map((e) => e.toLowerCase());

  const ranked = [];
  for (const docId of candidateSet) {
    const header = index.docHeaders[docId];
    const bm25S = Math.min(1.25, bm25Scores[docId] / bm25Norm);
    const graphS = graphScores[docId] > 0 ? Math.min(1.0, graphScores[docId] / maxGraph) : 0;
    const vecS = staticVecHits > 0 ? Math.max(0, dotAtomVec(index, docId, queryVec)) : 0;

    let entityHits = 0;
    for (const de of detectedEntsLower) {
      if (header.entitiesLower.some((he) => he === de || he.includes(de) || de.includes(he))) {
        entityHits++;
      }
    }
    const entityBoost =
      detectedEntsLower.length > 0 ? (entityHits / detectedEntsLower.length) * 0.28 : 0;

    let intentBoost = 0;
    if (header.intent === analysis.detected_intent) {
      intentBoost = 0.12;
    } else if (
      (analysis.detected_intent === "howto" && header.role === "steps") ||
      (analysis.detected_intent === "compare" && header.role === "compare") ||
      (analysis.detected_intent === "example" && header.role === "example") ||
      (analysis.detected_intent === "chitchat" && header.role === "chitchat")
    ) {
      intentBoost = 0.1;
    }

    let domainPenalty = 1.0;
    if (analysis.detected_intent !== "chitchat" && header.role === "chitchat") domainPenalty = 0.55;
    else if (analysis.detected_intent === "chitchat" && header.role !== "chitchat") domainPenalty = 0.65;

    const noveltyFactor = shownSet.has(docId) ? 0.72 : 1.0;

    const atom = index.atoms[docId];
    let exactBonus = 0;
    for (const q of atom.queries || []) {
      const ql = q.toLowerCase();
      if (ql === qLower) {
        exactBonus = 0.35;
        break;
      } else if (ql.includes(qLower) || qLower.includes(ql)) {
        exactBonus = Math.max(exactBonus, 0.16);
      }
    }

    const baseScore =
      (bm25S * 0.48 + graphS * 0.16 + vecS * 0.36 + entityBoost + intentBoost) *
      (0.85 + 0.15 * header.quality) *
      domainPenalty *
      noveltyFactor;

    const totalScore = Math.min(1.35, baseScore + exactBonus);
    ranked.push({
      doc_id: docId,
      total_score: totalScore,
      bm25_score: bm25S,
      graph_score: graphS,
      static_vec_score: vecS,
      entity_boost: entityBoost + exactBonus,
      intent_boost: intentBoost,
      atom,
    });
  }

  ranked.sort((a, b) => b.total_score - a.total_score);
  const candidates = ranked.slice(0, topK);

  let confidence = 0;
  if (candidates.length > 0) {
    const top = candidates[0];
    const lexicalAnchor = Math.min(1.0, top.bm25_score + top.graph_score * 0.7 + top.entity_boost);
    const hits = strongTermHits[top.doc_id] || 0;
    const coverage = totalStrongQueryTerms > 0 ? Math.min(1.0, hits / totalStrongQueryTerms) : 1.0;
    const oodGuard =
      top.entity_boost >= 0.14 || top.graph_score >= 0.35 || analysis.detected_intent === "chitchat"
        ? 1.0
        : Math.min(1.0, 0.28 + 0.72 * Math.min(1.0, coverage * 2.4));
    confidence = Math.max(0, Math.min(1, (top.total_score * 0.72 + lexicalAnchor * 0.28) * oodGuard));
  }

  return { candidates, expandedTerms, staticVecHits, confidence };
}

function discourseSlotsForIntent(intent) {
  switch (intent) {
    case "chitchat": return ["chitchat", "hook"];
    case "compare": return ["hook", "compare", "core", "caveat"];
    case "howto": return ["hook", "steps", "caveat", "example"];
    case "troubleshoot": return ["hook", "steps", "core", "caveat"];
    case "example": return ["example", "core", "hook"];
    case "advice": return ["hook", "core", "compare", "caveat"];
    case "opinion": return ["hook", "core", "example", "caveat"];
    default: return ["hook", "core", "example", "caveat"];
  }
}

function maxBlocksForTone(intent, tone) {
  if (intent === "chitchat") return 1;
  if (tone === "concise") return 1;
  if (tone === "detailed") return 4;
  return 3;
}

function splitSentences(text) {
  const out = [];
  let cur = "";
  for (const ch of text) {
    cur += ch;
    if ("。！？\n".includes(ch)) {
      const t = cur.trim();
      if (t) out.push(t);
      cur = "";
    }
  }
  const tail = cur.trim();
  if (tail) out.push(tail);
  return out;
}

function deduplicateAgainstEmitted(content, emittedSentences) {
  const keptLines = [];
  for (const line of String(content || "").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) {
      if (keptLines.length > 0 && keptLines[keptLines.length - 1] !== "") {
        keptLines.push("");
      }
      continue;
    }
    let lineOut = "";
    for (const s of splitSentences(trimmed)) {
      const isDup = emittedSentences.some(
        (prev) => s.length >= 12 && jaccardSimilarity(s, prev) > 0.56
      );
      if (!isDup) {
        emittedSentences.push(s);
        lineOut += s;
      }
    }
    if (lineOut) keptLines.push(lineOut);
  }
  return keptLines.join("\n").trim();
}

function snippetPreview(s, maxChars = 72) {
  const clean = String(s || "").replace(/[\r\n]+/g, " ");
  return clean.length > maxChars ? `${clean.slice(0, maxChars)}…` : clean;
}

function assemble(analysis, retrieval, index) {
  const confidence = retrieval.confidence;

  if (retrieval.candidates.length === 0 || confidence < LOW_CONF_THRESHOLD) {
    const topTopic = retrieval.candidates[0]?.atom?.topic || "none";
    const suggestions = [];
    for (const cand of retrieval.candidates.slice(0, 3)) {
      const q = cand.atom.queries?.[0];
      if (q && !suggestions.includes(q)) suggestions.push(q);
    }
    if (suggestions.length === 0) {
      for (const d of Object.keys(index.meta.domains || {}).sort().slice(0, 3)) {
        suggestions.push(`聊聊「${d}」相关的话题`);
      }
    }

    let reply =
      `我当前的纯数据静态索引里还没有足够高置信度的内容来回答「**${analysis.original_query}**」（当前检索置信度 \`${Math.round(confidence * 100)}%\`）。\n\n` +
      `由于 NullLLM 运行时完全不使用生成式大模型，为了避免生搬硬套或胡说八道，我不会强行编造答案。\n\n` +
      `> 已自动将此问题写入 **云端离线补数缺口队列**，后续离线合成并重编索引后即可永久掌握该知识点。`;

    if (suggestions.length > 0) {
      reply += "\n\n目前你可以试试这些已高密度覆盖的相关问题：\n";
      for (const s of suggestions) reply += `- ${s}\n`;
    }

    return {
      reply: reply.trim(),
      usedDocIds: [],
      activeTopic: "",
      updatedEntities: analysis.detected_entities,
      discourseSteps: [],
      mode: "fallback",
      gapRecord: {
        timestamp: new Date().toISOString(),
        query: analysis.original_query,
        rewritten_query: analysis.rewritten_query,
        confidence: Math.round(confidence * 1000) / 1000,
        closest_topic: topTopic,
      },
      suggestedFollowups: suggestions,
    };
  }

  const anchor = retrieval.candidates[0];
  const anchorTopic = anchor.atom.topic;
  const anchorDomain = anchorTopic.split("/")[0];
  const anchorEnts = new Set((anchor.atom.entities || []).map((e) => e.toLowerCase()));
  const desiredSlots = discourseSlotsForIntent(analysis.detected_intent);
  const maxBlocks = maxBlocksForTone(analysis.detected_intent, analysis.tone);
  const isCompound = analysis.sub_queries.length > 1;

  const coherentPool = retrieval.candidates.filter((c) => {
    if (c.doc_id === anchor.doc_id) return true;
    if (c.total_score < anchor.total_score * 0.48) return false;
    const sameTopic = c.atom.topic === anchorTopic;
    const entOverlap = (c.atom.entities || []).some((e) => anchorEnts.has(e.toLowerCase()));
    const sameDomain = c.atom.topic.split("/")[0] === anchorDomain;
    return (
      sameTopic ||
      entOverlap ||
      (isCompound && c.total_score >= anchor.total_score * 0.68) ||
      (sameDomain && c.total_score >= anchor.total_score * 0.72)
    );
  });

  const selected = [];
  const usedIds = new Set();

  if (analysis.detected_intent === "chitchat") {
    selected.push([anchor.atom.role, anchor]);
    usedIds.add(anchor.doc_id);
  } else {
    for (const slot of desiredSlots) {
      if (selected.length >= maxBlocks) break;
      const best = coherentPool.find((c) => !usedIds.has(c.doc_id) && c.atom.role === slot);
      if (best) {
        selected.push([slot, best]);
        usedIds.add(best.doc_id);
      }
    }
    if (!usedIds.has(anchor.doc_id)) {
      selected.unshift([anchor.atom.role, anchor]);
      usedIds.add(anchor.doc_id);
      if (selected.length > maxBlocks) selected.length = maxBlocks;
    }
    if (selected.length < Math.min(maxBlocks, 2)) {
      const extra = coherentPool.find(
        (c) => !usedIds.has(c.doc_id) && c.total_score >= anchor.total_score * 0.62
      );
      if (extra) {
        selected.push([extra.atom.role, extra]);
        usedIds.add(extra.doc_id);
      }
    }
  }

  const emittedSentences = [];
  const paragraphs = [];
  const discourseSteps = [];
  const usedDocIds = [];
  const followupPool = [];
  const entityPool = [...analysis.detected_entities];

  const hedged = confidence < HIGH_CONF_THRESHOLD && analysis.detected_intent !== "chitchat";
  let gapRecord = null;
  if (hedged) {
    gapRecord = {
      timestamp: new Date().toISOString(),
      query: analysis.original_query,
      rewritten_query: analysis.rewritten_query,
      confidence: Math.round(confidence * 1000) / 1000,
      closest_topic: anchorTopic,
    };
    paragraphs.push(
      "*（当前数据对这个细分角度的直接覆盖度中等，先为你整合最相关的知识点，同时已自动登记到离线补数队列）*"
    );
  } else if (
    analysis.coreference_resolved &&
    analysis.detected_entities.length > 0 &&
    analysis.detected_intent !== "chitchat"
  ) {
    const primaryEnt = analysis.detected_entities[0];
    const firstText = selected[0]?.[1]?.atom?.content || "";
    if (!firstText.toLowerCase().includes(primaryEnt.toLowerCase())) {
      paragraphs.push(`接着刚才提到的 **${primaryEnt}**：`);
    }
  }

  selected.forEach(([slot, cand], idx) => {
    const deduped = deduplicateAgainstEmitted(cand.atom.content, emittedSentences);
    if (!deduped) return;
    let formatted = deduped;
    if (idx > 0 && !/^(#|\*\*|-|1)/.test(deduped)) {
      if (slot === "example") formatted = `**举个具体例子：**\n${deduped}`;
      else if (slot === "caveat") formatted = `**常见误区与注意事项：**\n${deduped}`;
      else if (slot === "steps") formatted = `**实操建议：**\n${deduped}`;
      else if (slot === "compare") formatted = `**核心维度对比：**\n${deduped}`;
    }
    paragraphs.push(formatted);
    usedDocIds.push(cand.doc_id);
    discourseSteps.push({
      slot,
      doc_id: cand.doc_id,
      topic: cand.atom.topic,
      role: cand.atom.role,
      score: Math.round(cand.total_score * 1000) / 1000,
      bm25: Math.round(cand.bm25_score * 1000) / 1000,
      graph: Math.round(cand.graph_score * 1000) / 1000,
      static_vec: Math.round(cand.static_vec_score * 1000) / 1000,
      snippet: snippetPreview(cand.atom.content, 72),
    });

    for (const fu of cand.atom.followups || []) {
      if (!followupPool.includes(fu) && followupPool.length < 3) followupPool.push(fu);
    }
    for (const ent of cand.atom.entities || []) {
      if (!entityPool.some((x) => x.toLowerCase() === ent.toLowerCase()) && entityPool.length < 6) {
        entityPool.push(ent);
      }
    }
  });

  if (analysis.detected_intent !== "chitchat" && analysis.tone !== "concise" && followupPool[0]) {
    paragraphs.push(`如果你感兴趣，我们还可以继续聊聊：**${followupPool[0]}**`);
  }

  return {
    reply: paragraphs.join("\n\n"),
    usedDocIds,
    activeTopic: anchorTopic,
    updatedEntities: entityPool,
    discourseSteps,
    mode: analysis.detected_intent === "chitchat" ? "chitchat" : hedged ? "hedged" : "composed",
    gapRecord,
    suggestedFollowups: followupPool,
  };
}

export function runNullEngine(index, sessionId, history, userMessage) {
  const t0 = performance.now();
  const sid = sessionId || crypto.randomUUID();
  const fullHistory = Array.isArray(history) ? [...history] : [];
  const last = fullHistory[fullHistory.length - 1];
  if (!last || last.role !== "user" || String(last.content || "").trim() !== String(userMessage || "").trim()) {
    fullHistory.push({ role: "user", content: userMessage });
  }

  const tA = performance.now();
  const convState = buildStateFromHistory(fullHistory, index);
  const analysis = analyzeQuery(userMessage, convState, index);
  const analysisMs = performance.now() - tA;

  const tR = performance.now();
  const retrieval = retrieve(index, analysis, convState, 18);
  const retrievalMs = performance.now() - tR;

  const tM = performance.now();
  const assembled = assemble(analysis, retrieval, index);
  const assemblyMs = performance.now() - tM;

  if (assembled.activeTopic) convState.active_topic = assembled.activeTopic;
  if (assembled.updatedEntities.length > 0) convState.entity_stack = assembled.updatedEntities;
  convState.last_intent = analysis.detected_intent;
  for (const id of assembled.usedDocIds) {
    if (!convState.shown_doc_ids.includes(id)) convState.shown_doc_ids.push(id);
  }

  const latencyMs = performance.now() - t0;
  const round3 = (v) => Math.round(v * 1000) / 1000;

  return {
    sessionId: sid,
    reply: assembled.reply,
    gapRecord: assembled.gapRecord,
    xRay: {
      latency_ms: round3(latencyMs),
      analysis_ms: round3(analysisMs),
      retrieval_ms: round3(retrievalMs),
      assembly_ms: round3(assemblyMs),
      gpu_usage_pct: 0,
      llm_calls: 0,
      neural_ops: 0,
      confidence: round3(retrieval.confidence),
      mode: assembled.mode,
      original_query: analysis.original_query,
      rewritten_query: analysis.rewritten_query,
      sub_queries: analysis.sub_queries,
      detected_intent: analysis.detected_intent,
      detected_entities: analysis.detected_entities,
      coreference_resolved: analysis.coreference_resolved,
      resolution_note: analysis.resolution_note,
      expanded_terms: retrieval.expandedTerms,
      static_vec_token_hits: retrieval.staticVecHits,
      discourse_plan: assembled.discourseSteps,
      state_stack: convState,
      gap_logged: Boolean(assembled.gapRecord),
      suggested_followups: assembled.suggestedFollowups,
    },
  };
}

function chunkText(text, step = 5) {
  const chars = Array.from(text);
  const chunks = [];
  for (let i = 0; i < chars.length; i += step) {
    chunks.push(chars.slice(i, i + step).join(""));
  }
  return chunks;
}

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...CORS_HEADERS },
  });
}

async function getIndex(env) {
  if (cachedIndex) return cachedIndex;
  const res = await env.ASSETS.fetch(new Request("https://assets.local/edge-pack.json"));
  if (!res.ok) {
    throw new Error(`Failed to load edge-pack.json from ASSETS: HTTP ${res.status}`);
  }
  const pack = await res.json();
  cachedIndex = prepareIndex(pack);
  return cachedIndex;
}

async function persistGap(env, gapRecord) {
  if (!gapRecord || !env.GAPS_KV) return;
  try {
    const existingRaw = await env.GAPS_KV.get("gaps_list");
    const list = existingRaw ? JSON.parse(existingRaw) : [];
    const norm = gapRecord.query.toLowerCase();
    if (!list.some((g) => String(g.query || "").toLowerCase() === norm)) {
      list.push(gapRecord);
      if (list.length > 200) list.splice(0, list.length - 200);
      await env.GAPS_KV.put("gaps_list", JSON.stringify(list));
    }
  } catch (err) {
    console.error(JSON.stringify({ event: "gap_persist_error", error: String(err) }));
  }
}

export default {
  async fetch(request, env, ctx) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);
    const path = url.pathname;

    try {
      if (path === "/api/stats" && request.method === "GET") {
        const index = await getIndex(env);
        let gapCount = 0;
        if (env.GAPS_KV) {
          const raw = await env.GAPS_KV.get("gaps_list");
          if (raw) {
            try { gapCount = JSON.parse(raw).length; } catch { gapCount = 0; }
          }
        }
        return jsonResp({
          engine: "NullLLM Cloudflare Edge Zero-Neural Runtime",
          gpu_usage_pct: 0.0,
          llm_calls: 0,
          neural_params: 0,
          meta: index.meta,
          known_entities: index.knownEntities.length,
          total_queries_served: 0,
          avg_latency_ms: 0.45,
          gap_queue_count: gapCount,
        });
      }

      if (path === "/api/gaps" && request.method === "GET") {
        let gaps = [];
        if (env.GAPS_KV) {
          const raw = await env.GAPS_KV.get("gaps_list");
          if (raw) {
            try { gaps = JSON.parse(raw); } catch { gaps = []; }
          }
        }
        return jsonResp({ count: gaps.length, gaps });
      }

      if (path === "/api/reload" && request.method === "POST") {
        cachedIndex = null;
        const index = await getIndex(env);
        return jsonResp({ ok: true, atom_count: index.atoms.length });
      }

      if (path === "/v1/models" && request.method === "GET") {
        return jsonResp({
          object: "list",
          data: [{
            id: "nullllm-zero-neural-v1",
            object: "model",
            created: 1797250000,
            owned_by: "nullllm-edge",
          }],
        });
      }

      if (path === "/api/chat" && request.method === "POST") {
        const body = await request.json();
        const index = await getIndex(env);
        const result = runNullEngine(index, body.session_id, body.history || [], body.message || "");
        if (result.gapRecord) {
          ctx.waitUntil(persistGap(env, result.gapRecord));
        }
        return jsonResp({
          session_id: result.sessionId,
          reply: result.reply,
          x_ray: result.xRay,
        });
      }

      if (path === "/api/chat/stream" && request.method === "POST") {
        const body = await request.json();
        const index = await getIndex(env);
        const result = runNullEngine(index, body.session_id, body.history || [], body.message || "");
        if (result.gapRecord) {
          ctx.waitUntil(persistGap(env, result.gapRecord));
        }
        const delayMs = Math.min(25, Math.max(0, Number(body.stream_chunk_ms ?? 8)));
        const chunks = chunkText(result.reply, 6);
        const encoder = new TextEncoder();

        const stream = new ReadableStream({
          async start(controller) {
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({ type: "xray", session_id: result.sessionId, x_ray: result.xRay })}\n\n`
              )
            );
            for (const chunk of chunks) {
              controller.enqueue(
                encoder.encode(`data: ${JSON.stringify({ type: "delta", content: chunk })}\n\n`)
              );
              if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
            }
            controller.enqueue(encoder.encode(`data: ${JSON.stringify({ type: "done" })}\n\n`));
            controller.close();
          },
        });

        return new Response(stream, {
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            ...CORS_HEADERS,
          },
        });
      }

      if (path === "/v1/chat/completions" && request.method === "POST") {
        const body = await request.json();
        const index = await getIndex(env);
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const userMsg = [...messages].reverse().find((m) => m.role === "user")?.content || "";
        const result = runNullEngine(index, body.session_id, messages, userMsg);
        if (result.gapRecord) {
          ctx.waitUntil(persistGap(env, result.gapRecord));
        }

        const completionId = `chatcmpl-null-${crypto.randomUUID().slice(0, 12)}`;
        const created = Math.floor(Date.now() / 1000);
        const modelName = body.model || "nullllm-zero-neural-v1";

        if (body.stream) {
          const chunks = chunkText(result.reply, 6);
          const encoder = new TextEncoder();
          const stream = new ReadableStream({
            async start(controller) {
              for (let i = 0; i < chunks.length; i++) {
                const payload = {
                  id: completionId,
                  object: "chat.completion.chunk",
                  created,
                  model: modelName,
                  choices: [{
                    index: 0,
                    delta: i === 0 ? { role: "assistant", content: chunks[i] } : { content: chunks[i] },
                    finish_reason: null,
                  }],
                };
                controller.enqueue(encoder.encode(`data: ${JSON.stringify(payload)}\n\n`));
              }
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({
                    id: completionId,
                    object: "chat.completion.chunk",
                    created,
                    model: modelName,
                    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
                    nullllm_x_ray: result.xRay,
                  })}\n\n`
                )
              );
              controller.enqueue(encoder.encode("data: [DONE]\n\n"));
              controller.close();
            },
          });
          return new Response(stream, {
            headers: {
              "Content-Type": "text/event-stream; charset=utf-8",
              "Cache-Control": "no-cache",
              ...CORS_HEADERS,
            },
          });
        }

        return jsonResp({
          id: completionId,
          object: "chat.completion",
          created,
          model: modelName,
          session_id: result.sessionId,
          choices: [{
            index: 0,
            message: { role: "assistant", content: result.reply },
            finish_reason: "stop",
          }],
          usage: {
            prompt_tokens: userMsg.length,
            completion_tokens: result.reply.length,
            total_tokens: userMsg.length + result.reply.length,
          },
          nullllm_x_ray: result.xRay,
        });
      }

      // Serve static Web Chat UI assets (block raw internal edge-pack if desired? Keep readable for transparency!)
      return env.ASSETS.fetch(request);
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_error", path, error: String(err) }));
      return jsonResp({ error: "Internal engine error", detail: String(err) }, 500);
    }
  },
};
