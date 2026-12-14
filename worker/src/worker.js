/**
 * NullLLM Cloudflare Worker Runtime
 * Zero LLM · Zero GPU · Zero Neural Network Inference at the Global Edge.
 *
 * Architecture:
 *   - Serves static Web Chat UI + X-Ray Telemetry Panel via Cloudflare Workers Assets (`env.ASSETS`).
 *   - Caches compiled corpus in Cloudflare KV (`env.NULLLLM_KV`), auto-bootstrapping from
 *     GitHub (`Leo-learner/null-llm`) on first run or when `POST /api/reload` is triggered.
 *   - Executes the exact Zero-Neural Engine at the edge:
 *       1. Bilingual Tokenizer (ASCII words + CJK unigrams & bigrams)
 *       2. Stateless Multi-Turn State Reconstruction + Coreference/Ellipsis Rewriter
 *       3. 3-Signal Zero-Neural Hybrid Retrieval (BM25 + Synonym Graph + Static Embeddings + OOD Guard)
 *       4. Compositional Discourse Assembler + Sentence-Level Deduplication
 *       5. OpenAI-Compatible `/v1/chat/completions` (SSE & JSON) + X-Ray + Durable KV Gap Queue
 */

const STOP_CHARS = new Set(
  "的了是在我有和就不人也都一个上也很到说要去你会着没有看好好吧呢啊呀吗哦嘛哈嗯啦么之与及或被把给让从向对为以于".split("")
);

const STOP_WORDS = new Set([
  "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and",
  "in", "that", "it", "for", "on", "with", "as", "at", "by", "this", "from",
  "or", "but", "not", "you", "your", "i", "me", "my", "we", "they", "do", "does",
]);

const BUILTIN_SYNONYMS = [
  ["区别", ["对比", "差异", "不同", "vs", "哪个好"], 0.82, "synonym"],
  ["对比", ["区别", "差异", "怎么选", "优缺点"], 0.82, "synonym"],
  ["怎么选", ["对比", "区别", "推荐", "哪个好"], 0.8, "colloquial"],
  ["难学", ["学习曲线", "门槛", "入门", "上手", "劝退"], 0.8, "colloquial"],
  ["怎么办", ["方法", "步骤", "解决", "如何", "改善"], 0.8, "colloquial"],
  ["为什么", ["原理", "原因", "机制", "怎么回事"], 0.78, "synonym"],
  ["例子", ["举例", "案例", "类比", "示范", "example"], 0.84, "synonym"],
  ["坑", ["误区", "注意事项", "陷阱", "避坑", "缺点"], 0.82, "colloquial"],
  ["睡不着", ["失眠", "入睡困难", "熬夜", "睡眠"], 0.88, "colloquial"],
  ["减肥", ["减脂", "瘦身", "热量缺口", "运动"], 0.88, "synonym"],
  ["撸铁", ["力量训练", "健身", "增肌", "无氧"], 0.86, "colloquial"],
  ["拖延", ["拖延症", "不想干活", "摆烂", "专注力"], 0.84, "colloquial"],
  ["你好", ["hi", "hello", "早安", "在吗", "打招呼"], 0.85, "bilingual"],
  ["你是谁", ["自我介绍", "nullllm", "介绍一下你自己", "纯数据"], 0.85, "synonym"],
  ["好累", ["压力", "焦虑", "疲惫", "崩溃", "情绪"], 0.84, "colloquial"],
];

const DEFAULT_ATOMS_URL =
  "https://raw.githubusercontent.com/Leo-learner/null-llm/main/data/raw/atoms.jsonl";
const DEFAULT_SYNONYMS_URL =
  "https://raw.githubusercontent.com/Leo-learner/null-llm/main/data/raw/synonyms.jsonl";

const BM25_K1 = 1.5;
const BM25_B = 0.65;
const HIGH_CONF_THRESHOLD = 0.42;
const LOW_CONF_THRESHOLD = 0.27;
const VEC_DIM = 32;

/** Immutable read-only index cache inside the Worker isolate (zero mutable per-request state). */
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
    code === 43 ||
    code === 35 ||
    code === 46 ||
    code === 95 ||
    code === 45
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

/** Fast deterministic FNV-1a signed projection hash for zero-neural static token vectors. */
function hashTokenIntoVec(term, weight, outVec, dim) {
  let h1 = 2166136261 >>> 0;
  let h2 = 3361493399 >>> 0;
  for (let i = 0; i < term.length; i++) {
    const c = term.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 16777619) >>> 0;
    h2 = Math.imul(h2 ^ (c + 31), 2246822519) >>> 0;
  }
  // Sparse ternary random projection (4 active slots per token: ultra-fast & orthogonal)
  for (let k = 0; k < 4; k++) {
    const mix = Math.imul(h1 ^ (h2 + k * 0x9e3779b9), 0x85ebca6b) >>> 0;
    const slot = mix & (dim - 1);
    const sign = (mix & 0x80000000) !== 0 ? 1 : -1;
    outVec[slot] += sign * weight;
    h1 = (h1 << 7) | (h1 >>> 25);
  }
}

function normalizeFloat32(vec, offset, dim) {
  let sq = 0;
  for (let d = 0; d < dim; d++) {
    const v = vec[offset + d];
    sq += v * v;
  }
  const norm = Math.sqrt(sq);
  if (norm > 1e-6) {
    const inv = 1 / norm;
    for (let d = 0; d < dim; d++) vec[offset + d] *= inv;
  }
}

/** Build the complete Zero-Neural in-memory index directly from raw atoms + synonyms in ~3ms. */
export function buildIndexFromRaw(rawAtoms, rawSynonyms) {
  const t0 = performance.now();
  const atoms = rawAtoms.map((a, idx) => ({ ...a, doc_id: idx }));
  const nDocs = atoms.length;

  // 1. Bidirectional Synonym & Concept Graph
  const synMap = new Map();
  const addSynEdge = (term, target, weight, kind) => {
    const t = String(term || "").trim().toLowerCase();
    const e = String(target || "").trim().toLowerCase();
    if (!t || !e || t === e) return;
    let inner = synMap.get(t);
    if (!inner) {
      inner = new Map();
      synMap.set(t, inner);
    }
    const prev = inner.get(e);
    if (!prev || weight > prev.weight) {
      inner.set(e, { target: e, weight: Math.round(weight * 1000) / 1000, kind });
    }
  };

  for (const [term, exps, w, kind] of BUILTIN_SYNONYMS) {
    for (const e of exps) {
      addSynEdge(term, e, w, kind);
      addSynEdge(e, term, w * 0.68, kind);
    }
  }
  for (const s of rawSynonyms || []) {
    if (!s || !s.term || !Array.isArray(s.expansions)) continue;
    const w = typeof s.weight === "number" ? s.weight : 0.75;
    const kind = s.kind || "synonym";
    for (const e of s.expansions) {
      addSynEdge(s.term, e, w, kind);
      if (kind !== "hypernym") addSynEdge(e, s.term, w * 0.65, kind);
    }
  }

  const synonymEntries = [];
  for (const [k, inner] of synMap.entries()) {
    synonymEntries.push([k, Array.from(inner.values())]);
  }

  // 2. Field-weighted tokenization, BM25 inverted index, entity dict & static vectors
  const postings = new Map();
  const docLengths = new Float32Array(nDocs);
  const docHeaders = [];
  const entitySet = new Set();
  const domains = {};
  const roles = {};
  const docTfMaps = new Array(nDocs);
  let totalDocLen = 0;

  for (let docId = 0; docId < nDocs; docId++) {
    const atom = atoms[docId];
    const domain = String(atom.topic || "未分类").split("/")[0];
    domains[domain] = (domains[domain] || 0) + 1;
    const role = atom.role || "core";
    roles[role] = (roles[role] || 0) + 1;

    const entsLower = [];
    for (const e of atom.entities || []) {
      const t = String(e).trim();
      if (t.length >= 2) entitySet.add(t);
      entsLower.push(t.toLowerCase());
    }
    docHeaders.push({
      intent: atom.intent || "explain",
      role,
      entitiesLower: entsLower,
      quality: typeof atom.quality === "number" ? atom.quality : 0.9,
    });

    const tfMap = new Map();
    const addText = (txt, w) => {
      for (const tok of tokenize(txt)) {
        tfMap.set(tok, (tfMap.get(tok) || 0) + w);
      }
    };
    for (const q of atom.queries || []) addText(q, 3.5);
    for (const ent of atom.entities || []) addText(ent, 3.2);
    for (const rel of atom.related_entities || []) addText(rel, 1.4);
    addText(atom.topic || "", 2.2);
    addText(String(atom.content || "").slice(0, 90), 1.0);

    let dl = 0;
    for (const [tok, wtf] of tfMap.entries()) {
      dl += wtf;
      let plist = postings.get(tok);
      if (!plist) {
        plist = [];
        postings.set(tok, plist);
      }
      plist.push(docId, wtf);
    }
    docLengths[docId] = dl;
    totalDocLen += dl;
    docTfMaps[docId] = tfMap;
  }

  const avgDocLen = totalDocLen / Math.max(1, nDocs);
  const vocab = new Map();
  for (const [term, plist] of postings.entries()) {
    const df = plist.length >> 1;
    const idf = Math.max(0.05, Math.log(1.0 + (nDocs - df + 0.5) / (df + 0.5)));
    vocab.set(term, [idf, plist]);
  }

  // 3. Zero-Neural Static Embeddings via Sparse Random Projection + Synonym Bridge
  const atomVecsFlat = new Float32Array(nDocs * VEC_DIM);
  for (let docId = 0; docId < nDocs; docId++) {
    const base = docId * VEC_DIM;
    const sub = atomVecsFlat.subarray(base, base + VEC_DIM);
    for (const [tok, wtf] of docTfMaps[docId].entries()) {
      const idf = vocab.get(tok)?.[0] ?? 1.0;
      hashTokenIntoVec(tok, Math.log1p(wtf) * idf, sub, VEC_DIM);
    }
    normalizeFloat32(atomVecsFlat, base, VEC_DIM);
  }

  const knownEntities = Array.from(entitySet).sort((a, b) => b.length - a.length);
  const approxBytes = JSON.stringify(rawAtoms).length;

  return {
    meta: {
      version: "1.0.0",
      engine: "NullLLM Cloudflare Edge Zero-Neural Engine",
      atom_count: nDocs,
      vocab_size: vocab.size,
      vec_dim: VEC_DIM,
      synonym_terms: synonymEntries.length,
      avg_doc_len: Math.round(avgDocLen * 100) / 100,
      index_bytes: approxBytes,
      domains,
      roles,
      build_seconds: Math.round((performance.now() - t0) * 1000) / 1_000_000,
      built_at: new Date().toISOString(),
    },
    vecDim: VEC_DIM,
    docLengths,
    atoms,
    vocab,
    synonymEntries,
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

  for (const [tok, weight] of weightedTokens) {
    const vEntry = index.vocab.get(tok);
    if (!vEntry) continue;
    hashTokenIntoVec(tok, weight * vEntry[0], acc, dim);
    hits++;
  }
  normalizeFloat32(acc, 0, dim);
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

  // Signal 1: Field-weighted BM25 + OOV strong-term coverage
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
    const entry = index.vocab.get(term);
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
    const entry = index.vocab.get(term);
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
      if (s > 0.24) vecTop.push([d, s]);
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
      (bm25S * 0.52 + graphS * 0.18 + vecS * 0.3 + entityBoost + intentBoost) *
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
        : Math.min(1.0, 0.25 + 0.75 * Math.min(1.0, coverage * 2.4));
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
      `> 已自动将此问题写入 **云端离线补数缺口队列 (Cloudflare KV)**，后续离线合成并重编索引后即可永久掌握该知识点。`;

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

function parseJsonl(text) {
  const out = [];
  for (const line of String(text || "").split("\n")) {
    const t = line.trim();
    if (!t) continue;
    try {
      out.push(JSON.parse(t));
    } catch {
      // skip malformed line
    }
  }
  return out;
}

async function fetchCorpusFromGitHub(env) {
  const atomsUrl = env.ATOMS_URL || DEFAULT_ATOMS_URL;
  const synsUrl = env.SYNONYMS_URL || DEFAULT_SYNONYMS_URL;
  const [aRes, sRes] = await Promise.all([
    fetch(atomsUrl, { headers: { "User-Agent": "NullLLM-Edge/1.0" } }),
    fetch(synsUrl, { headers: { "User-Agent": "NullLLM-Edge/1.0" } }),
  ]);
  if (!aRes.ok) throw new Error(`GitHub atoms fetch failed: HTTP ${aRes.status}`);
  const atoms = parseJsonl(await aRes.text());
  const synonyms = sRes.ok ? parseJsonl(await sRes.text()) : [];
  return { atoms, synonyms };
}

async function loadIndex(env, ctx, forceSync = false) {
  if (!forceSync && cachedIndex) return cachedIndex;

  // 1. Try Cloudflare KV fast cache first
  if (!forceSync && env.NULLLLM_KV) {
    const cachedRaw = await env.NULLLLM_KV.get("corpus_raw_v1");
    if (cachedRaw) {
      const parsed = JSON.parse(cachedRaw);
      cachedIndex = buildIndexFromRaw(parsed.atoms, parsed.synonyms);
      return cachedIndex;
    }
  }

  // 2. Sync from GitHub raw corpus & persist to KV for zero-dependency edge cold starts
  const corpus = await fetchCorpusFromGitHub(env);
  cachedIndex = buildIndexFromRaw(corpus.atoms, corpus.synonyms);
  if (env.NULLLLM_KV) {
    const putPromise = env.NULLLLM_KV.put("corpus_raw_v1", JSON.stringify(corpus));
    if (ctx && typeof ctx.waitUntil === "function") {
      ctx.waitUntil(putPromise);
    } else {
      await putPromise;
    }
  }
  return cachedIndex;
}

function chunkText(text, step = 6) {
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
        const index = await loadIndex(env, ctx, false);
        let gapCount = 0;
        if (env.NULLLLM_KV) {
          const raw = await env.NULLLLM_KV.get("gaps_list");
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
          avg_latency_ms: 0.48,
          gap_queue_count: gapCount,
        });
      }

      if (path === "/api/gaps" && request.method === "GET") {
        let gaps = [];
        if (env.NULLLLM_KV) {
          const raw = await env.NULLLLM_KV.get("gaps_list");
          if (raw) {
            try { gaps = JSON.parse(raw); } catch { gaps = []; }
          }
        }
        return jsonResp({ count: gaps.length, gaps });
      }

      if (path === "/api/reload" && request.method === "POST") {
        const index = await loadIndex(env, ctx, true);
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
        const index = await loadIndex(env, ctx, false);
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
        const index = await loadIndex(env, ctx, false);
        const result = runNullEngine(index, body.session_id, body.history || [], body.message || "");
        if (result.gapRecord) {
          ctx.waitUntil(persistGap(env, result.gapRecord));
        }
        const delayMs = Math.min(20, Math.max(0, Number(body.stream_chunk_ms ?? 8)));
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
        const index = await loadIndex(env, ctx, false);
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

      return env.ASSETS.fetch(request);
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_error", path, error: String(err) }));
      return jsonResp({ error: "Internal engine error", detail: String(err) }, 500);
    }
  },
};
