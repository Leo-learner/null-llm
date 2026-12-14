// NullLLM Interactive Chat & X-Ray Telemetry Client (Zero framework dependencies)

const state = {
  sessionId: null,
  history: [], // { role, content, xray? }
  inspectedIdx: null,
  streaming: false,
  xrayOpen: true,
};

const el = {
  workspace: document.getElementById("workspace"),
  chatScroll: document.getElementById("chatScroll"),
  emptyState: document.getElementById("emptyState"),
  messages: document.getElementById("messages"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  btnSend: document.getElementById("btnSend"),
  btnNewChat: document.getElementById("btnNewChat"),
  btnReload: document.getElementById("btnReload"),
  btnToggleXray: document.getElementById("btnToggleXray"),
  followupBar: document.getElementById("followupBar"),
  xrayBody: document.getElementById("xrayBody"),
  xraySubtitle: document.getElementById("xraySubtitle"),
  xrayModeBadge: document.getElementById("xrayModeBadge"),
  statAtoms: document.getElementById("statAtoms"),
  statVocab: document.getElementById("statVocab"),
  statBytes: document.getElementById("statBytes"),
  statAvgMs: document.getElementById("statAvgMs"),
  statGaps: document.getElementById("statGaps"),
  gapBtnCount: document.getElementById("gapBtnCount"),
  btnViewGaps: document.getElementById("btnViewGaps"),
  gapsModal: document.getElementById("gapsModal"),
  btnCloseGaps: document.getElementById("btnCloseGaps"),
  gapsList: document.getElementById("gapsList"),
};

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Lightweight safe Markdown renderer
function renderMarkdown(md) {
  if (!md) return "";
  let text = escHtml(md);

  // Fenced code blocks
  text = text.replace(/```(\w*)\n([\s\S]*?)```/g, (_, _lang, code) => {
    return `<pre><code>${code.trimEnd()}</code></pre>`;
  });

  // Inline code
  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  // Bold & italic
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

  const lines = text.split("\n");
  let html = "";
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html += "</ul>"; inUl = false; }
    if (inOl) { html += "</ol>"; inOl = false; }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("<pre>")) {
      closeLists();
      html += line;
      continue;
    }
    const trimmed = line.trim();
    if (!trimmed) {
      closeLists();
      continue;
    }
    if (trimmed.startsWith("&gt; ")) {
      closeLists();
      html += `<blockquote>${trimmed.slice(5)}</blockquote>`;
      continue;
    }
    if (/^[-*•]\s+/.test(trimmed)) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += `<li>${trimmed.replace(/^[-*•]\s+/, "")}</li>`;
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += `<li>${trimmed.replace(/^\d+\.\s+/, "")}</li>`;
      continue;
    }
    closeLists();
    html += `<p>${trimmed}</p>`;
  }
  closeLists();
  return html;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function refreshStats() {
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    el.statAtoms.textContent = data.meta?.atom_count ?? "—";
    el.statVocab.textContent = data.meta?.vocab_size ?? "—";
    el.statBytes.textContent = formatBytes(data.meta?.index_bytes ?? 0);
    el.statAvgMs.textContent = `${(data.avg_latency_ms ?? 0).toFixed(2)} ms`;
    el.statGaps.textContent = data.gap_queue_count ?? 0;
    el.gapBtnCount.textContent = data.gap_queue_count ?? 0;
  } catch (err) {
    console.error("Failed to fetch stats", err);
  }
}

function renderXRay(trace) {
  if (!trace) return;
  el.xraySubtitle.textContent = `总耗时 ${trace.latency_ms.toFixed(2)} ms · 置信度 ${(trace.confidence * 100).toFixed(0)}%`;
  el.xrayModeBadge.textContent = trace.mode.toUpperCase();
  el.xrayModeBadge.className = `xray-mode-badge ${trace.mode}`;

  const totalT = Math.max(0.001, trace.analysis_ms + trace.retrieval_ms + trace.assembly_ms);
  const pAna = (trace.analysis_ms / totalT) * 100;
  const pRet = (trace.retrieval_ms / totalT) * 100;
  const pAsm = (trace.assembly_ms / totalT) * 100;

  const synHtml = (trace.expanded_terms || []).length
    ? `<div class="pill-list">${trace.expanded_terms
        .map(
          (e) =>
            `<span class="mini-pill syn">${escHtml(e.source)} → ${escHtml(e.target)} (${e.weight.toFixed(2)})</span>`
        )
        .join("")}</div>`
    : `<div class="kv-key">本轮未触发额外同义扩展</div>`;

  const atomsHtml = (trace.discourse_plan || []).length
    ? trace.discourse_plan
        .map(
          (s) => `
          <div class="atom-card">
            <div class="atom-head">
              <span class="atom-slot">${escHtml(s.slot)} · #${s.doc_id}</span>
              <span class="atom-score">score ${s.score.toFixed(3)}</span>
            </div>
            <div class="atom-topic">${escHtml(s.topic)}</div>
            <div class="atom-snippet">${escHtml(s.snippet)}</div>
            <div class="signal-bars">
              <div>
                BM25 ${s.bm25.toFixed(2)}
                <div class="bar-track"><div class="bar-fill bar-bm25" style="width:${Math.min(100, s.bm25 * 100)}%"></div></div>
              </div>
              <div>
                Graph ${s.graph.toFixed(2)}
                <div class="bar-track"><div class="bar-fill bar-graph" style="width:${Math.min(100, s.graph * 100)}%"></div></div>
              </div>
              <div>
                Vec ${s.static_vec.toFixed(2)}
                <div class="bar-track"><div class="bar-fill bar-vec" style="width:${Math.min(100, s.static_vec * 100)}%"></div></div>
              </div>
            </div>
          </div>`
        )
        .join("")
    : `<div class="kv-key">置信度低于阈值，已触发诚实兜底${trace.gap_logged ? "并写入缺口队列" : ""}</div>`;

  const entities = trace.state_stack?.entity_stack || [];

  el.xrayBody.innerHTML = `
    <div class="x-card">
      <div class="x-card-title">
        <span>ZERO-NEURAL PROOF</span>
        <span>STATIC VEC HITS: ${trace.static_vec_token_hits}</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-val accent">${trace.latency_ms.toFixed(2)}ms</div>
          <div class="kpi-lbl">CPU 端到端耗时</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-val">0% / 0</div>
          <div class="kpi-lbl">GPU / LLM 调用</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-val">${(trace.confidence * 100).toFixed(0)}%</div>
          <div class="kpi-lbl">检索置信度</div>
        </div>
      </div>
      <div class="timing-bar">
        <div class="t-seg-analysis" style="width:${pAna}%"></div>
        <div class="t-seg-retrieval" style="width:${pRet}%"></div>
        <div class="t-seg-assembly" style="width:${pAsm}%"></div>
      </div>
      <div class="timing-legend">
        <span>解析 ${trace.analysis_ms.toFixed(2)}ms</span>
        <span>检索 ${trace.retrieval_ms.toFixed(2)}ms</span>
        <span>拼装 ${trace.assembly_ms.toFixed(2)}ms</span>
      </div>
    </div>

    <div class="x-card">
      <div class="x-card-title">
        <span>QUERY &amp; MULTI-TURN STATE</span>
        <span>INTENT: ${escHtml(trace.detected_intent)}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">原始输入</span>
        <span class="kv-val">${escHtml(trace.original_query)}</span>
      </div>
      ${
        trace.coreference_resolved
          ? `<div class="rewrite-box"><strong>${escHtml(trace.resolution_note)}</strong><br/>改写后：${escHtml(trace.rewritten_query)}</div>`
          : ""
      }
      <div class="kv-row" style="margin-top:8px;">
        <span class="kv-key">多轮实体栈 (Entity Stack)</span>
        <div class="pill-list">
          ${
            entities.length
              ? entities.map((e, i) => `<span class="mini-pill">[${i + 1}] ${escHtml(e)}</span>`).join("")
              : `<span class="kv-key">空</span>`
          }
        </div>
      </div>
    </div>

    <div class="x-card">
      <div class="x-card-title">
        <span>SYNONYM / CONCEPT GRAPH</span>
        <span>${(trace.expanded_terms || []).length} EDGES</span>
      </div>
      ${synHtml}
    </div>

    <div class="x-card">
      <div class="x-card-title">
        <span>DISCOURSE ASSEMBLY PLAN</span>
        <span>${(trace.discourse_plan || []).length} BLOCKS</span>
      </div>
      ${atomsHtml}
    </div>
  `;
}

function renderFollowups(list) {
  el.followupBar.innerHTML = "";
  if (!list || !list.length) return;
  for (const text of list.slice(0, 3)) {
    const btn = document.createElement("button");
    btn.className = "followup-pill";
    btn.type = "button";
    btn.textContent = `↳ ${text}`;
    btn.addEventListener("click", () => sendMessage(text));
    el.followupBar.appendChild(btn);
  }
}

function renderMessages() {
  if (state.history.length > 0) {
    el.emptyState.style.display = "none";
  } else {
    el.emptyState.style.display = "block";
  }

  el.messages.innerHTML = "";
  state.history.forEach((msg, idx) => {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    if (msg.role === "assistant" && state.inspectedIdx === idx) {
      bubble.classList.add("inspected");
    }
    bubble.innerHTML =
      msg.role === "assistant"
        ? renderMarkdown(msg.content || "...")
        : escHtml(msg.content).replace(/\n/g, "<br/>");

    if (msg.role === "assistant" && msg.xray) {
      bubble.addEventListener("click", () => {
        state.inspectedIdx = idx;
        renderMessages();
        renderXRay(msg.xray);
      });
    }

    row.appendChild(bubble);

    if (msg.role === "assistant" && msg.xray) {
      const xr = msg.xray;
      const ribbon = document.createElement("div");
      ribbon.className = "msg-ribbon";
      const cls = xr.mode === "fallback" || xr.mode === "hedged" ? "warn" : "ok";
      ribbon.innerHTML = `
        <span class="ribbon-chip ${cls}">${xr.latency_ms.toFixed(2)} ms</span>
        <span class="ribbon-chip">0 GPU · 0 LLM</span>
        <span class="ribbon-chip">${(xr.discourse_plan || []).length} blocks</span>
        <span class="ribbon-chip">conf ${(xr.confidence * 100).toFixed(0)}%</span>
        ${xr.coreference_resolved ? `<span class="ribbon-chip ok">指代消解</span>` : ""}
        ${xr.gap_logged ? `<span class="ribbon-chip warn">已入补数队列</span>` : ""}
      `;
      row.appendChild(ribbon);
    }

    el.messages.appendChild(row);
  });

  el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  if (!text || state.streaming) return;

  state.streaming = true;
  el.btnSend.disabled = true;
  el.chatInput.value = "";
  el.chatInput.style.height = "auto";
  el.followupBar.innerHTML = "";

  const apiHistory = state.history.map((m) => ({ role: m.role, content: m.content }));
  state.history.push({ role: "user", content: text });
  const assistantIdx = state.history.length;
  state.history.push({ role: "assistant", content: "", xray: null });
  state.inspectedIdx = assistantIdx;
  renderMessages();

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        message: text,
        history: apiHistory,
        stream_chunk_ms: 10,
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const evt of events) {
        const line = evt.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          const payload = JSON.parse(jsonStr);
          if (payload.type === "xray") {
            state.sessionId = payload.session_id;
            state.history[assistantIdx].xray = payload.x_ray;
            renderXRay(payload.x_ray);
          } else if (payload.type === "delta") {
            state.history[assistantIdx].content += payload.content;
            renderMessages();
          } else if (payload.type === "done") {
            const xr = state.history[assistantIdx].xray;
            if (xr?.suggested_followups) {
              renderFollowups(xr.suggested_followups);
            }
          }
        } catch (e) {
          console.warn("SSE parse skip", e);
        }
      }
    }
  } catch (err) {
    state.history[assistantIdx].content = `请求引擎失败：${err.message}`;
    renderMessages();
  } finally {
    state.streaming = false;
    el.btnSend.disabled = false;
    el.chatInput.focus();
    refreshStats();
  }
}

// Event Listeners
el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(el.chatInput.value);
});

el.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(el.chatInput.value);
  }
});

el.chatInput.addEventListener("input", () => {
  el.chatInput.style.height = "auto";
  el.chatInput.style.height = Math.min(140, el.chatInput.scrollHeight) + "px";
});

document.querySelectorAll(".prompt-card").forEach((card) => {
  card.addEventListener("click", () => {
    const q = card.getAttribute("data-prompt");
    if (q) sendMessage(q);
  });
});

el.btnNewChat.addEventListener("click", () => {
  state.sessionId = null;
  state.history = [];
  state.inspectedIdx = null;
  el.followupBar.innerHTML = "";
  renderMessages();
  el.xrayModeBadge.textContent = "IDLE";
  el.xrayModeBadge.className = "xray-mode-badge";
  el.xraySubtitle.textContent = "对话已重置，状态栈已清空";
});

el.btnToggleXray.addEventListener("click", () => {
  state.xrayOpen = !state.xrayOpen;
  el.workspace.classList.toggle("xray-hidden", !state.xrayOpen);
  el.btnToggleXray.classList.toggle("active", state.xrayOpen);
  el.btnToggleXray.setAttribute("aria-pressed", String(state.xrayOpen));
});

el.btnReload.addEventListener("click", async () => {
  el.btnReload.textContent = "重载中...";
  try {
    const res = await fetch("/api/reload", { method: "POST" });
    const data = await res.json();
    el.btnReload.textContent = data.ok ? `已加载 ${data.atom_count} 块` : "重载失败";
    refreshStats();
  } catch {
    el.btnReload.textContent = "重载失败";
  }
  setTimeout(() => {
    el.btnReload.textContent = "重载索引";
  }, 1800);
});

el.btnViewGaps.addEventListener("click", async () => {
  el.gapsModal.classList.remove("hidden");
  el.gapsList.innerHTML = "<div class='kv-key'>加载中...</div>";
  try {
    const res = await fetch("/api/gaps");
    const data = await res.json();
    if (!data.gaps || !data.gaps.length) {
      el.gapsList.innerHTML = "<div class='kv-key'>当前没有待补充的知识缺口，试着问一个冷门问题触发飞轮！</div>";
      return;
    }
    el.gapsList.innerHTML = data.gaps
      .slice()
      .reverse()
      .map(
        (g) => `
        <div class="gap-item">
          <div class="gap-q">${escHtml(g.query)}</div>
          <div class="gap-meta">置信度 ${(g.confidence * 100).toFixed(0)}% · 最近邻主题: ${escHtml(g.closest_topic)} · ${escHtml(g.timestamp)}</div>
        </div>`
      )
      .join("");
  } catch (err) {
    el.gapsList.innerHTML = `<div class="kv-key">加载失败：${escHtml(err.message)}</div>`;
  }
});

el.btnCloseGaps.addEventListener("click", () => el.gapsModal.classList.add("hidden"));
el.gapsModal.addEventListener("click", (e) => {
  if (e.target === el.gapsModal) el.gapsModal.classList.add("hidden");
});

// Initial load
refreshStats();
