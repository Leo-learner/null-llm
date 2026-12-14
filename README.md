# NullLLM

> **Zero LLM · Zero GPU · Zero Neural Network Inference at Runtime**
>
> Live Demo: **https://nullllm.dkz12345.com**
>
> An open-source engineering experiment testing the theoretical and practical ceiling of **massive structured data + lightweight non-neural algorithms** to synthesize generative-AI-like open-domain conversation.

---

## Core Philosophy

1. **Offline Synthesis, Runtime Purity**: Offline pipelines use OpenCode (`opencode/muse-ember-1.1-free` with automatic fallback to `opencode-go/deepseek-v4.1-flash`) to generate dense, composable atomic knowledge blocks, paraphrase banks, concept/synonym graphs, and multi-turn follow-up trees.
2. **Zero Neural Inference at Runtime**: The Rust runtime uses **zero LLMs, zero GPUs, and zero neural networks**. Retrieval combines:
   - **BM25 Lexical Inverted Index** (word tokens + Chinese character unigrams/bigrams, field-weighted)
   - **Offline Synonym & Concept Expansion Graph** (handles colloquial phrasing & semantic bridges)
   - **Static Token Embedding Lookup & Pooling** (PPMI+SVD / FastText-style pure hash-table lookup + vector addition, zero matrix multiplication, sub-millisecond on CPU)
3. **Compositional Discourse Assembly**: Instead of rigid 1-to-1 FAQ lookup, retrieved atomic blocks (`hook`, `core`, `steps`, `compare`, `example`, `caveat`, `chitchat`) are deduplicated, reordered by intent-specific discourse plans, adapted to multi-turn conversation state, and streamed via SSE.
4. **Self-Evolving Data Flywheel**: Uncovered queries are answered transparently with closest related concepts and logged to `data/gaps.jsonl` for offline OpenCode synthesis.

---

## Project Layout

```text
null-llm/
├── engine/         # Rust zero-neural mmap runtime engine + OpenAI-compatible HTTP/SSE server
├── pipeline/       # Python offline OpenCode data synthesizer, gap filler & binary index compiler
├── web/            # Modern Chat UI with toggleable X-Ray Telemetry panel
├── eval/           # Automated benchmark & blind LLM comparison harness
└── data/
    ├── raw/        # Synthesized JSONL atomic blocks, synonym graph & taxonomy
    ├── index/      # Compiled mmap-ready binary index shards (nullllm.idx)
    └── gaps.jsonl  # Runtime knowledge-gap queue for self-evolving offline expansion
```

---

## Quick Start

### 1. Synthesize Data via OpenCode
```bash
python3 pipeline/synthesize.py --topics all --workers 4
```
*(Uses `opencode/muse-ember-1.1-free` first and automatically switches to `opencode-go/deepseek-v4.1-flash` if usage limits are hit.)*

### 2. Compile Binary `mmap` Index
```bash
python3 pipeline/build_index.py
```

### 3. Run Rust Runtime Engine + Web UI
```bash
cd engine && cargo run --release -- --index ../data/index --web ../web --port 8765
```
Open `http://127.0.0.1:8765` for the Chat UI + X-Ray panel, or call the OpenAI-compatible API at `POST http://127.0.0.1:8765/v1/chat/completions`.

### 4. Fill Knowledge Gaps (Data Flywheel)
```bash
python3 pipeline/fill_gaps.py && python3 pipeline/build_index.py
```
