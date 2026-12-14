//! NullLLM HTTP/SSE Server — OpenAI-compatible API + Native X-Ray Telemetry API + Static Web UI.

mod assembler;
mod index;
mod retriever;
mod state;
mod tokenizer;

use assembler::{assemble, XRayTrace};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use clap::Parser;
use index::NullIndex;
use serde::{Deserialize, Serialize};
use state::{analyze_query, build_state_from_history, ChatMessage, ConversationState};
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use uuid::Uuid;

#[derive(Parser, Debug)]
#[command(name = "nullllm-engine", about = "NullLLM Zero-Neural Pure-Data Conversational Engine")]
struct Cli {
    /// Directory containing compiled mmap binary index files
    #[arg(long, default_value = "../data/index")]
    index: PathBuf,

    /// Directory containing Web Chat UI static files
    #[arg(long, default_value = "../web")]
    web: PathBuf,

    /// Path to runtime knowledge-gap JSONL log
    #[arg(long, default_value = "../data/gaps.jsonl")]
    gaps: PathBuf,

    /// Host to bind
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to listen on
    #[arg(long, default_value_t = 8765)]
    port: u16,
}

struct AppState {
    index: RwLock<Arc<NullIndex>>,
    index_dir: PathBuf,
    gaps_path: PathBuf,
    sessions: RwLock<HashMap<String, ConversationState>>,
    total_queries: AtomicU64,
    total_latency_us: AtomicU64,
}

impl AppState {
    fn current_index(&self) -> Arc<NullIndex> {
        self.index.read().unwrap().clone()
    }
}

// ---------- Native Chat API Types ----------

#[derive(Debug, Deserialize)]
struct NativeChatRequest {
    #[serde(default)]
    session_id: Option<String>,
    message: String,
    #[serde(default)]
    history: Vec<ChatMessage>,
    #[serde(default = "default_stream_delay")]
    stream_chunk_ms: u64,
}

fn default_stream_delay() -> u64 {
    12
}

#[derive(Debug, Serialize)]
struct NativeChatResponse {
    session_id: String,
    reply: String,
    x_ray: XRayTrace,
}

// ---------- OpenAI-Compatible API Types ----------

#[derive(Debug, Deserialize)]
struct OpenAiChatRequest {
    #[serde(default = "default_model_name")]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    session_id: Option<String>,
}

fn default_model_name() -> String {
    "nullllm-zero-neural-v1".to_string()
}

// ---------- Core Execution Pipeline ----------

fn run_engine(
    app: &AppState,
    session_id: Option<String>,
    history: Vec<ChatMessage>,
    user_message: &str,
) -> (String, String, XRayTrace) {
    let t_total = Instant::now();
    let idx = app.current_index();
    let sid = session_id.unwrap_or_else(|| Uuid::new_v4().to_string());

    // 1. State reconstruction + Coreference/Intent/Sub-query analysis
    let t_analysis = Instant::now();
    let prior_state = {
        let map = app.sessions.read().unwrap();
        map.get(&sid).cloned()
    };
    let mut full_history = history;
    if full_history
        .last()
        .map(|m| m.role != "user" || m.content.trim() != user_message.trim())
        .unwrap_or(true)
    {
        full_history.push(ChatMessage {
            role: "user".to_string(),
            content: user_message.to_string(),
        });
    }
    let mut conv_state = build_state_from_history(&full_history, prior_state.as_ref(), &idx);
    let analysis = analyze_query(user_message, &conv_state, &idx);
    let analysis_ms = t_analysis.elapsed().as_secs_f64() * 1000.0;

    // 2. 3-Signal Zero-Neural Hybrid Retrieval
    let t_ret = Instant::now();
    let retrieval = retriever::retrieve(&idx, &analysis, &conv_state, 18);
    let retrieval_ms = t_ret.elapsed().as_secs_f64() * 1000.0;

    // 3. Compositional Discourse Assembly
    let t_asm = Instant::now();
    let assembled = assemble(&analysis, &retrieval, &conv_state, &idx, &app.gaps_path);
    let assembly_ms = t_asm.elapsed().as_secs_f64() * 1000.0;

    // 4. Update persistent session state stack
    if !assembled.active_topic.is_empty() {
        conv_state.active_topic = assembled.active_topic.clone();
    }
    if !assembled.updated_entities.is_empty() {
        conv_state.entity_stack = assembled.updated_entities.clone();
    }
    conv_state.last_intent = analysis.detected_intent.clone();
    for doc_id in &assembled.used_doc_ids {
        if !conv_state.shown_doc_ids.contains(doc_id) {
            conv_state.shown_doc_ids.push(*doc_id);
        }
    }
    if conv_state.shown_doc_ids.len() > 64 {
        let drain_n = conv_state.shown_doc_ids.len() - 64;
        conv_state.shown_doc_ids.drain(0..drain_n);
    }
    {
        let mut map = app.sessions.write().unwrap();
        map.insert(sid.clone(), conv_state.clone());
    }

    let total_elapsed = t_total.elapsed();
    let latency_ms = total_elapsed.as_secs_f64() * 1000.0;
    app.total_queries.fetch_add(1, Ordering::Relaxed);
    app.total_latency_us
        .fetch_add(total_elapsed.as_micros() as u64, Ordering::Relaxed);

    let trace = XRayTrace {
        latency_ms: (latency_ms * 1000.0).round() / 1000.0,
        analysis_ms: (analysis_ms * 1000.0).round() / 1000.0,
        retrieval_ms: (retrieval_ms * 1000.0).round() / 1000.0,
        assembly_ms: (assembly_ms * 1000.0).round() / 1000.0,
        gpu_usage_pct: 0.0,
        llm_calls: 0,
        neural_ops: 0,
        confidence: (retrieval.confidence * 1000.0).round() / 1000.0,
        mode: assembled.mode,
        original_query: analysis.original_query,
        rewritten_query: analysis.rewritten_query,
        sub_queries: analysis.sub_queries,
        detected_intent: analysis.detected_intent,
        detected_entities: analysis.detected_entities,
        coreference_resolved: analysis.coreference_resolved,
        resolution_note: analysis.resolution_note,
        expanded_terms: retrieval.expanded_terms,
        static_vec_token_hits: retrieval.static_vec_token_hits,
        discourse_plan: assembled.discourse_steps,
        state_stack: conv_state,
        gap_logged: assembled.gap_logged,
        suggested_followups: assembled.suggested_followups,
    };

    (sid, assembled.reply, trace)
}

/// Split reply into natural UTF-8 chunks (4-7 chars) for smooth SSE typewriter streaming.
fn chunk_reply(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let step = 5.min(chars.len() - i);
        chunks.push(chars[i..i + step].iter().collect());
        i += step;
    }
    chunks
}

// ---------- Route Handlers ----------

async fn handle_native_chat(
    State(app): State<Arc<AppState>>,
    Json(req): Json<NativeChatRequest>,
) -> Json<NativeChatResponse> {
    let (sid, reply, trace) = run_engine(&app, req.session_id, req.history, &req.message);
    Json(NativeChatResponse {
        session_id: sid,
        reply,
        x_ray: trace,
    })
}

async fn handle_native_chat_stream(
    State(app): State<Arc<AppState>>,
    Json(req): Json<NativeChatRequest>,
) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
    let (sid, reply, trace) = run_engine(&app, req.session_id, req.history, &req.message);
    let chunks = chunk_reply(&reply);
    let delay = req.stream_chunk_ms.min(40);

    let stream = async_stream(sid, chunks, trace, delay);
    Sse::new(stream).keep_alive(KeepAlive::default())
}

fn async_stream(
    sid: String,
    chunks: Vec<String>,
    trace: XRayTrace,
    delay_ms: u64,
) -> impl futures::Stream<Item = Result<Event, Infallible>> {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
    tokio::spawn(async move {
        let meta_evt = serde_json::json!({
            "type": "xray",
            "session_id": sid,
            "x_ray": trace,
        });
        let _ = tx
            .send(Ok(Event::default().data(meta_evt.to_string())))
            .await;

        for chunk in chunks {
            let delta = serde_json::json!({
                "type": "delta",
                "content": chunk,
            });
            if tx
                .send(Ok(Event::default().data(delta.to_string())))
                .await
                .is_err()
            {
                return;
            }
            if delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            }
        }
        let done = serde_json::json!({ "type": "done" });
        let _ = tx.send(Ok(Event::default().data(done.to_string()))).await;
    });
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

async fn handle_openai_chat(
    State(app): State<Arc<AppState>>,
    Json(req): Json<OpenAiChatRequest>,
) -> Response {
    let user_msg = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();

    let (sid, reply, trace) = run_engine(&app, req.session_id, req.messages, &user_msg);
    let completion_id = format!("chatcmpl-null-{}", &Uuid::new_v4().to_string()[..12]);
    let created = Utc::now().timestamp();
    let model_name = req.model;

    if req.stream {
        let chunks = chunk_reply(&reply);
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
        tokio::spawn(async move {
            for (i, ch) in chunks.into_iter().enumerate() {
                let payload = serde_json::json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": if i == 0 {
                            serde_json::json!({"role": "assistant", "content": ch})
                        } else {
                            serde_json::json!({"content": ch})
                        },
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                if tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await
                    .is_err()
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(8)).await;
            }
            let final_chunk = serde_json::json!({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }],
                "nullllm_x_ray": trace
            });
            let _ = tx
                .send(Ok(Event::default().data(final_chunk.to_string())))
                .await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    let approx_prompt_tokens = user_msg.chars().count();
    let approx_comp_tokens = reply.chars().count();
    let resp = serde_json::json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "session_id": sid,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": reply
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": approx_prompt_tokens,
            "completion_tokens": approx_comp_tokens,
            "total_tokens": approx_prompt_tokens + approx_comp_tokens
        },
        "nullllm_x_ray": trace
    });
    Json(resp).into_response()
}

async fn handle_openai_models() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": "nullllm-zero-neural-v1",
            "object": "model",
            "created": 1797250000,
            "owned_by": "nullllm-local"
        }]
    }))
}

async fn handle_stats(State(app): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let idx = app.current_index();
    let total_q = app.total_queries.load(Ordering::Relaxed);
    let total_us = app.total_latency_us.load(Ordering::Relaxed);
    let avg_ms = if total_q > 0 {
        (total_us as f64 / total_q as f64) / 1000.0
    } else {
        0.0
    };
    let gap_count = std::fs::read_to_string(&app.gaps_path)
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);

    Json(serde_json::json!({
        "engine": "NullLLM Rust Zero-Neural Runtime",
        "gpu_usage_pct": 0.0,
        "llm_calls": 0,
        "neural_params": 0,
        "meta": idx.meta,
        "known_entities": idx.known_entities.len(),
        "total_queries_served": total_q,
        "avg_latency_ms": (avg_ms * 1000.0).round() / 1000.0,
        "gap_queue_count": gap_count,
    }))
}

async fn handle_gaps(State(app): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let entries: Vec<serde_json::Value> = std::fs::read_to_string(&app.gaps_path)
        .map(|text| {
            text.lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect()
        })
        .unwrap_or_default();
    Json(serde_json::json!({
        "count": entries.len(),
        "gaps": entries,
    }))
}

async fn handle_reload(State(app): State<Arc<AppState>>) -> impl IntoResponse {
    match NullIndex::load(&app.index_dir) {
        Ok(new_idx) => {
            let count = new_idx.atom_count();
            *app.index.write().unwrap() = Arc::new(new_idx);
            (
                StatusCode::OK,
                Json(serde_json::json!({"ok": true, "atom_count": count})),
            )
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"ok": false, "error": e.to_string()})),
        ),
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let t0 = Instant::now();
    let idx = NullIndex::load(&cli.index).unwrap_or_else(|e| {
        eprintln!(
            "Failed to load NullLLM binary index from {:?}: {}\nRun `python3 pipeline/build_index.py` first.",
            cli.index, e
        );
        std::process::exit(1);
    });
    println!(
        "[NullLLM] Loaded mmap index from {:?} in {:.2}ms | atoms={} | vocab={} | entities={} | dim={} | GPU=0 | LLM=0",
        cli.index,
        t0.elapsed().as_secs_f64() * 1000.0,
        idx.atom_count(),
        idx.vocab.len(),
        idx.known_entities.len(),
        idx.vec_dim
    );

    let app_state = Arc::new(AppState {
        index: RwLock::new(Arc::new(idx)),
        index_dir: cli.index.clone(),
        gaps_path: cli.gaps.clone(),
        sessions: RwLock::new(HashMap::new()),
        total_queries: AtomicU64::new(0),
        total_latency_us: AtomicU64::new(0),
    });

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let router = Router::new()
        .route("/api/chat", post(handle_native_chat))
        .route("/api/chat/stream", post(handle_native_chat_stream))
        .route("/api/stats", get(handle_stats))
        .route("/api/gaps", get(handle_gaps))
        .route("/api/reload", post(handle_reload))
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/models", get(handle_openai_models))
        .fallback_service(ServeDir::new(&cli.web))
        .layer(cors)
        .with_state(app_state);

    let addr = format!("{}:{}", cli.host, cli.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    println!("[NullLLM] Listening on http://{}", addr);
    println!("[NullLLM] OpenAI-compatible endpoint: http://{}/v1/chat/completions", addr);
    axum::serve(listener, router).await.unwrap();
}
