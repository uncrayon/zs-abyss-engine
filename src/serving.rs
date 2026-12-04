//! Concurrent Multi-Threaded HTTP/1.1 + SSE Serving Frontend for Continuous Batching.
//!
//! Pure `std` (`TcpListener`, `std::thread`, `std::sync::mpsc`) with zero external crates.
//! Compiles `POST /v1/chat/completions`, `POST /v1/responses` (with `previous_response_id`
//! stateful chaining), and `POST /v1/completions` into unified `ScheduledRequest`s backed by
//! a single dedicated GPU `SchedulerRunner` thread.

use crate::inkling_engine::{
    parse_inkling_output, render_inkling_chat_prompt, InklingChatRenderOptions,
    InklingParsedToolCall, InklingReasoningEffort, InklingStreamEvent, InklingStreamParser,
};
use crate::openai_json::{json_escape, parse_json, JsonValue};
use crate::quant::KvCacheType;
use crate::qwen38_chat::{
    parse_complete_output_with_tools, render_qwen38_chat_prompt, ChatRenderOptions,
    ParsedToolCall, Qwen38StreamParser, StreamEvent, ToolChoice, ToolSchemaMap,
};
use crate::qwen4_chat::{
    encode_qwen4_chat_prompt, parse_complete_qwen4_output_with_tools,
    parse_qwen4_assistant_response_ids, render_qwen4_chat_prompt, Qwen4ChatRenderOptions,
    Qwen4StreamParser,
};
use crate::qwen38_engine::parse_prompt_ids_file;
use crate::sampler::ExtendedSamplingParams;
use crate::scheduler::{
    CompletedRequestSummary, ContinuousBatchBackend, ScheduledRequest, SchedulerConfig,
    SchedulerHandle, SchedulerMetricsSnapshot, SchedulerRunner, StreamEventMsg,
};
use crate::server::{
    extract_query_param, read_full_http_request_with_continue, resolve_finish_reason,
    unix_timestamp_secs, write_json_response, write_openai_error, HttpReadError, ServerConfig,
    ServerStopReason,
};
use crate::tokenizer::{ReasoningEffort, Utf8StreamDecoder};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Maximum concurrent client HTTP worker threads.
pub const MAX_CONCURRENT_HTTP_CONNS: usize = 128;

/// Maximum stored conversation snapshots in the `/v1/responses` `previous_response_id` ring.
pub const RESPONSE_STORE_CAPACITY: usize = 256;

static NEXT_CONCURRENT_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_seq() -> u64 {
    NEXT_CONCURRENT_SEQ.fetch_add(1, Ordering::Relaxed)
}

// ============================================================================
// Bounded Host-RAM Response Ring (`previous_response_id` for `/v1/responses`)
// ============================================================================

#[derive(Debug, Clone)]
struct StoredResponseState {
    /// Canonical normalized OpenAI chat `messages` up through the assistant response.
    messages: Vec<JsonValue>,
    /// Optional normalized tools schema used on that turn.
    tools: Option<Vec<JsonValue>>,
}

#[derive(Debug)]
pub struct ResponseStore {
    capacity: usize,
    order: VecDeque<String>,
    map: HashMap<String, StoredResponseState>,
}

impl ResponseStore {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::with_capacity(capacity.min(512)),
            map: HashMap::with_capacity(capacity.min(512)),
        }
    }

    fn get(&self, id: &str) -> Option<StoredResponseState> {
        self.map.get(id).cloned()
    }

    fn insert(&mut self, id: String, state: StoredResponseState) {
        if self.map.contains_key(&id) {
            self.map.insert(id, state);
            return;
        }
        while self.order.len() >= self.capacity {
            if let Some(old_id) = self.order.pop_front() {
                self.map.remove(&old_id);
            }
        }
        self.order.push_back(id.clone());
        self.map.insert(id, state);
    }
}

#[derive(Clone)]
struct ServerSharedState {
    sched: SchedulerHandle,
    cfg: Arc<ServerConfig>,
    responses: Arc<Mutex<ResponseStore>>,
    active_conns: Arc<AtomicUsize>,
    stop_flag: Arc<AtomicBool>,
}

/// Runs the concurrent multi-threaded HTTP/1.1 + SSE server backed by a single GPU scheduler thread.
pub fn run_concurrent_server<B: ContinuousBatchBackend>(
    backend: B,
    srv_cfg: &ServerConfig,
    sched_cfg: SchedulerConfig,
) -> Result<(), String> {
    let bind_addr = format!("{}:{}", srv_cfg.host, srv_cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind {}: {}", bind_addr, e))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to configure listener nonblocking: {}", e))?;

    let runner = SchedulerRunner::spawn(backend, sched_cfg);
    let shared = ServerSharedState {
        sched: runner.handle(),
        cfg: Arc::new(srv_cfg.clone()),
        responses: Arc::new(Mutex::new(ResponseStore::new(RESPONSE_STORE_CAPACITY))),
        active_conns: Arc::new(AtomicUsize::new(0)),
        stop_flag: Arc::new(AtomicBool::new(false)),
    };

    let meta = shared.sched.metadata();
    eprintln!(
        "[abyss] continuous-batching server listening on http://{} (max_seqs={}, kv_pages={}, page_size=64, kv={})",
        bind_addr,
        meta.max_slots,
        meta.num_kv_pages,
        meta.kv_type.as_str(),
    );

    serve_listener_loop(listener, shared);
    runner.shutdown_and_join();
    Ok(())
}

fn serve_listener_loop(listener: TcpListener, shared: ServerSharedState) {
    loop {
        if shared.stop_flag.load(Ordering::Relaxed) || shared.sched.is_shutdown() {
            break;
        }
        match listener.accept() {
            Ok((mut sock, _addr)) => {
                let _ = sock.set_nonblocking(false);
                let _ = sock.set_nodelay(true);
                let cur = shared.active_conns.fetch_add(1, Ordering::AcqRel);
                if cur >= MAX_CONCURRENT_HTTP_CONNS {
                    shared.active_conns.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_json_response(
                        &mut sock,
                        503,
                        r#"{"error":{"message":"Too many concurrent HTTP connections","type":"server_error"}}"#,
                    );
                    let _ = sock.flush();
                    continue;
                }
                let st = shared.clone();
                let spawn_res = thread::Builder::new()
                    .name("abyss-http-worker".into())
                    .spawn(move || {
                        handle_client_connection(sock, &st);
                        st.active_conns.fetch_sub(1, Ordering::AcqRel);
                    });
                if spawn_res.is_err() {
                    shared.active_conns.fetch_sub(1, Ordering::AcqRel);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn handle_client_connection(mut sock: TcpStream, st: &ServerSharedState) {
    let raw_req = match read_full_http_request_with_continue(&mut sock, true) {
        Ok(req) => req,
        Err(HttpReadError::PayloadTooLarge) => {
            let _ = write_json_response(
                &mut sock,
                413,
                r#"{"error":{"message":"Request body exceeds 64 MiB limit","type":"invalid_request_error"}}"#,
            );
            let _ = sock.flush();
            return;
        }
        Err(HttpReadError::BadRequest(msg)) => {
            let _ = write_json_response(
                &mut sock,
                400,
                &format!(
                    r#"{{"error":{{"message":"{}","type":"invalid_request_error"}}}}"#,
                    json_escape(&msg)
                ),
            );
            let _ = sock.flush();
            return;
        }
    };
    if raw_req.is_empty() {
        return;
    }

    let _ = dispatch_concurrent_http_request(st, &raw_req, &mut sock);
    let _ = sock.flush();
}

/// Checks non-blockingly whether the remote TCP peer has already closed its socket (FIN/RST).
fn is_tcp_disconnected(sock: &TcpStream) -> bool {
    let Ok(cloned) = sock.try_clone() else {
        return false;
    };
    if cloned.set_nonblocking(true).is_err() {
        return false;
    }
    let mut probe = [0u8; 1];
    match cloned.peek(&mut probe) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => false,
        Err(_) => true,
    }
}

/// Receives the next `StreamEventMsg`, checking TCP liveness every 50 ms so cancelled/timed-out
/// clients abort immediately even while queued or in long prefill.
fn recv_event_with_disconnect_watch(
    rx: &mpsc::Receiver<StreamEventMsg>,
    sock_opt: Option<&TcpStream>,
) -> Result<StreamEventMsg, bool> {
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(ev) => return Ok(ev),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(sock) = sock_opt {
                    if is_tcp_disconnected(sock) {
                        return Err(true); // client disconnected
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(false),
        }
    }
}

/// Dispatches an HTTP request against the concurrent scheduler state.
fn dispatch_concurrent_http_request(
    st: &ServerSharedState,
    raw_req: &str,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let (headers_part, body) = raw_req.split_once("\r\n\r\n").unwrap_or((raw_req, ""));
    let first_line = headers_part.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path_and_query = parts.next().unwrap_or("");
    let (path, query) = path_and_query.split_once('?').unwrap_or((path_and_query, ""));

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
        return sock.write_all(resp.as_bytes()).map_err(|e| e.to_string());
    }

    let meta = st.sched.metadata();

    match (method, path) {
        ("GET", "/health") => write_json_response(sock, 200, r#"{"status":"ok"}"#),
        ("POST", "/_benchmark/stop") => {
            let res = write_json_response(sock, 200, "{}");
            let _ = sock.flush();
            st.stop_flag.store(true, Ordering::Relaxed);
            st.sched.shutdown();
            res
        }
        ("GET", "/props") => {
            let props = format!(
                r#"{{"default_generation_settings":{{"n_ctx":{},"params":{{"temperature":{:.2},"top_p":{:.2}}}}},"total_slots":{},"model_path":"{}","modalities":{{"vision":true,"video":true,"audio":false}},"chat_template_caps":{{"supports_preserve_reasoning":true,"supports_reasoning_effort":true,"supports_tools":true,"supports_parallel_tool_calls":true}}}}"#,
                meta.ctx_size,
                meta.default_sampling.temperature,
                meta.default_sampling.top_p,
                meta.max_slots,
                json_escape(&meta.model_path_display),
            );
            write_json_response(sock, 200, &props)
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let mut items = Vec::new();
            for alias in &meta.aliases {
                items.push(format!(
                    r#"{{"id":"{}","object":"model","owned_by":"abyss","context_length":{},"supports_vision":true}}"#,
                    json_escape(alias),
                    meta.ctx_size
                ));
            }
            let payload = format!(r#"{{"object":"list","data":[{}]}}"#, items.join(","));
            write_json_response(sock, 200, &payload)
        }
        ("GET", "/v1/metrics") | ("GET", "/metrics") => match st.sched.metrics() {
            Ok(m) => write_json_response(sock, 200, &format_metrics_json(&m)),
            Err(e) => write_json_response(
                sock,
                500,
                &format!(r#"{{"error":"{}"}}"#, json_escape(&e)),
            ),
        },
        ("GET", "/slots") => {
            let m = st.sched.metrics().unwrap_or_default();
            let mut slots = Vec::with_capacity(meta.max_slots);
            for sid in 0..meta.max_slots {
                slots.push(format!(
                    r#"{{"id":{},"is_processing":{},"n_ctx":{},"kv_type":"{}"}}"#,
                    sid,
                    sid < m.active_slots_used,
                    meta.ctx_size,
                    meta.kv_type.as_str(),
                ));
            }
            let payload = format!("[{}]", slots.join(","));
            write_json_response(sock, 200, &payload)
        }
        ("POST", p) if p.starts_with("/slots/") => {
            let parsed_body = if body.trim().is_empty() {
                None
            } else {
                parse_json(body).ok()
            };
            let action = extract_query_param(query, "action")
                .or_else(|| {
                    parsed_body
                        .as_ref()
                        .and_then(|v| v.get("action"))
                        .and_then(|v| v.as_str())
                })
                .unwrap_or("erase");
            if action == "erase" {
                match st.sched.erase_cache() {
                    Ok(stats) => {
                        let resp = format!(
                            r#"{{"id_slot":0,"n_erased":{},"pages_freed":{},"ram_bytes_freed":{}}}"#,
                            stats.pages_freed * 64,
                            stats.pages_freed,
                            stats.ram_bytes_freed
                        );
                        write_json_response(sock, 200, &resp)
                    }
                    Err(e) => write_json_response(
                        sock,
                        500,
                        &format!(r#"{{"error":"{}"}}"#, json_escape(&e)),
                    ),
                }
            } else {
                write_json_response(
                    sock,
                    400,
                    &format!(
                        r#"{{"error":"Slot action '{}' is not supported in continuous-batching mode"}}"#,
                        json_escape(action)
                    ),
                )
            }
        }
        ("DELETE", p) if p.starts_with("/v1/cache/sessions/") => {
            let raw_key = &p["/v1/cache/sessions/".len()..];
            let key = url_decode_simple(raw_key);
            if key.is_empty() {
                return write_openai_error(sock, 400, "Session key cannot be empty", Some("key"));
            }
            match st.sched.purge_session(key.clone()) {
                Ok(stats) => {
                    let resp = format!(
                        r#"{{"session_key":"{}","pages_freed":{},"ram_bytes_freed":{}}}"#,
                        json_escape(&key),
                        stats.pages_freed,
                        stats.ram_bytes_freed
                    );
                    write_json_response(sock, 200, &resp)
                }
                Err(e) => write_json_response(
                    sock,
                    500,
                    &format!(r#"{{"error":"{}"}}"#, json_escape(&e)),
                ),
            }
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_concurrent_chat_completions(st, body, sock)
        }
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            handle_concurrent_responses(st, body, sock)
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_concurrent_text_completions(st, body, sock)
        }
        _ => write_json_response(
            sock,
            404,
            r#"{"error":{"message":"Not Found","type":"not_found"}}"#,
        ),
    }
}

fn format_metrics_json(m: &SchedulerMetricsSnapshot) -> String {
    format!(
        r#"{{"running_seqs":{},"waiting_seqs":{},"max_running_seqs":{},"active_slots_used":{},"active_slots_total":{},"completed_requests_total":{},"cancelled_requests_total":{},"preemptions_total":{},"b1_fast_steps_total":{},"b2_spec_steps_total":{},"batched_decode_steps_total":{},"prefill_chunks_total":{},"packed_prefill_batches_total":{},"kv_page_size":{},"kv_pages_used":{},"kv_pages_total":{},"kv_pages_free":{},"kv_pages_pinned":{},"kv_pages_cached_unpinned":{},"kv_pages_private":{},"kv_utilization":{:.6},"radix_nodes":{},"radix_leaves":{},"radix_prefix_hit_rate":{:.6},"prefix_tokens_matched_total":{},"prefix_tokens_requested_total":{},"evictions_total":{},"ttl_reaps_total":{},"session_purges_total":{},"ram_checkpoints_count":{},"ram_checkpoints_bytes":{},"ram_checkpoints_max_bytes":{},"ram_checkpoint_evictions_total":{}}}"#,
        m.running_seqs,
        m.waiting_seqs,
        m.max_running_seqs,
        m.active_slots_used,
        m.active_slots_total,
        m.completed_requests_total,
        m.cancelled_requests_total,
        m.preemptions_total,
        m.b1_fast_steps_total,
        m.b2_spec_steps_total,
        m.batched_decode_steps_total,
        m.prefill_chunks_total,
        m.packed_prefill_batches_total,
        m.kv.page_size,
        m.kv.pages_used,
        m.kv.pages_total,
        m.kv.pages_free,
        m.kv.pages_pinned,
        m.kv.pages_cached_unpinned,
        m.kv.pages_private,
        m.kv.utilization(),
        m.kv.radix_nodes,
        m.kv.radix_leaves,
        m.kv.prefix_hit_rate(),
        m.kv.prefix_tokens_matched_total,
        m.kv.prefix_tokens_requested_total,
        m.kv.evictions_total,
        m.kv.ttl_reaps_total,
        m.kv.session_purges_total,
        m.kv.ram_checkpoints_count,
        m.kv.ram_checkpoints_bytes,
        m.kv.ram_checkpoints_max_bytes,
        m.kv.ram_checkpoint_evictions_total,
    )
}

fn url_decode_simple(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_stop_sequences(val: Option<&JsonValue>) -> Vec<String> {
    let mut out = Vec::new();
    match val {
        Some(JsonValue::String(s)) if !s.is_empty() => out.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        out.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn extract_session_key(req_json: &JsonValue) -> Option<String> {
    req_json
        .get("prompt_cache_key")
        .and_then(|v| v.as_str())
        .or_else(|| req_json.get("user").and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn build_sampling_params(
    req_json: &JsonValue,
    default_s: ExtendedSamplingParams,
) -> (ExtendedSamplingParams, u64) {
    let mut s = default_s;
    if let Some(t) = req_json.get("temperature").and_then(|v| v.as_f32()) {
        s.temperature = t;
    }
    if let Some(tp) = req_json.get("top_p").and_then(|v| v.as_f32()) {
        s.top_p = tp;
    }
    if let Some(tk) = req_json
        .get("top_k")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
    {
        s.top_k = tk;
    }
    if let Some(rp) = req_json
        .get("repeat_penalty")
        .or_else(|| req_json.get("repetition_penalty"))
        .and_then(|v| v.as_f32())
    {
        s.repeat_penalty = rp;
    }
    if let Some(rln) = req_json.get("repeat_last_n").and_then(|v| v.as_usize()) {
        s.repeat_last_n = rln;
    }
    let seed = req_json
        .get("seed")
        .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i as u64)))
        .unwrap_or_else(|| 424242u64.wrapping_add(next_seq()));
    (s, seed)
}

/// Encodes `prompt` (and computes `system_prefix_tokens` when `system_prefix_bytes > 0`) on the
/// calling HTTP thread if a thread-safe encoder is available; otherwise returns empty tokens so
/// the scheduler encodes on the GPU thread.
fn prepare_prompt_tokens(
    sched: &SchedulerHandle,
    prompt: &str,
    system_prefix_bytes: usize,
) -> (Vec<u32>, usize) {
    if let Some(full_tokens) = sched.try_encode_parallel(prompt) {
        let sys_toks = if system_prefix_bytes > 0 && system_prefix_bytes <= prompt.len() {
            sched
                .try_encode_parallel(&prompt[..system_prefix_bytes])
                .map(|v| v.len())
                .unwrap_or(0)
        } else {
            0
        };
        (full_tokens, sys_toks)
    } else {
        (Vec::new(), 0)
    }
}

fn format_summary_usage_json(out: &CompletedRequestSummary) -> String {
    format!(
        r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
        out.prompt_tokens,
        out.tokens.len(),
        out.prompt_tokens + out.tokens.len(),
        out.cached_tokens
    )
}

fn format_summary_timings_json(out: &CompletedRequestSummary) -> String {
    let prompt_n = out.prompt_tokens.saturating_sub(out.cached_tokens);
    let prompt_per_sec = if out.prefill_ms > 0.0 && prompt_n > 0 {
        (prompt_n as f64) / (out.prefill_ms / 1000.0)
    } else {
        0.0
    };
    format!(
        r#"{{"cache_n":{},"prompt_n":{},"prompt_ms":{:.2},"prompt_per_second":{:.2},"predicted_n":{},"predicted_ms":{:.2},"predicted_per_second":{:.2},"draft_n":{},"draft_n_accepted":{},"acceptance_rate":{:.4},"steps":{},"draft_ms":{:.4},"target_ms":{:.4},"finish_ms":{:.4}}}"#,
        out.cached_tokens,
        prompt_n,
        out.prefill_ms,
        prompt_per_sec,
        out.tokens.len(),
        out.decode_ms,
        out.tok_per_sec,
        out.draft_n,
        out.draft_n_accepted,
        out.acceptance_rate,
        out.steps,
        out.draft_ms,
        out.target_ms,
        out.finish_ms
    )
}

// ============================================================================
// POST /v1/chat/completions (Concurrent, Inkling & Qwen3.8/Flash-Next)
// ============================================================================

fn handle_concurrent_chat_completions(
    st: &ServerSharedState,
    body: &str,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let req_json = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => return write_openai_error(sock, 400, "Request body must be a JSON object", None),
        Err(e) => return write_openai_error(sock, 400, &e.to_string(), None),
    };

    let meta = st.sched.metadata();
    let chat_template_kwargs = req_json.get("chat_template_kwargs").or_else(|| {
        req_json
            .get("extra_body")
            .and_then(|eb| eb.get("chat_template_kwargs"))
    });

    // Validate reasoning_effort
    let is_qwen4_chat = st.sched.is_qwen4_chat();
    let effort_val_opt = req_json
        .get("reasoning_effort")
        .or_else(|| chat_template_kwargs.and_then(|kw| kw.get("reasoning_effort")));
    let mut req_inkling_effort = meta.inkling_reasoning_effort;
    let req_effort = if meta.is_inkling_chat {
        if let Some(effort_val) = effort_val_opt {
            if !effort_val.is_null() {
                if let Some(effort_str) = effort_val.as_str() {
                    match InklingReasoningEffort::from_api_str(effort_str) {
                        Ok(eff) => req_inkling_effort = eff,
                        Err(msg) => {
                            return write_openai_error(sock, 400, &msg, Some("reasoning_effort"));
                        }
                    }
                } else if let Some(num) = effort_val.as_f64() {
                    req_inkling_effort = InklingReasoningEffort::Numeric(num);
                } else {
                    return write_openai_error(
                        sock,
                        400,
                        "reasoning_effort must be a string or number",
                        Some("reasoning_effort"),
                    );
                }
            }
        }
        meta.reasoning_effort
    } else if is_qwen4_chat {
        if let Some(effort_val) = effort_val_opt {
            if effort_val.is_null() {
                ReasoningEffort::Default
            } else if let Some(effort_str) = effort_val.as_str() {
                match ReasoningEffort::validate_qwen4_api_str(effort_str) {
                    Ok(eff) => eff,
                    Err(msg) => {
                        return write_openai_error(sock, 400, &msg, Some("reasoning_effort"));
                    }
                }
            } else {
                return write_openai_error(
                    sock,
                    400,
                    "reasoning_effort must be a string",
                    Some("reasoning_effort"),
                );
            }
        } else {
            ReasoningEffort::Default
        }
    } else if let Some(effort_val) = effort_val_opt {
        if effort_val.is_null() {
            meta.reasoning_effort
        } else if let Some(effort_str) = effort_val.as_str() {
            match ReasoningEffort::validate_api_str(effort_str) {
                Ok(eff) => eff,
                Err(msg) => {
                    return write_openai_error(sock, 400, &msg, Some("reasoning_effort"));
                }
            }
        } else {
            return write_openai_error(
                sock,
                400,
                "reasoning_effort must be a string",
                Some("reasoning_effort"),
            );
        }
    } else {
        meta.reasoning_effort
    };

    let tool_choice = match req_json.get("tool_choice") {
        Some(tc_val) => match ToolChoice::from_json(tc_val) {
            Ok(tc) => tc,
            Err(msg) => return write_openai_error(sock, 400, &msg, Some("tool_choice")),
        },
        None => ToolChoice::Auto,
    };

    let max_tokens = req_json
        .get("max_tokens")
        .and_then(|v| v.as_usize())
        .or_else(|| req_json.get("max_completion_tokens").and_then(|v| v.as_usize()))
        .or_else(|| req_json.get("n_predict").and_then(|v| v.as_usize()))
        .unwrap_or(st.cfg.default_n_predict);

    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let default_model = meta
        .aliases
        .first()
        .map(|s| s.as_str())
        .unwrap_or("abyss-moe");
    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(default_model);

    let enable_thinking = chat_template_kwargs
        .and_then(|kw| kw.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or_else(|| req_json.get("enable_thinking").and_then(|v| v.as_bool()));

    let preserve_thinking = chat_template_kwargs
        .and_then(|kw| {
            kw.get("preserve_thinking")
                .or_else(|| kw.get("preserve_reasoning"))
        })
        .and_then(|v| v.as_bool())
        .or_else(|| {
            req_json
                .get("preserve_thinking")
                .or_else(|| req_json.get("preserve_reasoning"))
                .and_then(|v| v.as_bool())
        });

    let add_vision_id = chat_template_kwargs
        .and_then(|kw| kw.get("add_vision_id"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let (sampling, seed) = build_sampling_params(&req_json, meta.default_sampling);
    let no_draft = req_json
        .get("bench_no_draft")
        .or_else(|| req_json.get("no_draft"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stop_sequences = extract_stop_sequences(req_json.get("stop"));
    let session_key = extract_session_key(&req_json);

    if let Some(kv_name) = req_json.get("bench_kv").and_then(|v| v.as_str()) {
        let kv = match KvCacheType::from_str(kv_name) {
            Ok(kv) => kv,
            Err(e) => return write_openai_error(sock, 400, &e, Some("bench_kv")),
        };
        if let Err(e) = st.sched.set_kv_type(kv) {
            return write_openai_error(sock, 400, &e, Some("bench_kv"));
        }
    }

    // Preserve exact `ABYSS_BENCH_PROMPT_IDS` benchmark mode.
    if let Some(ids_path) = std::env::var_os("ABYSS_BENCH_PROMPT_IDS") {
        let ids = match parse_prompt_ids_file(&ids_path) {
            Ok(v) => v,
            Err(e) => {
                return write_json_response(
                    sock,
                    500,
                    &format!(r#"{{"error":"{}"}}"#, json_escape(&e)),
                );
            }
        };
        let _ = st.sched.erase_cache();
        let req_id = st.sched.alloc_req_id();
        let (tx, rx) = mpsc::channel();
        let sreq = ScheduledRequest::new(
            req_id,
            ids,
            String::new(),
            0,
            max_tokens,
            false,
            stop_sequences,
            sampling,
            424242,
            no_draft,
            None,
            tx,
        );
        if let Err(e) = st.sched.submit(sreq) {
            return write_json_response(sock, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e)));
        }
        return finish_benchmark_chat(st, req_id, rx, model_name, is_stream, sock);
    }

    let Some(messages) = req_json.get("messages").and_then(|v| v.as_array()) else {
        return write_openai_error(sock, 400, "Missing required array 'messages'", Some("messages"));
    };
    let tools = req_json.get("tools").and_then(|v| v.as_array());

    let seq = next_seq();
    let chat_id = format!("chatcmpl-abyss-{}", seq);
    let call_id_prefix = format!("call_abyss_{}", seq);
    let created = unix_timestamp_secs();

    if meta.is_inkling_chat {
        if enable_thinking == Some(false) {
            req_inkling_effort = InklingReasoningEffort::None;
        }
        let inkling_tools: Option<&[JsonValue]> = if tool_choice == ToolChoice::None {
            None
        } else {
            tools.map(|t| &t[..])
        };
        let render_opts = InklingChatRenderOptions {
            reasoning_effort: req_inkling_effort,
        };
        let rendered = match render_inkling_chat_prompt(messages, inkling_tools, &render_opts) {
            Ok(r) => r,
            Err(msg) => return write_openai_error(sock, 400, &msg, Some("messages")),
        };
        let (prompt_tokens, sys_prefix_toks) =
            prepare_prompt_tokens(&st.sched, &rendered.prompt, rendered.system_prefix_bytes);
        let req_id = st.sched.alloc_req_id();
        let (tx, rx) = mpsc::channel();
        let sreq = ScheduledRequest::new(
            req_id,
            prompt_tokens,
            rendered.prompt,
            sys_prefix_toks,
            max_tokens,
            true,
            stop_sequences,
            sampling,
            seed,
            no_draft,
            session_key,
            tx,
        );
        if let Err(e) = st.sched.submit(sreq) {
            return write_json_response(sock, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e)));
        }
        return deliver_inkling_chat_response(
            st,
            req_id,
            rx,
            &chat_id,
            &call_id_prefix,
            created,
            model_name,
            is_stream,
            sock,
        );
    }

    let (prompt_tokens, prompt_text, sys_prefix_toks, starts_in_thinking) = if is_qwen4_chat {
        let effective_effort =
            if req_effort == ReasoningEffort::Default && enable_thinking.is_none() {
                meta.reasoning_effort
            } else {
                req_effort
            };
        let q4_opts = Qwen4ChatRenderOptions {
            reasoning_effort: effective_effort,
            enable_thinking,
            preserve_thinking,
            tool_choice: tool_choice.clone(),
            add_generation_prompt: true,
        };
        if let Some(tok) = st.sched.qwen4_tokenizer() {
            let encoded = match encode_qwen4_chat_prompt(tok, messages, tools, &q4_opts) {
                Ok(e) => e,
                Err(msg) => return write_openai_error(sock, 400, &msg, Some("messages")),
            };
            (
                encoded.tokens,
                encoded.prompt,
                encoded.system_prefix_tokens,
                encoded.starts_in_thinking,
            )
        } else {
            let rendered = match render_qwen4_chat_prompt(messages, tools, &q4_opts) {
                Ok(r) => r,
                Err(msg) => return write_openai_error(sock, 400, &msg, Some("messages")),
            };
            let (toks, sys_toks) =
                prepare_prompt_tokens(&st.sched, &rendered.prompt, rendered.system_prefix_bytes);
            (toks, rendered.prompt, sys_toks, rendered.starts_in_thinking)
        }
    } else {
        let render_opts = ChatRenderOptions {
            reasoning_effort: req_effort,
            enable_thinking,
            preserve_thinking,
            tool_choice: tool_choice.clone(),
            add_vision_id,
        };
        let rendered = match render_qwen38_chat_prompt(messages, tools, &render_opts) {
            Ok(r) => r,
            Err(msg) => return write_openai_error(sock, 400, &msg, Some("messages")),
        };
        let (toks, sys_toks) =
            prepare_prompt_tokens(&st.sched, &rendered.prompt, rendered.system_prefix_bytes);
        (toks, rendered.prompt, sys_toks, rendered.starts_in_thinking)
    };
    let schemas = ToolSchemaMap::from_tools(tools);
    let tools_enabled =
        tools.map(|t| !t.is_empty()).unwrap_or(false) && tool_choice != ToolChoice::None;

    let req_id = st.sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    let sreq = ScheduledRequest::new(
        req_id,
        prompt_tokens,
        prompt_text,
        sys_prefix_toks,
        max_tokens,
        true,
        stop_sequences,
        sampling,
        seed,
        no_draft,
        session_key,
        tx,
    );
    if let Err(e) = st.sched.submit(sreq) {
        return write_json_response(sock, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e)));
    }

    deliver_qwen_chat_response(
        st,
        req_id,
        rx,
        &chat_id,
        &call_id_prefix,
        created,
        model_name,
        starts_in_thinking,
        tools_enabled,
        &schemas,
        is_stream,
        sock,
    )
}

#[allow(clippy::too_many_arguments)]
fn deliver_inkling_chat_response(
    st: &ServerSharedState,
    req_id: u64,
    rx: mpsc::Receiver<StreamEventMsg>,
    chat_id: &str,
    call_id_prefix: &str,
    created: u64,
    model_name: &str,
    is_stream: bool,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let model_esc = json_escape(model_name);
    if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if sock.write_all(header.as_bytes()).is_err() {
            st.sched.cancel(req_id);
            return Ok(());
        }
        let _ = sock.flush();

        let mut parser = InklingStreamParser::new(call_id_prefix);
        let mut sent_role = false;
        let mut emitted_tool_calls = false;

        let summary = loop {
            match recv_event_with_disconnect_watch(&rx, Some(sock)) {
                Ok(StreamEventMsg::Token { piece, token_id }) => {
                    if !sent_role {
                        let role_chunk = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"token_id\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                            chat_id, created, model_esc, token_id
                        );
                        if sock.write_all(role_chunk.as_bytes()).is_err() {
                            st.sched.cancel(req_id);
                            return Ok(());
                        }
                        sent_role = true;
                    }
                    for ev in parser.push(&piece) {
                        if emit_inkling_chat_sse(
                            sock,
                            chat_id,
                            created,
                            &model_esc,
                            Some(token_id),
                            &ev,
                            &mut emitted_tool_calls,
                        )
                        .is_err()
                        {
                            st.sched.cancel(req_id);
                            return Ok(());
                        }
                    }
                    let _ = sock.flush();
                }
                Ok(StreamEventMsg::Finished(sum)) => break sum,
                Ok(StreamEventMsg::Error(err)) => {
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                        json_escape(&err)
                    );
                    let _ = sock.write_all(err_chunk.as_bytes());
                    let _ = sock.flush();
                    return Ok(());
                }
                Err(_) => {
                    st.sched.cancel(req_id);
                    return Ok(());
                }
            }
        };

        if !sent_role {
            let role_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                chat_id, created, model_esc
            );
            let _ = sock.write_all(role_chunk.as_bytes());
        }
        for ev in parser.finish() {
            let _ = emit_inkling_chat_sse(
                sock,
                chat_id,
                created,
                &model_esc,
                None,
                &ev,
                &mut emitted_tool_calls,
            );
        }

        let finish_reason = resolve_finish_reason(emitted_tool_calls, summary.stop_reason);
        let term_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
            chat_id, created, model_esc, finish_reason
        );
        let _ = sock.write_all(term_chunk.as_bytes());
        let usage_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{},\"timings\":{}}}\n\ndata: [DONE]\n\n",
            chat_id,
            created,
            model_esc,
            format_summary_usage_json(&summary),
            format_summary_timings_json(&summary),
        );
        let _ = sock.write_all(usage_chunk.as_bytes());
        let _ = sock.flush();
        Ok(())
    } else {
        let summary = match collect_non_stream(st, req_id, &rx, Some(sock)) {
            Ok(s) => s,
            Err(Some(err)) => return write_openai_error(sock, 500, &err, None),
            Err(None) => return Ok(()),
        };
        let parsed = parse_inkling_output(&summary.full_text, call_id_prefix);
        let finish_reason =
            resolve_finish_reason(!parsed.tool_calls.is_empty(), summary.stop_reason);
        let reasoning_field = parsed
            .reasoning_content
            .as_deref()
            .map(|r| format!(",\"reasoning_content\":\"{}\"", json_escape(r)))
            .unwrap_or_default();
        let tool_calls_field = if parsed.tool_calls.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = parsed
                .tool_calls
                .iter()
                .map(InklingParsedToolCall::to_openai_message_json)
                .collect();
            format!(",\"tool_calls\":[{}]", items.join(","))
        };
        let resp_body = format!(
            r#"{{"id":"{}","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"{}{}}},"finish_reason":"{}"}}],"usage":{},"timings":{}}}"#,
            chat_id,
            created,
            model_esc,
            json_escape(&parsed.content),
            reasoning_field,
            tool_calls_field,
            finish_reason,
            format_summary_usage_json(&summary),
            format_summary_timings_json(&summary),
        );
        write_json_response(sock, 200, &resp_body)
    }
}

#[allow(clippy::too_many_arguments)]
fn deliver_qwen_chat_response(
    st: &ServerSharedState,
    req_id: u64,
    rx: mpsc::Receiver<StreamEventMsg>,
    chat_id: &str,
    call_id_prefix: &str,
    created: u64,
    model_name: &str,
    starts_in_thinking: bool,
    tools_enabled: bool,
    schemas: &ToolSchemaMap,
    is_stream: bool,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let model_esc = json_escape(model_name);
    if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if sock.write_all(header.as_bytes()).is_err() {
            st.sched.cancel(req_id);
            return Ok(());
        }
        let _ = sock.flush();

        let is_qwen4 = st.sched.is_qwen4_chat();
        let qwen4_tok = st.sched.qwen4_tokenizer();
        let mut q38_parser = if !is_qwen4 {
            Some(
                Qwen38StreamParser::new(starts_in_thinking, schemas, call_id_prefix)
                    .with_parse_tool_calls(tools_enabled),
            )
        } else {
            None
        };
        let mut q4_parser = if is_qwen4 {
            Some(
                Qwen4StreamParser::new(starts_in_thinking, schemas, call_id_prefix)
                    .with_parse_tool_calls(tools_enabled),
            )
        } else {
            None
        };
        let mut q4_utf8 = Utf8StreamDecoder::new();
        let mut sent_role = false;
        let mut emitted_tool_calls = false;
        let mut events_buf: Vec<StreamEvent> = Vec::with_capacity(4);

        let summary = loop {
            match recv_event_with_disconnect_watch(&rx, Some(sock)) {
                Ok(StreamEventMsg::Token { piece, token_id }) => {
                    if !sent_role {
                        let role_chunk = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"token_id\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                            chat_id, created, model_esc, token_id
                        );
                        if sock.write_all(role_chunk.as_bytes()).is_err() {
                            st.sched.cancel(req_id);
                            return Ok(());
                        }
                        sent_role = true;
                    }
                    if let Some(ref mut p4) = q4_parser {
                        if let Some(tok) = qwen4_tok {
                            p4.push_token(token_id, tok, &mut q4_utf8, &mut events_buf);
                        } else {
                            p4.push(&piece, &mut events_buf);
                        }
                    } else if let Some(ref mut p38) = q38_parser {
                        p38.push(&piece, &mut events_buf);
                    }
                    for ev in events_buf.drain(..) {
                        if emit_qwen_chat_sse(
                            sock,
                            chat_id,
                            created,
                            &model_esc,
                            Some(token_id),
                            &ev,
                            &mut emitted_tool_calls,
                        )
                        .is_err()
                        {
                            st.sched.cancel(req_id);
                            return Ok(());
                        }
                    }
                    let _ = sock.flush();
                }
                Ok(StreamEventMsg::Finished(sum)) => break sum,
                Ok(StreamEventMsg::Error(err)) => {
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                        json_escape(&err)
                    );
                    let _ = sock.write_all(err_chunk.as_bytes());
                    let _ = sock.flush();
                    return Ok(());
                }
                Err(_) => {
                    st.sched.cancel(req_id);
                    return Ok(());
                }
            }
        };

        if !sent_role {
            let role_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                chat_id, created, model_esc
            );
            let _ = sock.write_all(role_chunk.as_bytes());
        }
        if let Some(ref mut p4) = q4_parser {
            if qwen4_tok.is_some() {
                p4.finish_tokens(&mut q4_utf8, &mut events_buf);
            } else {
                p4.finish(&mut events_buf);
            }
        } else if let Some(ref mut p38) = q38_parser {
            p38.finish(&mut events_buf);
        }
        for ev in events_buf.drain(..) {
            let _ = emit_qwen_chat_sse(
                sock,
                chat_id,
                created,
                &model_esc,
                None,
                &ev,
                &mut emitted_tool_calls,
            );
        }

        let finish_reason = resolve_finish_reason(emitted_tool_calls, summary.stop_reason);
        let term_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
            chat_id, created, model_esc, finish_reason
        );
        let _ = sock.write_all(term_chunk.as_bytes());
        let usage_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{},\"timings\":{}}}\n\ndata: [DONE]\n\n",
            chat_id,
            created,
            model_esc,
            format_summary_usage_json(&summary),
            format_summary_timings_json(&summary),
        );
        let _ = sock.write_all(usage_chunk.as_bytes());
        let _ = sock.flush();
        Ok(())
    } else {
        let summary = match collect_non_stream(st, req_id, &rx, Some(sock)) {
            Ok(s) => s,
            Err(Some(err)) => return write_openai_error(sock, 500, &err, None),
            Err(None) => return Ok(()),
        };
        let parsed = if st.sched.is_qwen4_chat() {
            if let Some(tok) = st.sched.qwen4_tokenizer() {
                parse_qwen4_assistant_response_ids(
                    &summary.tokens,
                    tok,
                    starts_in_thinking,
                    tools_enabled,
                    schemas,
                    call_id_prefix,
                )
            } else {
                parse_complete_qwen4_output_with_tools(
                    &summary.full_text,
                    starts_in_thinking,
                    tools_enabled,
                    schemas,
                    call_id_prefix,
                )
            }
        } else {
            parse_complete_output_with_tools(
                &summary.full_text,
                starts_in_thinking,
                tools_enabled,
                schemas,
                call_id_prefix,
            )
        };
        let finish_reason =
            resolve_finish_reason(!parsed.tool_calls.is_empty(), summary.stop_reason);
        let reasoning_field = parsed
            .reasoning_content
            .as_deref()
            .map(|r| format!(",\"reasoning_content\":\"{}\"", json_escape(r)))
            .unwrap_or_default();
        let tool_calls_field = if parsed.tool_calls.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = parsed
                .tool_calls
                .iter()
                .map(ParsedToolCall::to_openai_message_json)
                .collect();
            format!(",\"tool_calls\":[{}]", items.join(","))
        };
        let resp_body = format!(
            r#"{{"id":"{}","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"{}{}}},"finish_reason":"{}"}}],"usage":{},"timings":{}}}"#,
            chat_id,
            created,
            model_esc,
            json_escape(&parsed.content),
            reasoning_field,
            tool_calls_field,
            finish_reason,
            format_summary_usage_json(&summary),
            format_summary_timings_json(&summary),
        );
        write_json_response(sock, 200, &resp_body)
    }
}

fn emit_qwen_chat_sse(
    out: &mut dyn Write,
    req_id: &str,
    created: u64,
    model_esc: &str,
    tok_id: Option<u32>,
    ev: &StreamEvent,
    emitted_tool_calls: &mut bool,
) -> std::io::Result<()> {
    let tok_field = tok_id
        .map(|id| format!(",\"token_id\":{}", id))
        .unwrap_or_default();
    let chunk = match ev {
        StreamEvent::Reasoning(r) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id, created, model_esc, tok_field, json_escape(r)
        ),
        StreamEvent::Content(c) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id, created, model_esc, tok_field, json_escape(c)
        ),
        StreamEvent::ToolCall(tc) => {
            *emitted_tool_calls = true;
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
                req_id, created, model_esc, tok_field, tc.to_openai_delta_json()
            )
        }
    };
    out.write_all(chunk.as_bytes())
}

fn emit_inkling_chat_sse(
    out: &mut dyn Write,
    req_id: &str,
    created: u64,
    model_esc: &str,
    tok_id: Option<u32>,
    ev: &InklingStreamEvent,
    emitted_tool_calls: &mut bool,
) -> std::io::Result<()> {
    let tok_field = tok_id
        .map(|id| format!(",\"token_id\":{}", id))
        .unwrap_or_default();
    let chunk = match ev {
        InklingStreamEvent::Reasoning(r) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id, created, model_esc, tok_field, json_escape(r)
        ),
        InklingStreamEvent::Content(c) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id, created, model_esc, tok_field, json_escape(c)
        ),
        InklingStreamEvent::ToolCall(tc) => {
            *emitted_tool_calls = true;
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
                req_id, created, model_esc, tok_field, tc.to_openai_delta_json()
            )
        }
    };
    out.write_all(chunk.as_bytes())
}

fn finish_benchmark_chat(
    st: &ServerSharedState,
    req_id: u64,
    rx: mpsc::Receiver<StreamEventMsg>,
    model_name: &str,
    is_stream: bool,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let created = unix_timestamp_secs();
    let model_esc = json_escape(model_name);
    if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if sock.write_all(header.as_bytes()).is_err() {
            st.sched.cancel(req_id);
            return Ok(());
        }
        let _ = sock.flush();
        let summary = loop {
            match recv_event_with_disconnect_watch(&rx, Some(sock)) {
                Ok(StreamEventMsg::Token { piece, token_id }) => {
                    let chunk = format!(
                        "data: {{\"id\":\"chatcmpl-abyss\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"token_id\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        created, model_esc, token_id, json_escape(&piece)
                    );
                    if sock.write_all(chunk.as_bytes()).is_err() {
                        st.sched.cancel(req_id);
                        return Ok(());
                    }
                    let _ = sock.flush();
                }
                Ok(StreamEventMsg::Finished(sum)) => break sum,
                Ok(StreamEventMsg::Error(err)) => {
                    let err_chunk = format!(
                        "data: {{\"error\":\"{}\"}}\n\ndata: [DONE]\n\n",
                        json_escape(&err)
                    );
                    let _ = sock.write_all(err_chunk.as_bytes());
                    let _ = sock.flush();
                    return Ok(());
                }
                Err(_) => {
                    st.sched.cancel(req_id);
                    return Ok(());
                }
            }
        };
        let finish_reason = resolve_finish_reason(false, summary.stop_reason);
        let final_chunk = format!(
            "data: {{\"id\":\"chatcmpl-abyss\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{},\"timings\":{}}}\n\ndata: [DONE]\n\n",
            created,
            model_esc,
            finish_reason,
            format_summary_usage_json(&summary),
            format_summary_timings_json(&summary),
        );
        let _ = sock.write_all(final_chunk.as_bytes());
        let _ = sock.flush();
        Ok(())
    } else {
        let summary = match collect_non_stream(st, req_id, &rx, Some(sock)) {
            Ok(s) => s,
            Err(Some(err)) => return write_openai_error(sock, 500, &err, None),
            Err(None) => return Ok(()),
        };
        let finish_reason = resolve_finish_reason(false, summary.stop_reason);
        let resp_body = format!(
            r#"{{"id":"chatcmpl-abyss","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"{}"}}],"usage":{},"timings":{}}}"#,
            created,
            model_esc,
            json_escape(&summary.full_text),
            finish_reason,
            format_summary_usage_json(&summary),
            format_summary_timings_json(&summary),
        );
        write_json_response(sock, 200, &resp_body)
    }
}

fn collect_non_stream(
    st: &ServerSharedState,
    req_id: u64,
    rx: &mpsc::Receiver<StreamEventMsg>,
    sock: Option<&TcpStream>,
) -> Result<CompletedRequestSummary, Option<String>> {
    loop {
        match recv_event_with_disconnect_watch(rx, sock) {
            Ok(StreamEventMsg::Token { .. }) => {}
            Ok(StreamEventMsg::Finished(sum)) => return Ok(sum),
            Ok(StreamEventMsg::Error(e)) => return Err(Some(e)),
            Err(_) => {
                st.sched.cancel(req_id);
                return Err(None);
            }
        }
    }
}

// ============================================================================
// POST /v1/responses (OpenAI Responses API + `previous_response_id` Chaining)
// ============================================================================

#[derive(Debug, Clone)]
struct NormalizedToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone)]
struct NormalizedAssistantTurn {
    reasoning: Option<String>,
    content: String,
    tool_calls: Vec<NormalizedToolCall>,
}

/// Normalizes OpenAI Responses API `tools` (flat `{"type":"function","name":...}` or nested
/// Chat Completions `{"type":"function","function":{...}}`) into standard Chat Completions tool objects.
fn normalize_responses_tools(tools_arr: &[JsonValue]) -> Result<Vec<JsonValue>, String> {
    let mut out = Vec::with_capacity(tools_arr.len());
    for tool in tools_arr {
        if tool.get("function").is_some() {
            out.push(tool.clone());
            continue;
        }
        let ty = tool
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("function");
        if ty != "function" {
            continue;
        }
        let name = tool
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Responses API function tool missing string 'name'".to_string())?;
        let mut fn_entries = vec![("name".to_string(), JsonValue::String(name.to_string()))];
        if let Some(desc) = tool.get("description") {
            fn_entries.push(("description".to_string(), desc.clone()));
        }
        if let Some(params) = tool.get("parameters") {
            fn_entries.push(("parameters".to_string(), params.clone()));
        }
        out.push(JsonValue::Object(vec![
            ("type".to_string(), JsonValue::String("function".into())),
            ("function".to_string(), JsonValue::Object(fn_entries)),
        ]));
    }
    Ok(out)
}

/// Converts OpenAI Responses API `instructions` + `input` (plus optional `previous_response_id`
/// history) into canonical OpenAI Chat Completions `messages` so exact prompt templates and
/// Radix prefix sharing work seamlessly across turns.
fn build_messages_from_responses_request(
    req_json: &JsonValue,
    prev_state: Option<StoredResponseState>,
) -> Result<(Vec<JsonValue>, Option<Vec<JsonValue>>), String> {
    let mut messages: Vec<JsonValue> = Vec::new();

    if let Some(prev) = prev_state {
        messages = prev.messages;
        // If caller passes explicit `instructions` on a chained turn and no system msg existed, prepend it.
        if let Some(instr) = req_json
            .get("instructions")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            let has_sys = messages
                .first()
                .and_then(|m| m.get("role"))
                .and_then(|r| r.as_str())
                .map(|r| r == "system" || r == "developer")
                .unwrap_or(false);
            if !has_sys {
                messages.insert(
                    0,
                    JsonValue::Object(vec![
                        ("role".to_string(), JsonValue::String("system".into())),
                        ("content".to_string(), JsonValue::String(instr.to_string())),
                    ]),
                );
            }
        }
    } else if let Some(instr) = req_json
        .get("instructions")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        messages.push(JsonValue::Object(vec![
            ("role".to_string(), JsonValue::String("system".into())),
            ("content".to_string(), JsonValue::String(instr.to_string())),
        ]));
    }

    let Some(input_val) = req_json.get("input") else {
        return Err("Missing required field 'input'".into());
    };

    match input_val {
        JsonValue::String(s) => {
            messages.push(JsonValue::Object(vec![
                ("role".to_string(), JsonValue::String("user".into())),
                ("content".to_string(), JsonValue::String(s.clone())),
            ]));
        }
        JsonValue::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    messages.push(JsonValue::Object(vec![
                        ("role".to_string(), JsonValue::String("user".into())),
                        ("content".to_string(), JsonValue::String(s.to_string())),
                    ]));
                    continue;
                }
                let item_type = item.get("type").and_then(|v| v.as_str());
                match item_type {
                    Some("function_call") => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "function_call item missing 'name'".to_string())?;
                        let args = item
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| JsonValue::String("{}".into()));
                        let tc_obj = JsonValue::Object(vec![
                            ("id".to_string(), JsonValue::String(call_id.to_string())),
                            ("type".to_string(), JsonValue::String("function".into())),
                            (
                                "function".to_string(),
                                JsonValue::Object(vec![
                                    ("name".to_string(), JsonValue::String(name.to_string())),
                                    ("arguments".to_string(), args),
                                ]),
                            ),
                        ]);
                        // Coalesce consecutive assistant function_call items into one assistant message.
                        let merged = if let Some(last) = messages.last_mut() {
                            if last.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                                if let JsonValue::Object(entries) = last {
                                    if let Some((_, JsonValue::Array(arr))) =
                                        entries.iter_mut().find(|(k, _)| k == "tool_calls")
                                    {
                                        arr.push(tc_obj.clone());
                                        true
                                    } else {
                                        entries.push((
                                            "tool_calls".to_string(),
                                            JsonValue::Array(vec![tc_obj.clone()]),
                                        ));
                                        true
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !merged {
                            messages.push(JsonValue::Object(vec![
                                ("role".to_string(), JsonValue::String("assistant".into())),
                                ("content".to_string(), JsonValue::String(String::new())),
                                ("tool_calls".to_string(), JsonValue::Array(vec![tc_obj])),
                            ]));
                        }
                    }
                    Some("function_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let output_str = match item.get("output") {
                            Some(JsonValue::String(s)) => s.clone(),
                            Some(other) => other.to_json_string(),
                            None => String::new(),
                        };
                        messages.push(JsonValue::Object(vec![
                            ("role".to_string(), JsonValue::String("tool".into())),
                            ("tool_call_id".to_string(), JsonValue::String(call_id.to_string())),
                            ("content".to_string(), JsonValue::String(output_str)),
                        ]));
                    }
                    Some("reasoning") => {
                        // Extract summary/content text and attach as reasoning_content on assistant message.
                        let mut rtxt = String::new();
                        for field in ["content", "summary"] {
                            if let Some(arr) = item.get(field).and_then(|v| v.as_array()) {
                                for p in arr {
                                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                        if !rtxt.is_empty() {
                                            rtxt.push('\n');
                                        }
                                        rtxt.push_str(t);
                                    }
                                }
                                if !rtxt.is_empty() {
                                    break;
                                }
                            }
                        }
                        if !rtxt.is_empty() {
                            messages.push(JsonValue::Object(vec![
                                ("role".to_string(), JsonValue::String("assistant".into())),
                                ("reasoning_content".to_string(), JsonValue::String(rtxt)),
                                ("content".to_string(), JsonValue::String(String::new())),
                            ]));
                        }
                    }
                    None | Some("message") => {
                        let role = item
                            .get("role")
                            .and_then(|v| v.as_str())
                            .unwrap_or("user");
                        let content = normalize_responses_message_content(item.get("content"));
                        messages.push(JsonValue::Object(vec![
                            ("role".to_string(), JsonValue::String(role.to_string())),
                            ("content".to_string(), content),
                        ]));
                    }
                    Some(other) => {
                        return Err(format!("Unsupported Responses API input item type '{}'", other));
                    }
                }
            }
        }
        _ => return Err("Field 'input' must be a string or an array of input items".into()),
    }

    let tools = match req_json.get("tools").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => Some(normalize_responses_tools(arr)?),
        _ => None,
    };

    Ok((messages, tools))
}

fn normalize_responses_message_content(val: Option<&JsonValue>) -> JsonValue {
    match val {
        None | Some(JsonValue::Null) => JsonValue::String(String::new()),
        Some(JsonValue::String(s)) => JsonValue::String(s.clone()),
        Some(JsonValue::Array(parts)) => {
            let mut out_parts = Vec::with_capacity(parts.len());
            for p in parts {
                if let Some(s) = p.as_str() {
                    out_parts.push(JsonValue::Object(vec![
                        ("type".to_string(), JsonValue::String("text".into())),
                        ("text".to_string(), JsonValue::String(s.to_string())),
                    ]));
                    continue;
                }
                let ty = p.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                match ty {
                    "input_text" | "output_text" | "text" => {
                        let txt = p.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        out_parts.push(JsonValue::Object(vec![
                            ("type".to_string(), JsonValue::String("text".into())),
                            ("text".to_string(), JsonValue::String(txt.to_string())),
                        ]));
                    }
                    _ => out_parts.push(p.clone()),
                }
            }
            JsonValue::Array(out_parts)
        }
        Some(other) => JsonValue::String(other.to_json_string()),
    }
}

fn assistant_turn_to_chat_message(turn: &NormalizedAssistantTurn) -> JsonValue {
    let mut entries = vec![
        ("role".to_string(), JsonValue::String("assistant".into())),
        ("content".to_string(), JsonValue::String(turn.content.clone())),
    ];
    if let Some(ref r) = turn.reasoning {
        if !r.is_empty() {
            entries.push(("reasoning_content".to_string(), JsonValue::String(r.clone())));
        }
    }
    if !turn.tool_calls.is_empty() {
        let tcs: Vec<JsonValue> = turn
            .tool_calls
            .iter()
            .map(|tc| {
                JsonValue::Object(vec![
                    ("id".to_string(), JsonValue::String(tc.id.clone())),
                    ("type".to_string(), JsonValue::String("function".into())),
                    (
                        "function".to_string(),
                        JsonValue::Object(vec![
                            ("name".to_string(), JsonValue::String(tc.name.clone())),
                            ("arguments".to_string(), JsonValue::String(tc.arguments.clone())),
                        ]),
                    ),
                ])
            })
            .collect();
        entries.push(("tool_calls".to_string(), JsonValue::Array(tcs)));
    }
    JsonValue::Object(entries)
}

fn build_responses_object_json(
    resp_id: &str,
    created_at: u64,
    model_name: &str,
    turn: &NormalizedAssistantTurn,
    summary: &CompletedRequestSummary,
    seq: u64,
) -> String {
    let status = if summary.stop_reason == ServerStopReason::Length {
        "incomplete"
    } else {
        "completed"
    };
    let mut output_items: Vec<String> = Vec::new();
    if let Some(ref r) = turn.reasoning {
        if !r.is_empty() {
            let r_esc = json_escape(r);
            output_items.push(format!(
                r#"{{"id":"rs_abyss_{}","type":"reasoning","status":"completed","summary":[{{"type":"summary_text","text":"{}"}}],"content":[{{"type":"reasoning_text","text":"{}"}}]}}"#,
                seq, r_esc, r_esc
            ));
        }
    }
    if !turn.content.is_empty() || turn.tool_calls.is_empty() {
        output_items.push(format!(
            r#"{{"id":"msg_abyss_{}","type":"message","status":"completed","role":"assistant","content":[{{"type":"output_text","text":"{}","annotations":[]}}]}}"#,
            seq,
            json_escape(&turn.content)
        ));
    }
    for (idx, tc) in turn.tool_calls.iter().enumerate() {
        output_items.push(format!(
            r#"{{"id":"fc_abyss_{}_{}","type":"function_call","status":"completed","call_id":"{}","name":"{}","arguments":"{}"}}"#,
            seq,
            idx,
            json_escape(&tc.id),
            json_escape(&tc.name),
            json_escape(&tc.arguments),
        ));
    }

    let usage_json = format!(
        r#"{{"input_tokens":{},"input_tokens_details":{{"cached_tokens":{}}},"output_tokens":{},"total_tokens":{}}}"#,
        summary.prompt_tokens,
        summary.cached_tokens,
        summary.tokens.len(),
        summary.prompt_tokens + summary.tokens.len(),
    );

    format!(
        r#"{{"id":"{}","object":"response","created_at":{},"status":"{}","model":"{}","output":[{}],"output_text":"{}","usage":{},"timings":{}}}"#,
        resp_id,
        created_at,
        status,
        json_escape(model_name),
        output_items.join(","),
        json_escape(&turn.content),
        usage_json,
        format_summary_timings_json(summary),
    )
}

fn handle_concurrent_responses(
    st: &ServerSharedState,
    body: &str,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let req_json = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => return write_openai_error(sock, 400, "Request body must be a JSON object", None),
        Err(e) => return write_openai_error(sock, 400, &e.to_string(), None),
    };

    let meta = st.sched.metadata();
    let prev_id = req_json
        .get("previous_response_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());

    let prev_state = if let Some(pid) = prev_id {
        let guard = st.responses.lock().unwrap();
        match guard.get(pid) {
            Some(s) => Some(s),
            None => {
                return write_openai_error(
                    sock,
                    400,
                    &format!("Unknown or expired previous_response_id '{}'", pid),
                    Some("previous_response_id"),
                );
            }
        }
    } else {
        None
    };

    let prev_tools = prev_state.as_ref().and_then(|p| p.tools.clone());
    let (mut messages, explicit_tools) =
        match build_messages_from_responses_request(&req_json, prev_state) {
            Ok(v) => v,
            Err(msg) => return write_openai_error(sock, 400, &msg, Some("input")),
        };
    let tools = explicit_tools.or(prev_tools);

    let tool_choice = match req_json.get("tool_choice") {
        Some(tc_val) => match ToolChoice::from_json(tc_val) {
            Ok(tc) => tc,
            Err(msg) => return write_openai_error(sock, 400, &msg, Some("tool_choice")),
        },
        None => ToolChoice::Auto,
    };

    let is_qwen4_chat = st.sched.is_qwen4_chat();
    let effort_val_opt = req_json
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .or_else(|| req_json.get("reasoning_effort"));
    let mut req_inkling_effort = meta.inkling_reasoning_effort;
    let req_effort = if meta.is_inkling_chat {
        if let Some(ev) = effort_val_opt {
            if !ev.is_null() {
                if let Some(es) = ev.as_str() {
                    match InklingReasoningEffort::from_api_str(es) {
                        Ok(eff) => req_inkling_effort = eff,
                        Err(msg) => {
                            return write_openai_error(sock, 400, &msg, Some("reasoning.effort"));
                        }
                    }
                } else if let Some(num) = ev.as_f64() {
                    req_inkling_effort = InklingReasoningEffort::Numeric(num);
                }
            }
        }
        meta.reasoning_effort
    } else if is_qwen4_chat {
        if let Some(ev) = effort_val_opt {
            if ev.is_null() {
                meta.reasoning_effort
            } else if let Some(es) = ev.as_str() {
                match ReasoningEffort::validate_qwen4_api_str(es) {
                    Ok(eff) => eff,
                    Err(msg) => return write_openai_error(sock, 400, &msg, Some("reasoning.effort")),
                }
            } else {
                return write_openai_error(
                    sock,
                    400,
                    "reasoning.effort must be a string",
                    Some("reasoning.effort"),
                );
            }
        } else {
            meta.reasoning_effort
        }
    } else if let Some(ev) = effort_val_opt {
        if let Some(es) = ev.as_str() {
            match ReasoningEffort::validate_api_str(es) {
                Ok(eff) => eff,
                Err(msg) => return write_openai_error(sock, 400, &msg, Some("reasoning.effort")),
            }
        } else {
            meta.reasoning_effort
        }
    } else {
        meta.reasoning_effort
    };

    let max_output_tokens = req_json
        .get("max_output_tokens")
        .and_then(|v| v.as_usize())
        .or_else(|| req_json.get("max_tokens").and_then(|v| v.as_usize()))
        .unwrap_or(st.cfg.default_n_predict);

    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let store_flag = req_json
        .get("store")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let default_model = meta
        .aliases
        .first()
        .map(|s| s.as_str())
        .unwrap_or("abyss-moe");
    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(default_model);

    let (sampling, seed) = build_sampling_params(&req_json, meta.default_sampling);
    let no_draft = req_json
        .get("bench_no_draft")
        .or_else(|| req_json.get("no_draft"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stop_sequences = extract_stop_sequences(req_json.get("stop"));
    let session_key = extract_session_key(&req_json);

    let (prompt_tokens, rendered_prompt, sys_prefix_toks, starts_in_thinking, schemas, tools_enabled) =
        if meta.is_inkling_chat {
            let ink_tools: Option<&[JsonValue]> = if tool_choice == ToolChoice::None {
                None
            } else {
                tools.as_deref()
            };
            let rendered = match render_inkling_chat_prompt(
                &messages,
                ink_tools,
                &InklingChatRenderOptions {
                    reasoning_effort: req_inkling_effort,
                },
            ) {
                Ok(r) => r,
                Err(msg) => return write_openai_error(sock, 400, &msg, Some("input")),
            };
            let (toks, sys_toks) =
                prepare_prompt_tokens(&st.sched, &rendered.prompt, rendered.system_prefix_bytes);
            (
                toks,
                rendered.prompt,
                sys_toks,
                false,
                ToolSchemaMap::default(),
                ink_tools.map(|t| !t.is_empty()).unwrap_or(false),
            )
        } else if is_qwen4_chat {
            let tools_slice = tools.as_deref();
            let q4_opts = Qwen4ChatRenderOptions {
                reasoning_effort: req_effort,
                enable_thinking: None,
                preserve_thinking: Some(true),
                tool_choice: tool_choice.clone(),
                add_generation_prompt: true,
            };
            let schemas = ToolSchemaMap::from_tools(tools_slice);
            let enabled = tools_slice.map(|t| !t.is_empty()).unwrap_or(false)
                && tool_choice != ToolChoice::None;
            if let Some(tok) = st.sched.qwen4_tokenizer() {
                let encoded = match encode_qwen4_chat_prompt(tok, &messages, tools_slice, &q4_opts) {
                    Ok(e) => e,
                    Err(msg) => return write_openai_error(sock, 400, &msg, Some("input")),
                };
                (
                    encoded.tokens,
                    encoded.prompt,
                    encoded.system_prefix_tokens,
                    encoded.starts_in_thinking,
                    schemas,
                    enabled,
                )
            } else {
                let rendered = match render_qwen4_chat_prompt(&messages, tools_slice, &q4_opts) {
                    Ok(r) => r,
                    Err(msg) => return write_openai_error(sock, 400, &msg, Some("input")),
                };
                let (toks, sys_toks) =
                    prepare_prompt_tokens(&st.sched, &rendered.prompt, rendered.system_prefix_bytes);
                (
                    toks,
                    rendered.prompt,
                    sys_toks,
                    rendered.starts_in_thinking,
                    schemas,
                    enabled,
                )
            }
        } else {
            let tools_slice = tools.as_deref();
            let render_opts = ChatRenderOptions {
                reasoning_effort: req_effort,
                enable_thinking: None,
                preserve_thinking: Some(true),
                tool_choice: tool_choice.clone(),
                add_vision_id: false,
            };
            let rendered = match render_qwen38_chat_prompt(&messages, tools_slice, &render_opts) {
                Ok(r) => r,
                Err(msg) => return write_openai_error(sock, 400, &msg, Some("input")),
            };
            let schemas = ToolSchemaMap::from_tools(tools_slice);
            let enabled = tools_slice.map(|t| !t.is_empty()).unwrap_or(false)
                && tool_choice != ToolChoice::None;
            let (toks, sys_toks) =
                prepare_prompt_tokens(&st.sched, &rendered.prompt, rendered.system_prefix_bytes);
            (
                toks,
                rendered.prompt,
                sys_toks,
                rendered.starts_in_thinking,
                schemas,
                enabled,
            )
        };

    let req_id = st.sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    let sreq = ScheduledRequest::new(
        req_id,
        prompt_tokens,
        rendered_prompt,
        sys_prefix_toks,
        max_output_tokens,
        true,
        stop_sequences,
        sampling,
        seed,
        no_draft,
        session_key,
        tx,
    );
    if let Err(e) = st.sched.submit(sreq) {
        return write_json_response(sock, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e)));
    }

    let seq = next_seq();
    let resp_id = format!("resp_abyss_{}", seq);
    let call_id_prefix = format!("call_abyss_{}", seq);
    let created_at = unix_timestamp_secs();

    let (summary, turn) = if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if sock.write_all(header.as_bytes()).is_err() {
            st.sched.cancel(req_id);
            return Ok(());
        }
        let created_ev = format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"{}\",\"object\":\"response\",\"created_at\":{},\"status\":\"in_progress\",\"model\":\"{}\",\"output\":[]}}}}\n\nevent: response.in_progress\ndata: {{\"type\":\"response.in_progress\",\"response\":{{\"id\":\"{}\",\"object\":\"response\",\"created_at\":{},\"status\":\"in_progress\",\"model\":\"{}\",\"output\":[]}}}}\n\n",
            resp_id,
            created_at,
            json_escape(model_name),
            resp_id,
            created_at,
            json_escape(model_name),
        );
        if sock.write_all(created_ev.as_bytes()).is_err() {
            st.sched.cancel(req_id);
            return Ok(());
        }
        let _ = sock.flush();

        let mut ink_parser = if meta.is_inkling_chat {
            Some(InklingStreamParser::new(&call_id_prefix))
        } else {
            None
        };
        let qwen4_tok = st.sched.qwen4_tokenizer();
        let mut qwen4_parser = if is_qwen4_chat {
            Some(
                Qwen4StreamParser::new(starts_in_thinking, &schemas, &call_id_prefix)
                    .with_parse_tool_calls(tools_enabled),
            )
        } else {
            None
        };
        let mut qwen4_utf8 = Utf8StreamDecoder::new();
        let mut qwen_parser = if !meta.is_inkling_chat && !is_qwen4_chat {
            Some(
                Qwen38StreamParser::new(starts_in_thinking, &schemas, &call_id_prefix)
                    .with_parse_tool_calls(tools_enabled),
            )
        } else {
            None
        };
        let mut qwen_events: Vec<StreamEvent> = Vec::with_capacity(4);
        let mut acc_reasoning = String::new();
        let mut acc_content = String::new();
        let mut acc_tool_calls: Vec<NormalizedToolCall> = Vec::new();
        let mut msg_opened = false;
        let msg_item_id = format!("msg_abyss_{}", seq);

        let summary = loop {
            match recv_event_with_disconnect_watch(&rx, Some(sock)) {
                Ok(StreamEventMsg::Token { piece, token_id }) => {
                    let mut deltas: Vec<(Option<String>, Option<String>, Option<NormalizedToolCall>)> =
                        Vec::new();
                    if let Some(ref mut ip) = ink_parser {
                        for ev in ip.push(&piece) {
                            match ev {
                                InklingStreamEvent::Reasoning(r) => deltas.push((Some(r), None, None)),
                                InklingStreamEvent::Content(c) => deltas.push((None, Some(c), None)),
                                InklingStreamEvent::ToolCall(tc) => deltas.push((
                                    None,
                                    None,
                                    Some(NormalizedToolCall {
                                        id: tc.id,
                                        name: tc.name,
                                        arguments: tc.arguments,
                                    }),
                                )),
                            }
                        }
                    } else if let Some(ref mut p4) = qwen4_parser {
                        if let Some(tok) = qwen4_tok {
                            p4.push_token(token_id, tok, &mut qwen4_utf8, &mut qwen_events);
                        } else {
                            p4.push(&piece, &mut qwen_events);
                        }
                        for ev in qwen_events.drain(..) {
                            match ev {
                                StreamEvent::Reasoning(r) => deltas.push((Some(r), None, None)),
                                StreamEvent::Content(c) => deltas.push((None, Some(c), None)),
                                StreamEvent::ToolCall(tc) => deltas.push((
                                    None,
                                    None,
                                    Some(NormalizedToolCall {
                                        id: tc.id,
                                        name: tc.name,
                                        arguments: tc.arguments,
                                    }),
                                )),
                            }
                        }
                    } else if let Some(ref mut qp) = qwen_parser {
                        qp.push(&piece, &mut qwen_events);
                        for ev in qwen_events.drain(..) {
                            match ev {
                                StreamEvent::Reasoning(r) => deltas.push((Some(r), None, None)),
                                StreamEvent::Content(c) => deltas.push((None, Some(c), None)),
                                StreamEvent::ToolCall(tc) => deltas.push((
                                    None,
                                    None,
                                    Some(NormalizedToolCall {
                                        id: tc.id,
                                        name: tc.name,
                                        arguments: tc.arguments,
                                    }),
                                )),
                            }
                        }
                    }

                    for (r_opt, c_opt, tc_opt) in deltas {
                        if let Some(r) = r_opt {
                            acc_reasoning.push_str(&r);
                            let ev = format!(
                                "event: response.reasoning_text.delta\ndata: {{\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_abyss_{}\",\"delta\":\"{}\"}}\n\n",
                                seq,
                                json_escape(&r)
                            );
                            if sock.write_all(ev.as_bytes()).is_err() {
                                st.sched.cancel(req_id);
                                return Ok(());
                            }
                        }
                        if let Some(c) = c_opt {
                            if !msg_opened {
                                let open_ev = format!(
                                    "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{{\"id\":\"{}\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}}}\n\nevent: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}}}\n\n",
                                    msg_item_id, msg_item_id
                                );
                                if sock.write_all(open_ev.as_bytes()).is_err() {
                                    st.sched.cancel(req_id);
                                    return Ok(());
                                }
                                msg_opened = true;
                            }
                            acc_content.push_str(&c);
                            let ev = format!(
                                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                                msg_item_id,
                                json_escape(&c)
                            );
                            if sock.write_all(ev.as_bytes()).is_err() {
                                st.sched.cancel(req_id);
                                return Ok(());
                            }
                        }
                        if let Some(tc) = tc_opt {
                            let fc_idx = acc_tool_calls.len();
                            let fc_id = format!("fc_abyss_{}_{}", seq, fc_idx);
                            let ev = format!(
                                "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":{},\"item\":{{\"id\":\"{}\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"{}\",\"name\":\"{}\",\"arguments\":\"\"}}}}\n\nevent: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"{}\",\"output_index\":{},\"delta\":\"{}\"}}\n\nevent: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"{}\",\"output_index\":{},\"arguments\":\"{}\"}}\n\nevent: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":{},\"item\":{{\"id\":\"{}\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"{}\",\"name\":\"{}\",\"arguments\":\"{}\"}}}}\n\n",
                                fc_idx + usize::from(msg_opened),
                                fc_id,
                                json_escape(&tc.id),
                                json_escape(&tc.name),
                                fc_id,
                                fc_idx + usize::from(msg_opened),
                                json_escape(&tc.arguments),
                                fc_id,
                                fc_idx + usize::from(msg_opened),
                                json_escape(&tc.arguments),
                                fc_idx + usize::from(msg_opened),
                                fc_id,
                                json_escape(&tc.id),
                                json_escape(&tc.name),
                                json_escape(&tc.arguments),
                            );
                            acc_tool_calls.push(tc);
                            if sock.write_all(ev.as_bytes()).is_err() {
                                st.sched.cancel(req_id);
                                return Ok(());
                            }
                        }
                    }
                    let _ = sock.flush();
                }
                Ok(StreamEventMsg::Finished(sum)) => break sum,
                Ok(StreamEventMsg::Error(err)) => {
                    let ev = format!(
                        "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\n",
                        json_escape(&err)
                    );
                    let _ = sock.write_all(ev.as_bytes());
                    let _ = sock.flush();
                    return Ok(());
                }
                Err(_) => {
                    st.sched.cancel(req_id);
                    return Ok(());
                }
            }
        };

        // Flush remaining parser buffers cleanly.
        if let Some(ref mut ip) = ink_parser {
            for ev in ip.finish() {
                match ev {
                    InklingStreamEvent::Reasoning(r) => acc_reasoning.push_str(&r),
                    InklingStreamEvent::Content(c) => {
                        acc_content.push_str(&c);
                        let delta_ev = format!(
                            "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                            msg_item_id,
                            json_escape(&c)
                        );
                        let _ = sock.write_all(delta_ev.as_bytes());
                    }
                    InklingStreamEvent::ToolCall(tc) => {
                        let fc_idx = acc_tool_calls.len();
                        let fc_id = format!("fc_abyss_{}_{}", seq, fc_idx);
                        let ev = format!(
                            "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"{}\",\"output_index\":{},\"delta\":\"{}\"}}\n\n",
                            fc_id,
                            fc_idx + usize::from(msg_opened),
                            json_escape(&tc.arguments),
                        );
                        let _ = sock.write_all(ev.as_bytes());
                        acc_tool_calls.push(NormalizedToolCall {
                            id: tc.id,
                            name: tc.name,
                            arguments: tc.arguments,
                        });
                    }
                }
            }
        } else if let Some(ref mut p4) = qwen4_parser {
            if qwen4_tok.is_some() {
                p4.finish_tokens(&mut qwen4_utf8, &mut qwen_events);
            } else {
                p4.finish(&mut qwen_events);
            }
            for ev in qwen_events.drain(..) {
                match ev {
                    StreamEvent::Reasoning(r) => acc_reasoning.push_str(&r),
                    StreamEvent::Content(c) => {
                        acc_content.push_str(&c);
                        let delta_ev = format!(
                            "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                            msg_item_id,
                            json_escape(&c)
                        );
                        let _ = sock.write_all(delta_ev.as_bytes());
                    }
                    StreamEvent::ToolCall(tc) => {
                        acc_tool_calls.push(NormalizedToolCall {
                            id: tc.id,
                            name: tc.name,
                            arguments: tc.arguments,
                        });
                    }
                }
            }
        } else if let Some(ref mut qp) = qwen_parser {
            qp.finish(&mut qwen_events);
            for ev in qwen_events.drain(..) {
                match ev {
                    StreamEvent::Reasoning(r) => acc_reasoning.push_str(&r),
                    StreamEvent::Content(c) => {
                        acc_content.push_str(&c);
                        let delta_ev = format!(
                            "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                            msg_item_id,
                            json_escape(&c)
                        );
                        let _ = sock.write_all(delta_ev.as_bytes());
                    }
                    StreamEvent::ToolCall(tc) => {
                        let fc_idx = acc_tool_calls.len();
                        let fc_id = format!("fc_abyss_{}_{}", seq, fc_idx);
                        let ev = format!(
                            "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"{}\",\"output_index\":{},\"delta\":\"{}\"}}\n\n",
                            fc_id,
                            fc_idx + usize::from(msg_opened),
                            json_escape(&tc.arguments),
                        );
                        let _ = sock.write_all(ev.as_bytes());
                        acc_tool_calls.push(NormalizedToolCall {
                            id: tc.id,
                            name: tc.name,
                            arguments: tc.arguments,
                        });
                    }
                }
            }
        }

        let turn = NormalizedAssistantTurn {
            reasoning: if acc_reasoning.is_empty() {
                None
            } else {
                Some(acc_reasoning)
            },
            content: acc_content,
            tool_calls: acc_tool_calls,
        };

        if msg_opened {
            let done_txt = format!(
                "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"text\":\"{}\"}}\n\nevent: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{{\"id\":\"{}\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\",\"annotations\":[]}}]}}}}\n\n",
                msg_item_id,
                json_escape(&turn.content),
                msg_item_id,
                json_escape(&turn.content),
            );
            let _ = sock.write_all(done_txt.as_bytes());
        }

        let full_resp_json =
            build_responses_object_json(&resp_id, created_at, model_name, &turn, &summary, seq);
        let done_ev = format!(
            "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{}}}\n\n",
            full_resp_json
        );
        let _ = sock.write_all(done_ev.as_bytes());
        let _ = sock.flush();
        (summary, turn)
    } else {
        let summary = match collect_non_stream(st, req_id, &rx, Some(sock)) {
            Ok(s) => s,
            Err(Some(err)) => return write_openai_error(sock, 500, &err, None),
            Err(None) => return Ok(()),
        };
        let turn = if meta.is_inkling_chat {
            let parsed = parse_inkling_output(&summary.full_text, &call_id_prefix);
            NormalizedAssistantTurn {
                reasoning: parsed.reasoning_content,
                content: parsed.content,
                tool_calls: parsed
                    .tool_calls
                    .into_iter()
                    .map(|tc| NormalizedToolCall {
                        id: tc.id,
                        name: tc.name,
                        arguments: tc.arguments,
                    })
                    .collect(),
            }
        } else if is_qwen4_chat {
            let parsed = if let Some(tok) = st.sched.qwen4_tokenizer() {
                parse_qwen4_assistant_response_ids(
                    &summary.tokens,
                    tok,
                    starts_in_thinking,
                    tools_enabled,
                    &schemas,
                    &call_id_prefix,
                )
            } else {
                parse_complete_qwen4_output_with_tools(
                    &summary.full_text,
                    starts_in_thinking,
                    tools_enabled,
                    &schemas,
                    &call_id_prefix,
                )
            };
            NormalizedAssistantTurn {
                reasoning: parsed.reasoning_content,
                content: parsed.content,
                tool_calls: parsed
                    .tool_calls
                    .into_iter()
                    .map(|tc| NormalizedToolCall {
                        id: tc.id,
                        name: tc.name,
                        arguments: tc.arguments,
                    })
                    .collect(),
            }
        } else {
            let parsed = parse_complete_output_with_tools(
                &summary.full_text,
                starts_in_thinking,
                tools_enabled,
                &schemas,
                &call_id_prefix,
            );
            NormalizedAssistantTurn {
                reasoning: parsed.reasoning_content,
                content: parsed.content,
                tool_calls: parsed
                    .tool_calls
                    .into_iter()
                    .map(|tc| NormalizedToolCall {
                        id: tc.id,
                        name: tc.name,
                        arguments: tc.arguments,
                    })
                    .collect(),
            }
        };
        let resp_body =
            build_responses_object_json(&resp_id, created_at, model_name, &turn, &summary, seq);
        write_json_response(sock, 200, &resp_body)?;
        (summary, turn)
    };

    let _ = summary;
    if store_flag {
        messages.push(assistant_turn_to_chat_message(&turn));
        let mut guard = st.responses.lock().unwrap();
        guard.insert(resp_id, StoredResponseState { messages, tools });
    }
    Ok(())
}

// ============================================================================
// POST /v1/completions (Concurrent Raw Text Completion)
// ============================================================================

fn handle_concurrent_text_completions(
    st: &ServerSharedState,
    body: &str,
    sock: &mut TcpStream,
) -> Result<(), String> {
    let req_json = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => return write_openai_error(sock, 400, "Request body must be a JSON object", None),
        Err(e) => return write_openai_error(sock, 400, &e.to_string(), None),
    };

    let meta = st.sched.metadata();
    let prompt = req_json
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("Hello");
    let max_tokens = req_json
        .get("max_tokens")
        .and_then(|v| v.as_usize())
        .or_else(|| req_json.get("n_predict").and_then(|v| v.as_usize()))
        .unwrap_or(st.cfg.default_n_predict);
    let default_model = meta
        .aliases
        .first()
        .map(|s| s.as_str())
        .unwrap_or("abyss-moe");
    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(default_model);

    let (sampling, seed) = build_sampling_params(&req_json, meta.default_sampling);
    let stop_sequences = extract_stop_sequences(req_json.get("stop"));
    let session_key = extract_session_key(&req_json);
    let (prompt_tokens, _) = prepare_prompt_tokens(&st.sched, prompt, 0);

    let req_id = st.sched.alloc_req_id();
    let (tx, rx) = mpsc::channel();
    let sreq = ScheduledRequest::new(
        req_id,
        prompt_tokens,
        prompt.to_string(),
        0,
        max_tokens,
        true,
        stop_sequences,
        sampling,
        seed,
        false,
        session_key,
        tx,
    );
    if let Err(e) = st.sched.submit(sreq) {
        return write_json_response(sock, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e)));
    }

    let summary = match collect_non_stream(st, req_id, &rx, Some(sock)) {
        Ok(s) => s,
        Err(Some(err)) => return write_openai_error(sock, 500, &err, None),
        Err(None) => return Ok(()),
    };
    let finish_reason = resolve_finish_reason(false, summary.stop_reason);
    let created = unix_timestamp_secs();
    let resp_body = format!(
        r#"{{"id":"cmpl-abyss-{}","object":"text_completion","created":{},"model":"{}","choices":[{{"index":0,"text":"{}","finish_reason":"{}"}}],"usage":{},"timings":{}}}"#,
        next_seq(),
        created,
        json_escape(model_name),
        json_escape(&summary.full_text),
        finish_reason,
        format_summary_usage_json(&summary),
        format_summary_timings_json(&summary),
    );
    write_json_response(sock, 200, &resp_body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_kv::KV_PAGE_SIZE;
    use crate::sampler::PhiloxRng;
    use crate::scheduler::{
        B1DecodeStepResult, B1SpecStepResult, BackendMetadata, BatchedDecodeItem,
        BatchedDecodeStepResult,
    };
    use std::io::Read;

    /// Lightweight HTTP-testable mock backend emitting Qwen3.8 or Inkling responses cleanly.
    struct HttpMockBackend {
        is_inkling: bool,
        reply_bytes: Vec<u8>,
        slot_step: Vec<usize>,
    }

    impl HttpMockBackend {
        fn new(is_inkling: bool, reply: &str) -> Self {
            Self {
                is_inkling,
                reply_bytes: reply.as_bytes().to_vec(),
                slot_step: vec![0; 8],
            }
        }
    }

    impl ContinuousBatchBackend for HttpMockBackend {
        fn metadata(&self) -> BackendMetadata {
            BackendMetadata {
                ctx_size: 16_384,
                max_slots: 8,
                vocab_size: 260,
                num_kv_pages: 128,
                model_path_display: "/mock/moe.gguf".into(),
                aliases: vec!["mock-moe".into()],
                kv_type: KvCacheType::Q8_0,
                default_sampling: ExtendedSamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                default_seed: 7,
                reasoning_effort: ReasoningEffort::High,
                is_inkling_chat: self.is_inkling,
                inkling_reasoning_effort: InklingReasoningEffort::High,
                supports_dflash2: false,
            }
        }

        fn thread_safe_encoder(&self) -> Option<Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>> {
            Some(Arc::new(|text: &str| {
                text.bytes().map(|b| b as u32).collect()
            }))
        }

        fn encode_text(&self, text: &str) -> Vec<u32> {
            text.bytes().map(|b| b as u32).collect()
        }

        fn is_eog(&self, token_id: u32) -> bool {
            token_id == 259
        }

        fn decode_token_bytes(&self, token_id: u32, out: &mut Vec<u8>) {
            if token_id < 256 {
                out.push(token_id as u8);
            }
        }

        fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
            self.slot_step[slot_id] = 0;
            Ok(())
        }

        fn snapshot_slot(&mut self, slot_id: usize, _pos: usize) -> Result<Vec<u8>, String> {
            Ok((self.slot_step[slot_id] as u64).to_le_bytes().to_vec())
        }

        fn restore_slot(&mut self, slot_id: usize, data: &[u8]) -> Result<(), String> {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&data[..8]);
            self.slot_step[slot_id] = u64::from_le_bytes(arr) as usize;
            Ok(())
        }

        fn prefill_chunk_paged(
            &mut self,
            slot_id: usize,
            tokens: &[u32],
            start_pos: usize,
            block_table: &[u32],
            want_logits: bool,
            fast_gpu_greedy: bool,
            _capture: bool,
        ) -> Result<Option<crate::scheduler::PrefillOutput>, String> {
            assert!(block_table.len() >= (start_pos + tokens.len()).div_ceil(KV_PAGE_SIZE));
            if want_logits {
                self.slot_step[slot_id] = 0;
                let tok = self.reply_bytes.first().copied().map(|b| b as u32).unwrap_or(259);
                if fast_gpu_greedy {
                    Ok(Some(crate::scheduler::PrefillOutput::GreedyToken(tok)))
                } else {
                    let mut logits = vec![-10.0f32; 260];
                    logits[tok as usize] = 10.0;
                    Ok(Some(crate::scheduler::PrefillOutput::FullLogits(logits)))
                }
            } else {
                Ok(None)
            }
        }

        fn step_b1_speculative_paged(
            &mut self,
            slot_id: usize,
            _anchor_token: u32,
            _anchor_pos: usize,
            _block_table: &[u32],
            _sampling: &ExtendedSamplingParams,
            _recent: &[u32],
            _rng: &mut PhiloxRng,
        ) -> Result<B1SpecStepResult, String> {
            self.slot_step[slot_id] += 1;
            let tok = self
                .reply_bytes
                .get(self.slot_step[slot_id])
                .copied()
                .map(|b| b as u32)
                .unwrap_or(259);
            Ok(B1SpecStepResult {
                emitted_tokens: vec![tok],
                ..Default::default()
            })
        }

        fn step_b1_decode_paged(
            &mut self,
            slot_id: usize,
            _token: u32,
            _pos: usize,
            _block_table: &[u32],
            _sampling: &ExtendedSamplingParams,
            _recent: &[u32],
            _rng: &mut PhiloxRng,
        ) -> Result<B1DecodeStepResult, String> {
            self.slot_step[slot_id] += 1;
            let tok = self
                .reply_bytes
                .get(self.slot_step[slot_id])
                .copied()
                .map(|b| b as u32)
                .unwrap_or(259);
            Ok(B1DecodeStepResult {
                token: tok,
                target_ms: 0.1,
            })
        }

        fn step_batched_decode_paged(
            &mut self,
            items: &[BatchedDecodeItem<'_>],
            _recent: &[&[u32]],
            _rngs: &mut [&mut PhiloxRng],
        ) -> Result<BatchedDecodeStepResult, String> {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                self.slot_step[it.slot_id] += 1;
                let tok = self
                    .reply_bytes
                    .get(self.slot_step[it.slot_id])
                    .copied()
                    .map(|b| b as u32)
                    .unwrap_or(259);
                out.push(tok);
            }
            Ok(BatchedDecodeStepResult {
                tokens: out,
                target_ms: 0.1,
            })
        }
    }

    fn send_http(port: u16, req: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        s.write_all(req.as_bytes()).unwrap();
        let _ = s.flush();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn test_concurrent_server_responses_api_chaining_metrics_and_session_purge() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let reply = "<|message_model|><|content_thinking|>Think.<|end_message|><|message_model|><|content_text|>Hello world!<|end_message|><|content_model_end_sampling|>";
        let backend = HttpMockBackend::new(true, reply);
        let srv_cfg = ServerConfig {
            host: "127.0.0.1".into(),
            port,
            default_n_predict: 256,
        };
        let sched_cfg = SchedulerConfig {
            max_running_seqs: 8,
            prefill_chunk_tokens: 128,
            ..Default::default()
        };

        let srv_thread = thread::spawn(move || {
            run_concurrent_server(backend, &srv_cfg, sched_cfg).unwrap();
        });

        // Wait briefly for listener bind.
        for _ in 0..50 {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        // 1. POST /v1/responses (non-streaming, with instructions + flat tool + prompt_cache_key).
        let sys_pad = "You are Hermes orchestrator. ".repeat(12);
        let body1 = format!(
            r#"{{"model":"mock-moe","instructions":"{}","input":"Turn 1 request","prompt_cache_key":"hermes-sess-1","tools":[{{"type":"function","name":"read_file","description":"Read a file","parameters":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}]}}"#,
            sys_pad
        );
        let req1 = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
            body1.len(),
            body1
        );
        let resp1_raw = send_http(port, &req1);
        assert!(resp1_raw.starts_with("HTTP/1.1 200 OK"), "resp1={}", resp1_raw);
        let (_, resp1_body) = resp1_raw.split_once("\r\n\r\n").unwrap();
        let resp1_json = parse_json(resp1_body).unwrap();
        let resp1_id = resp1_json.get("id").unwrap().as_str().unwrap().to_string();
        assert!(resp1_id.starts_with("resp_abyss_"));
        assert_eq!(resp1_json.get("object").unwrap().as_str(), Some("response"));
        assert_eq!(resp1_json.get("output_text").unwrap().as_str(), Some("Hello world!"));

        // 2. POST /v1/responses chained via `previous_response_id` (streaming SSE!).
        let body2 = format!(
            r#"{{"model":"mock-moe","previous_response_id":"{}","input":"Turn 2 follow-up","prompt_cache_key":"hermes-sess-1","stream":true}}"#,
            resp1_id
        );
        let req2 = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
            body2.len(),
            body2
        );
        let resp2_raw = send_http(port, &req2);
        assert!(resp2_raw.contains("text/event-stream"));
        assert!(resp2_raw.contains("event: response.created"));
        assert!(resp2_raw.contains("event: response.output_text.delta"));
        assert!(resp2_raw.contains("event: response.completed"));
        assert!(resp2_raw.contains("Hello world!"));
        // Turn 2 must hit cached prefix tokens from Turn 1!
        assert!(!resp2_raw.contains(r#""cached_tokens":0"#));

        // 3. Concurrent 4-client wave over /v1/chat/completions + /v1/responses simultaneously!
        let mut handles = Vec::new();
        for i in 0..4usize {
            handles.push(thread::spawn(move || {
                let body = format!(
                    r#"{{"model":"mock-moe","stream":true,"messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"Concurrent user {}"}}]}}"#,
                    "Shared system prompt. ".repeat(10),
                    i
                );
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                let raw = send_http(port, &req);
                assert!(raw.contains("data: [DONE]"), "worker {} failed: {}", i, raw);
                let mut reassembled = String::new();
                for line in raw.lines() {
                    if let Some(payload) = line.strip_prefix("data: ") {
                        if payload == "[DONE]" {
                            continue;
                        }
                        if let Ok(obj) = parse_json(payload) {
                            if let Some(choices) = obj.get("choices").and_then(|c| c.as_array()) {
                                if let Some(c0) = choices.first() {
                                    if let Some(txt) = c0
                                        .get("delta")
                                        .and_then(|d| d.get("content"))
                                        .and_then(|s| s.as_str())
                                    {
                                        reassembled.push_str(txt);
                                    }
                                }
                            }
                        }
                    }
                }
                assert_eq!(reassembled, "Hello world!");
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // 4. GET /v1/metrics -> verify zero leaked pinned/private pages!
        let m_raw = send_http(port, "GET /v1/metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let (_, m_body) = m_raw.split_once("\r\n\r\n").unwrap();
        let m_json = parse_json(m_body).unwrap();
        assert_eq!(m_json.get("running_seqs").unwrap().as_usize(), Some(0));
        assert_eq!(m_json.get("kv_pages_pinned").unwrap().as_usize(), Some(0));
        assert_eq!(m_json.get("kv_pages_private").unwrap().as_usize(), Some(0));
        assert!(m_json.get("completed_requests_total").unwrap().as_usize().unwrap() >= 6);

        // 5. DELETE /v1/cache/sessions/hermes-sess-1 -> explicit purge frees session pages!
        let del_raw = send_http(
            port,
            "DELETE /v1/cache/sessions/hermes-sess-1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        assert!(del_raw.starts_with("HTTP/1.1 200 OK"), "del={}", del_raw);
        let (_, del_body) = del_raw.split_once("\r\n\r\n").unwrap();
        let del_json = parse_json(del_body).unwrap();
        assert!(del_json.get("pages_freed").unwrap().as_usize().unwrap() > 0);

        // 6. Clean stop.
        let stop_raw = send_http(
            port,
            "POST /_benchmark/stop HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(stop_raw.starts_with("HTTP/1.1 200 OK"));
        srv_thread.join().unwrap();
    }
}
