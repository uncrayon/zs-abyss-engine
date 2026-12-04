use crate::engine::{AbyssEngine, GenerationRequest};
use crate::inkling_engine::{
    map_reasoning_effort as map_inkling_reasoning_effort, parse_inkling_output,
    render_inkling_chat_prompt, InklingChatRenderOptions, InklingParsedToolCall,
    InklingReasoningEffort, InklingStreamEvent, InklingStreamParser,
};
use crate::openai_json::{json_escape, parse_json, JsonValue};
use crate::quant::KvCacheType;
use crate::qwen38_chat::{
    parse_complete_output, parse_complete_output_with_tools, render_qwen38_chat_prompt,
    ChatRenderOptions, ParsedToolCall, Qwen38StreamParser, StreamEvent, ToolChoice, ToolSchemaMap,
};
use crate::qwen4_chat::{
    encode_qwen4_chat_prompt, parse_complete_qwen4_output_with_tools,
    parse_qwen4_assistant_response_ids, render_qwen4_chat_prompt, Qwen4ChatRenderOptions,
    Qwen4StreamParser,
};
use crate::qwen38_engine::{
    parse_prompt_ids_file, Qwen38Engine, Qwen38GenerateOptions, StopReason,
};
use crate::sampler::SamplingParams;
use crate::tokenizer::{QwenTokenizer, ReasoningEffort};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Maximum HTTP request body size (64 MiB — comfortably holds 250K+ token JSON prompts).
pub const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

static NEXT_REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_request_seq() -> u64 {
    NEXT_REQUEST_SEQ.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub default_n_predict: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 18080,
            default_n_predict: 128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerStopReason {
    Eos,
    Length,
    StopSequence,
}

impl Default for ServerStopReason {
    fn default() -> Self {
        Self::Eos
    }
}

#[derive(Debug, Clone)]
pub struct ServerGenerationOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    pub acceptance_rate: f32,
    pub steps: usize,
    pub draft_ms: f64,
    pub target_ms: f64,
    pub finish_ms: f64,
    pub target_n_past: usize,
    pub draft_inject_pos: i32,
    pub stop_reason: ServerStopReason,
}

#[derive(Debug, Clone, Default)]
pub struct BenchRequestOptions {
    pub prompt_ids_override: Option<Vec<u32>>,
    pub no_draft: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    pub seed: Option<u64>,
    pub stop_sequences: Vec<String>,
}

pub trait ServerEngine {
    fn ctx_size(&self) -> usize;
    fn model_path_display(&self) -> String;
    fn aliases(&self) -> &[String];
    fn kv_type(&self) -> KvCacheType;
    fn set_kv_type(&mut self, kv: KvCacheType) -> Result<(), String>;
    fn sampling(&self) -> SamplingParams;
    fn set_temperature(&mut self, temp: f32);
    fn set_top_p(&mut self, top_p: f32);
    fn set_seed(&mut self, seed: u64);
    fn reasoning_effort(&self) -> ReasoningEffort {
        ReasoningEffort::XHigh
    }
    fn set_reasoning_effort(&mut self, effort: ReasoningEffort);
    /// Returns `true` when this engine serves `Inkling-2-Mini` chat formatting & tool calls.
    fn is_inkling_chat(&self) -> bool {
        false
    }
    /// Returns `true` when this engine serves `Qwen4` (`qwen4moe`) chat formatting & tool calls.
    fn is_qwen4_chat(&self) -> bool {
        false
    }
    /// Optional `QwenTokenizer` for Qwen4 token-ID-aware anti-injection encoding & response parsing.
    fn qwen4_tokenizer(&self) -> Option<&QwenTokenizer> {
        None
    }
    /// Default Inkling-2-Mini `reasoning_effort` when `is_inkling_chat()` is `true`.
    fn inkling_reasoning_effort(&self) -> InklingReasoningEffort {
        map_inkling_reasoning_effort(self.reasoning_effort())
    }
    fn active_slot_tokens(&self) -> usize;
    fn encode_text(&self, text: &str) -> Vec<u32>;
    fn save_slot_file(&self, filename: &str) -> Result<usize, String>;
    fn restore_slot_file(&mut self, filename: &str) -> Result<usize, String>;
    fn erase_slot_state(&mut self) -> usize;
    fn generate_streaming_server(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<ServerGenerationOutput, String>;
}

impl ServerEngine for AbyssEngine {
    fn ctx_size(&self) -> usize {
        self.cfg.ctx_size
    }

    fn model_path_display(&self) -> String {
        self.cfg.model_path.display().to_string()
    }

    fn aliases(&self) -> &[String] {
        &self.cfg.aliases
    }

    fn kv_type(&self) -> KvCacheType {
        self.cfg.kv_type
    }

    fn set_kv_type(&mut self, kv: KvCacheType) -> Result<(), String> {
        self.cfg.kv_type = kv;
        Ok(())
    }

    fn sampling(&self) -> SamplingParams {
        self.cfg.sampling
    }

    fn set_temperature(&mut self, temp: f32) {
        self.cfg.sampling.temperature = temp;
    }

    fn set_top_p(&mut self, top_p: f32) {
        self.cfg.sampling.top_p = top_p;
    }

    fn set_seed(&mut self, seed: u64) {
        self.cfg.seed = seed;
    }

    fn reasoning_effort(&self) -> ReasoningEffort {
        self.cfg.reasoning_effort
    }

    fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        self.cfg.reasoning_effort = effort;
    }

    fn active_slot_tokens(&self) -> usize {
        self.active_slot.as_ref().map(|s| s.tokens.len()).unwrap_or(0)
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn save_slot_file(&self, filename: &str) -> Result<usize, String> {
        self.save_slot(filename).map(|(_, _, n)| n)
    }

    fn restore_slot_file(&mut self, filename: &str) -> Result<usize, String> {
        self.restore_slot(filename)
    }

    fn erase_slot_state(&mut self) -> usize {
        self.erase_slot()
    }

    fn generate_streaming_server(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<ServerGenerationOutput, String> {
        let saved_sampling = self.cfg.sampling;
        let saved_seed = self.cfg.seed;
        if let Some(t) = opts.temperature {
            self.cfg.sampling.temperature = t;
        }
        if let Some(tp) = opts.top_p {
            self.cfg.sampling.top_p = tp;
        }
        if let Some(s) = opts.seed {
            self.cfg.seed = s;
        }
        let saved_draft = if opts.no_draft {
            self.draft_model.take()
        } else {
            None
        };
        let res = self.generate_streaming(req, |piece, tok_id| on_token(piece, tok_id));
        if opts.no_draft {
            self.draft_model = saved_draft;
        }
        self.cfg.sampling = saved_sampling;
        self.cfg.seed = saved_seed;

        let out = res?;
        let ended_with_eog = req.stop_on_eos
            && out
                .tokens
                .last()
                .map(|&t| self.tokenizer.is_eog(t))
                .unwrap_or(false);
        let stop_reason = if ended_with_eog {
            ServerStopReason::Eos
        } else if req.max_new_tokens > 0 && out.tokens.len() >= req.max_new_tokens {
            ServerStopReason::Length
        } else {
            ServerStopReason::Eos
        };

        Ok(ServerGenerationOutput {
            text: out.text,
            tokens: out.tokens,
            prompt_tokens: out.prompt_tokens,
            cached_tokens: out.cached_tokens,
            prefill_ms: out.prefill_ms,
            decode_ms: out.decode_ms,
            tok_per_sec: out.tok_per_sec,
            draft_n: out.spec_stats.draft_tokens_proposed,
            draft_n_accepted: out.spec_stats.draft_tokens_accepted,
            acceptance_rate: out.spec_stats.acceptance_rate(),
            steps: out.spec_stats.verification_steps,
            draft_ms: 0.0,
            target_ms: out.decode_ms,
            finish_ms: 0.0,
            target_n_past: out.target_n_past,
            draft_inject_pos: out.draft_inject_pos,
            stop_reason,
        })
    }
}

impl ServerEngine for Qwen38Engine {
    fn ctx_size(&self) -> usize {
        self.cfg.ctx_size
    }

    fn model_path_display(&self) -> String {
        self.cfg.model_path.display().to_string()
    }

    fn aliases(&self) -> &[String] {
        &self.cfg.aliases
    }

    fn kv_type(&self) -> KvCacheType {
        self.cfg.kv_type
    }

    fn set_kv_type(&mut self, kv: KvCacheType) -> Result<(), String> {
        Qwen38Engine::set_kv_type(self, kv)
    }

    fn sampling(&self) -> SamplingParams {
        self.cfg.sampling
    }

    fn set_temperature(&mut self, temp: f32) {
        self.cfg.sampling.temperature = temp;
    }

    fn set_top_p(&mut self, top_p: f32) {
        self.cfg.sampling.top_p = top_p;
    }

    fn set_seed(&mut self, seed: u64) {
        self.cfg.seed = seed;
    }

    fn reasoning_effort(&self) -> ReasoningEffort {
        self.cfg.reasoning_effort
    }

    fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        self.cfg.reasoning_effort = effort;
    }

    fn active_slot_tokens(&self) -> usize {
        self.active_tokens.len()
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn save_slot_file(&self, _filename: &str) -> Result<usize, String> {
        Err("Slot save to disk is not implemented on Qwen38Engine v2 (use --engine legacy)".into())
    }

    fn restore_slot_file(&mut self, _filename: &str) -> Result<usize, String> {
        Err("Slot restore from disk is not implemented on Qwen38Engine v2 (use --engine legacy)".into())
    }

    fn erase_slot_state(&mut self) -> usize {
        self.reset_cache()
    }

    fn generate_streaming_server(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<ServerGenerationOutput, String> {
        let qwen_opts = Qwen38GenerateOptions {
            prompt_ids_override: opts.prompt_ids_override.as_deref(),
            no_draft: opts.no_draft,
            temperature: opts.temperature,
            top_p: opts.top_p,
            top_k: opts.top_k,
            repeat_penalty: opts.repeat_penalty,
            repeat_last_n: opts.repeat_last_n,
            seed: opts.seed,
            stop_sequences: &opts.stop_sequences,
        };
        let out = self.generate_streaming_ext(req, &qwen_opts, on_token)?;
        let acc_rate = out.stats.acceptance_rate();
        let stop_reason = match out.stop_reason {
            StopReason::Eos => ServerStopReason::Eos,
            StopReason::Length => ServerStopReason::Length,
            StopReason::StopSequence => ServerStopReason::StopSequence,
        };

        Ok(ServerGenerationOutput {
            text: out.text,
            tokens: out.tokens,
            prompt_tokens: out.stats.prompt_tokens,
            cached_tokens: out.stats.cached_tokens,
            prefill_ms: out.stats.prefill_ms,
            decode_ms: out.stats.decode_ms,
            tok_per_sec: out.stats.tok_per_sec,
            draft_n: out.stats.draft_n,
            draft_n_accepted: out.stats.draft_n_accepted,
            acceptance_rate: acc_rate,
            steps: out.stats.steps,
            draft_ms: out.stats.draft_ms,
            target_ms: out.stats.target_ms,
            finish_ms: out.stats.finish_ms,
            target_n_past: out.stats.target_n_past,
            draft_inject_pos: out.stats.draft_inject_pos,
            stop_reason,
        })
    }
}

pub fn run_server(engine: &mut AbyssEngine, cfg: &ServerConfig) -> Result<(), String> {
    run_server_engine(engine, cfg)
}

pub fn run_server_engine<E: ServerEngine>(engine: &mut E, cfg: &ServerConfig) -> Result<(), String> {
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind {}: {}", bind_addr, e))?;
    eprintln!("[abyss] listening on http://{}", bind_addr);

    for stream in listener.incoming() {
        let Ok(mut sock) = stream else {
            continue;
        };
        let _ = sock.set_nodelay(true);
        let raw_req = match read_full_http_request_with_continue(&mut sock, true) {
            Ok(req) => req,
            Err(HttpReadError::PayloadTooLarge) => {
                let _ = write_json_response(
                    &mut sock,
                    413,
                    r#"{"error":{"message":"Request body exceeds 64 MiB limit","type":"invalid_request_error"}}"#,
                );
                let _ = sock.flush();
                continue;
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
                continue;
            }
        };
        if raw_req.is_empty() {
            continue;
        }
        let first_line = raw_req.lines().next().unwrap_or("");
        let mut parts = first_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let path_and_query = parts.next().unwrap_or("");
        let (path, _) = path_and_query.split_once('?').unwrap_or((path_and_query, ""));
        if method == "POST" && path == "/_benchmark/stop" {
            let _ = write_json_response(&mut sock, 200, "{}");
            let _ = sock.flush();
            break;
        }
        let _ = handle_http_request_engine(engine, cfg, &raw_req, &mut sock);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HttpReadError {
    PayloadTooLarge,
    BadRequest(String),
}

pub(crate) fn read_full_http_request_with_continue<S: Read + Write>(
    sock: &mut S,
    send_continue: bool,
) -> Result<String, HttpReadError> {
    let mut data = Vec::with_capacity(65536);
    let mut chunk = [0u8; 65536];
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut header_end: Option<usize> = None;
    let mut sent_continue = false;

    loop {
        let n = match sock.read(&mut chunk) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        data.extend_from_slice(&chunk[..n]);

        if header_end.is_none() {
            if data.len() > 256 * 1024 {
                return Err(HttpReadError::BadRequest("HTTP headers exceed 256 KiB".into()));
            }
            if let Some(pos) = find_subslice(&data, b"\r\n\r\n") {
                let h_end = pos + 4;
                header_end = Some(h_end);
                let headers = String::from_utf8_lossy(&data[..pos]);
                let mut wants_continue = false;
                for line in headers.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let k_low = k.trim().to_ascii_lowercase();
                        let v_trim = v.trim();
                        if k_low == "content-length" {
                            let parsed = v_trim.parse::<usize>().map_err(|_| {
                                HttpReadError::BadRequest("Invalid Content-Length header".into())
                            })?;
                            if parsed > MAX_HTTP_BODY_BYTES {
                                return Err(HttpReadError::PayloadTooLarge);
                            }
                            content_length = Some(parsed);
                        } else if k_low == "transfer-encoding" {
                            if v_trim.to_ascii_lowercase().contains("chunked") {
                                is_chunked = true;
                            }
                        } else if k_low == "expect" {
                            if v_trim.eq_ignore_ascii_case("100-continue") {
                                wants_continue = true;
                            }
                        }
                    }
                }
                drop(headers);
                if let Some(parsed) = content_length {
                    let needed = h_end.saturating_add(parsed);
                    if needed > data.capacity() {
                        data.reserve(needed.saturating_sub(data.len()));
                    }
                }
                if send_continue && wants_continue && !sent_continue {
                    let _ = sock.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                    let _ = sock.flush();
                    sent_continue = true;
                }
            }
        }

        if let Some(h_end) = header_end {
            let body_bytes = &data[h_end..];
            if is_chunked {
                if body_bytes.len() > MAX_HTTP_BODY_BYTES + 1024 * 1024 {
                    return Err(HttpReadError::PayloadTooLarge);
                }
                match decode_chunked_body(body_bytes) {
                    Ok(Some(decoded)) => {
                        let headers_str = String::from_utf8_lossy(&data[..h_end - 4]);
                        let mut out = strip_chunked_header(&headers_str);
                        out.push_str("\r\n\r\n");
                        out.push_str(&String::from_utf8_lossy(&decoded));
                        return Ok(out);
                    }
                    Ok(None) => continue,
                    Err(e) => return Err(HttpReadError::BadRequest(e)),
                }
            } else {
                let target_len = content_length.unwrap_or(0);
                if body_bytes.len() >= target_len {
                    data.truncate(h_end + target_len);
                    break;
                }
            }
        }
    }

    if let Some(h_end) = header_end {
        if is_chunked {
            let decoded = decode_chunked_body(&data[h_end..])
                .map_err(HttpReadError::BadRequest)?
                .ok_or_else(|| HttpReadError::BadRequest("Incomplete chunked HTTP body".into()))?;
            let headers_str = String::from_utf8_lossy(&data[..h_end - 4]);
            let mut out = strip_chunked_header(&headers_str);
            out.push_str("\r\n\r\n");
            out.push_str(&String::from_utf8_lossy(&decoded));
            return Ok(out);
        }
    }

    Ok(String::from_utf8_lossy(&data).into_owned())
}

#[cfg(test)]
fn read_full_http_request(sock: &mut dyn Read) -> String {
    struct ReadOnlyAdapter<'a>(&'a mut dyn Read);
    impl<'a> Read for ReadOnlyAdapter<'a> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }
    impl<'a> Write for ReadOnlyAdapter<'a> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut adapter = ReadOnlyAdapter(sock);
    read_full_http_request_with_continue(&mut adapter, false).unwrap_or_default()
}

fn strip_chunked_header(headers: &str) -> String {
    let mut lines = Vec::new();
    for (idx, line) in headers.split("\r\n").enumerate() {
        if idx > 0 {
            if let Some((k, _)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("transfer-encoding") {
                    continue;
                }
            }
        }
        lines.push(line);
    }
    lines.join("\r\n")
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body.
/// Returns `Ok(None)` when more bytes are needed, `Ok(Some(body))` when complete, or `Err` if invalid.
fn decode_chunked_body(raw: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let mut pos = 0usize;
    let mut decoded = Vec::new();

    loop {
        let Some(crlf_rel) = find_subslice(&raw[pos..], b"\r\n") else {
            return Ok(None);
        };
        let size_line_bytes = &raw[pos..pos + crlf_rel];
        let size_line = std::str::from_utf8(size_line_bytes)
            .map_err(|_| "Invalid UTF-8 in chunk size line".to_string())?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() {
            return Err("Empty HTTP chunk size".into());
        }
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("Invalid hex chunk size '{}'", hex_part))?;
        pos += crlf_rel + 2;

        if chunk_len == 0 {
            // Consume optional trailer headers until terminating empty line `\r\n`.
            loop {
                if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
                    return Ok(Some(decoded));
                }
                let Some(trailer_rel) = find_subslice(&raw[pos..], b"\r\n") else {
                    return Ok(None);
                };
                pos += trailer_rel + 2;
            }
        }

        if decoded.len().saturating_add(chunk_len) > MAX_HTTP_BODY_BYTES {
            return Err("Chunked HTTP body exceeds 64 MiB limit".into());
        }
        if pos + chunk_len + 2 > raw.len() {
            return Ok(None);
        }
        decoded.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if &raw[pos..pos + 2] != b"\r\n" {
            return Err("Missing CRLF after HTTP chunk payload".into());
        }
        pos += 2;
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

pub fn handle_http_request(
    engine: &mut AbyssEngine,
    cfg: &ServerConfig,
    raw_req: &str,
    out: &mut dyn Write,
) -> Result<(), String> {
    handle_http_request_engine(engine, cfg, raw_req, out)
}

pub fn handle_http_request_engine<E: ServerEngine>(
    engine: &mut E,
    cfg: &ServerConfig,
    raw_req: &str,
    out: &mut dyn Write,
) -> Result<(), String> {
    let (headers_part, raw_body) = raw_req
        .split_once("\r\n\r\n")
        .unwrap_or((raw_req, ""));

    let first_line = headers_part.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path_and_query = parts.next().unwrap_or("");
    let (path, query) = path_and_query.split_once('?').unwrap_or((path_and_query, ""));

    // Support chunked requests even when passed directly to handle_http_request_engine.
    let is_chunked = headers_part.lines().skip(1).any(|line| {
        if let Some((k, v)) = line.split_once(':') {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });
    let decoded_chunked_owned: Option<String>;
    let body: &str = if is_chunked {
        match decode_chunked_body(raw_body.as_bytes()) {
            Ok(Some(bytes)) => {
                decoded_chunked_owned = Some(String::from_utf8_lossy(&bytes).into_owned());
                decoded_chunked_owned.as_deref().unwrap_or("")
            }
            Ok(None) => {
                return write_openai_error(out, 400, "Incomplete chunked request body", None);
            }
            Err(e) => {
                return write_openai_error(out, 400, &e, None);
            }
        }
    } else {
        raw_body
    };

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
        return out.write_all(resp.as_bytes()).map_err(|e| e.to_string());
    }

    match (method, path) {
        ("GET", "/health") => write_json_response(out, 200, r#"{"status":"ok"}"#),
        ("POST", "/_benchmark/stop") => write_json_response(out, 200, "{}"),
        ("GET", "/props") => {
            let sampling = engine.sampling();
            let props = format!(
                r#"{{"default_generation_settings":{{"n_ctx":{},"params":{{"temperature":{:.2},"top_p":{:.2}}}}},"total_slots":1,"model_path":"{}","modalities":{{"vision":true,"video":true,"audio":false}},"chat_template_caps":{{"supports_preserve_reasoning":true,"supports_reasoning_effort":true,"supports_tools":true,"supports_parallel_tool_calls":true}}}}"#,
                engine.ctx_size(),
                sampling.temperature,
                sampling.top_p,
                json_escape(&engine.model_path_display()),
            );
            write_json_response(out, 200, &props)
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let mut items = Vec::new();
            let ctx = engine.ctx_size();
            for alias in engine.aliases() {
                items.push(format!(
                    r#"{{"id":"{}","object":"model","owned_by":"abyss","context_length":{},"supports_vision":true}}"#,
                    json_escape(alias),
                    ctx
                ));
            }
            let payload = format!(r#"{{"object":"list","data":[{}]}}"#, items.join(","));
            write_json_response(out, 200, &payload)
        }
        ("GET", "/slots") => {
            let payload = format!(
                r#"[{{"id":0,"is_processing":false,"n_ctx":{},"n_prompt_tokens":{},"kv_type":"{}"}}]"#,
                engine.ctx_size(),
                engine.active_slot_tokens(),
                engine.kv_type().as_str()
            );
            write_json_response(out, 200, &payload)
        }
        ("POST", p) if p.starts_with("/slots/") => handle_slot_action(engine, query, body, out),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(engine, cfg, body, out)
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_text_completions(engine, cfg, body, out)
        }
        _ => write_json_response(
            out,
            404,
            r#"{"error":{"message":"Not Found","type":"not_found"}}"#,
        ),
    }
}

fn handle_slot_action<E: ServerEngine>(
    engine: &mut E,
    query: &str,
    body: &str,
    out: &mut dyn Write,
) -> Result<(), String> {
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
        .unwrap_or("save");
    let filename = parsed_body
        .as_ref()
        .and_then(|v| v.get("filename"))
        .and_then(|v| v.as_str())
        .or_else(|| extract_query_param(query, "filename"))
        .unwrap_or("slot0.bin");

    match action {
        "save" => match engine.save_slot_file(filename) {
            Ok(n_saved) => {
                let resp = format!(
                    r#"{{"id_slot":0,"filename":"{}","n_saved":{}}}"#,
                    json_escape(filename),
                    n_saved
                );
                write_json_response(out, 200, &resp)
            }
            Err(e) => write_json_response(out, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e))),
        },
        "restore" => match engine.restore_slot_file(filename) {
            Ok(n_restored) => {
                let resp = format!(
                    r#"{{"id_slot":0,"filename":"{}","n_restored":{}}}"#,
                    json_escape(filename),
                    n_restored
                );
                write_json_response(out, 200, &resp)
            }
            Err(e) => write_json_response(out, 500, &format!(r#"{{"error":"{}"}}"#, json_escape(&e))),
        },
        "erase" => {
            let n_erased = engine.erase_slot_state();
            let resp = format!(r#"{{"id_slot":0,"n_erased":{}}}"#, n_erased);
            write_json_response(out, 200, &resp)
        }
        other => write_json_response(
            out,
            400,
            &format!(r#"{{"error":"Unsupported slot action '{}'"}}"#, json_escape(other)),
        ),
    }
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

fn handle_chat_completions<E: ServerEngine>(
    engine: &mut E,
    cfg: &ServerConfig,
    body: &str,
    out: &mut dyn Write,
) -> Result<(), String> {
    let req_json = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => return write_openai_error(out, 400, "Request body must be a JSON object", None),
        Err(e) => return write_openai_error(out, 400, &e.to_string(), None),
    };

    let chat_template_kwargs = req_json.get("chat_template_kwargs").or_else(|| {
        req_json
            .get("extra_body")
            .and_then(|eb| eb.get("chat_template_kwargs"))
    });

    // Validate reasoning_effort (per-request; falls back to engine default).
    let is_qwen4_chat = engine.is_qwen4_chat();
    let effort_val_opt = req_json
        .get("reasoning_effort")
        .or_else(|| chat_template_kwargs.and_then(|kw| kw.get("reasoning_effort")));
    let mut req_inkling_effort = engine.inkling_reasoning_effort();
    let req_effort = if engine.is_inkling_chat() {
        if let Some(effort_val) = effort_val_opt {
            if !effort_val.is_null() {
                if let Some(effort_str) = effort_val.as_str() {
                    match InklingReasoningEffort::from_api_str(effort_str) {
                        Ok(eff) => req_inkling_effort = eff,
                        Err(msg) => {
                            return write_openai_error(out, 400, &msg, Some("reasoning_effort"));
                        }
                    }
                } else if let Some(num) = effort_val.as_f64() {
                    req_inkling_effort = InklingReasoningEffort::Numeric(num);
                } else {
                    return write_openai_error(
                        out,
                        400,
                        "reasoning_effort must be a string or number",
                        Some("reasoning_effort"),
                    );
                }
            }
        }
        engine.reasoning_effort()
    } else if is_qwen4_chat {
        if let Some(effort_val) = effort_val_opt {
            if effort_val.is_null() {
                ReasoningEffort::Default
            } else if let Some(effort_str) = effort_val.as_str() {
                match ReasoningEffort::validate_qwen4_api_str(effort_str) {
                    Ok(eff) => eff,
                    Err(msg) => {
                        return write_openai_error(out, 400, &msg, Some("reasoning_effort"));
                    }
                }
            } else {
                return write_openai_error(
                    out,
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
            engine.reasoning_effort()
        } else if let Some(effort_str) = effort_val.as_str() {
            match ReasoningEffort::validate_api_str(effort_str) {
                Ok(eff) => eff,
                Err(msg) => {
                    return write_openai_error(out, 400, &msg, Some("reasoning_effort"));
                }
            }
        } else {
            return write_openai_error(
                out,
                400,
                "reasoning_effort must be a string",
                Some("reasoning_effort"),
            );
        }
    } else {
        engine.reasoning_effort()
    };

    let tool_choice = match req_json.get("tool_choice") {
        Some(tc_val) => match ToolChoice::from_json(tc_val) {
            Ok(tc) => tc,
            Err(msg) => return write_openai_error(out, 400, &msg, Some("tool_choice")),
        },
        None => ToolChoice::Auto,
    };

    let max_tokens = req_json
        .get("max_tokens")
        .and_then(|v| v.as_usize())
        .or_else(|| req_json.get("max_completion_tokens").and_then(|v| v.as_usize()))
        .or_else(|| req_json.get("n_predict").and_then(|v| v.as_usize()))
        .unwrap_or(cfg.default_n_predict);

    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen3.8-27b-q8-dflash2");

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

    let mut bench_opts = BenchRequestOptions {
        prompt_ids_override: None,
        no_draft: req_json
            .get("bench_no_draft")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        temperature: req_json.get("temperature").and_then(|v| v.as_f32()),
        top_p: req_json.get("top_p").and_then(|v| v.as_f32()),
        top_k: req_json
            .get("top_k")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
        repeat_penalty: req_json
            .get("repeat_penalty")
            .or_else(|| req_json.get("repetition_penalty"))
            .and_then(|v| v.as_f32()),
        repeat_last_n: req_json.get("repeat_last_n").and_then(|v| v.as_usize()),
        seed: req_json
            .get("seed")
            .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i as u64))),
        stop_sequences: extract_stop_sequences(req_json.get("stop")),
    };

    if let Some(kv_name) = req_json.get("bench_kv").and_then(|v| v.as_str()) {
        let kv = match KvCacheType::from_str(kv_name) {
            Ok(kv) => kv,
            Err(e) => return write_openai_error(out, 400, &e, Some("bench_kv")),
        };
        if let Err(e) = engine.set_kv_type(kv) {
            return write_openai_error(out, 400, &e, Some("bench_kv"));
        }
    }

    // Preserve exact benchmark prompt-ID override mode when ABYSS_BENCH_PROMPT_IDS is set.
    let is_bench_ids_mode = std::env::var_os("ABYSS_BENCH_PROMPT_IDS").is_some();
    if let Some(ids_path) = std::env::var_os("ABYSS_BENCH_PROMPT_IDS") {
        let ids = match parse_prompt_ids_file(&ids_path) {
            Ok(v) => v,
            Err(e) => {
                return write_json_response(
                    out,
                    500,
                    &format!(r#"{{"error":"{}"}}"#, json_escape(&e)),
                );
            }
        };
        if let Some(text_path) = std::env::var_os("ABYSS_BENCH_PROMPT_TEXT") {
            if let Ok(text) = std::fs::read_to_string(&text_path) {
                let t0 = Instant::now();
                let encoded = engine.encode_text(&text);
                eprintln!(
                    "bench-tokenization {} {:.8} {}",
                    encoded.len(),
                    t0.elapsed().as_secs_f64(),
                    encoded == ids
                );
            }
        }
        engine.erase_slot_state();
        engine.set_seed(424242);
        bench_opts.seed = Some(424242);
        bench_opts.prompt_ids_override = Some(ids);

        let mut gen_req = GenerationRequest::new("", max_tokens);
        gen_req.stop_on_eos = false;
        gen_req.use_chat_template = false;
        return execute_benchmark_chat(engine, &gen_req, &bench_opts, model_name, is_stream, out);
    }

    let _ = is_bench_ids_mode;

    let Some(messages) = req_json.get("messages").and_then(|v| v.as_array()) else {
        return write_openai_error(out, 400, "Missing required array 'messages'", Some("messages"));
    };
    let tools = req_json.get("tools").and_then(|v| v.as_array());

    if engine.is_inkling_chat() {
        if enable_thinking == Some(false) {
            req_inkling_effort = InklingReasoningEffort::None;
        }
        let inkling_tools: Option<&[JsonValue]> = if tool_choice == ToolChoice::None {
            None
        } else {
            tools.map(|t| &t[..])
        };
        return handle_inkling_chat_completions(
            engine,
            messages,
            inkling_tools,
            req_inkling_effort,
            max_tokens,
            model_name,
            is_stream,
            &bench_opts,
            out,
        );
    }

    let (prompt_str, starts_in_thinking, has_image) = if is_qwen4_chat {
        let effective_effort =
            if req_effort == ReasoningEffort::Default && enable_thinking.is_none() {
                engine.reasoning_effort()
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
        if let Some(tok) = engine.qwen4_tokenizer() {
            let encoded = match encode_qwen4_chat_prompt(tok, messages, tools, &q4_opts) {
                Ok(e) => e,
                Err(msg) => return write_openai_error(out, 400, &msg, Some("messages")),
            };
            bench_opts.prompt_ids_override = Some(encoded.tokens);
            (encoded.prompt, encoded.starts_in_thinking, encoded.has_image)
        } else {
            let rendered = match render_qwen4_chat_prompt(messages, tools, &q4_opts) {
                Ok(r) => r,
                Err(msg) => return write_openai_error(out, 400, &msg, Some("messages")),
            };
            (
                rendered.prompt,
                rendered.starts_in_thinking,
                rendered.has_image,
            )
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
            Err(msg) => return write_openai_error(out, 400, &msg, Some("messages")),
        };
        (
            rendered.prompt,
            rendered.starts_in_thinking,
            rendered.has_image,
        )
    };

    let schemas = ToolSchemaMap::from_tools(tools);
    let tools_enabled = tools.map(|t| !t.is_empty()).unwrap_or(false)
        && tool_choice != ToolChoice::None;

    let synth_rgb = if has_image {
        Some(vec![0.3f32; 64 * 64 * 3])
    } else {
        None
    };

    let mut gen_req = GenerationRequest::new(&prompt_str, max_tokens);
    gen_req.use_chat_template = false;
    gen_req.stop_on_eos = true;
    if let Some(ref rgb) = synth_rgb {
        gen_req.image_rgb = Some((rgb, 64, 64));
    }

    let seq = next_request_seq();
    let req_id = format!("chatcmpl-abyss-{}", seq);
    let call_id_prefix = format!("call_abyss_{}", seq);
    let created = unix_timestamp_secs();

    if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        out.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        let _ = out.flush();

        let mut q38_parser = if !is_qwen4_chat {
            Some(
                Qwen38StreamParser::new(starts_in_thinking, &schemas, &call_id_prefix)
                    .with_parse_tool_calls(tools_enabled),
            )
        } else {
            None
        };
        let mut q4_parser = if is_qwen4_chat {
            Some(
                Qwen4StreamParser::new(starts_in_thinking, &schemas, &call_id_prefix)
                    .with_parse_tool_calls(tools_enabled),
            )
        } else {
            None
        };
        let mut sent_role = false;
        let mut emitted_tool_calls = false;
        let mut events_buf: Vec<StreamEvent> = Vec::with_capacity(4);
        let model_esc = json_escape(model_name);

        let gen_result =
            engine.generate_streaming_server(&gen_req, &bench_opts, &mut |piece, tok_id| {
                if !sent_role {
                    let role_chunk = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"token_id\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                        req_id, created, model_esc, tok_id
                    );
                    let _ = out.write_all(role_chunk.as_bytes());
                    sent_role = true;
                }

                if let Some(ref mut p4) = q4_parser {
                    p4.push(piece, &mut events_buf);
                } else if let Some(ref mut p38) = q38_parser {
                    p38.push(piece, &mut events_buf);
                }
                for ev in events_buf.drain(..) {
                    emit_sse_event(
                        out,
                        &req_id,
                        created,
                        &model_esc,
                        Some(tok_id),
                        &ev,
                        &mut emitted_tool_calls,
                    );
                }
                let _ = out.flush();
            });

        let gen_out = match gen_result {
            Ok(o) => o,
            Err(err) => {
                let err_chunk = format!(
                    "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                    json_escape(&err)
                );
                let _ = out.write_all(err_chunk.as_bytes());
                let _ = out.flush();
                return Err(err);
            }
        };

        if !sent_role {
            let role_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                req_id, created, model_esc
            );
            out.write_all(role_chunk.as_bytes())
                .map_err(|e| e.to_string())?;
        }

        // Flush remaining buffered text or completed tool call from parser (NEVER re-sending prior chunks).
        if let Some(ref mut p4) = q4_parser {
            p4.finish(&mut events_buf);
        } else if let Some(ref mut p38) = q38_parser {
            p38.finish(&mut events_buf);
        }
        for ev in events_buf.drain(..) {
            emit_sse_event(
                out,
                &req_id,
                created,
                &model_esc,
                None,
                &ev,
                &mut emitted_tool_calls,
            );
        }

        let finish_reason = resolve_finish_reason(emitted_tool_calls, gen_out.stop_reason);

        // Terminal choice chunk with empty delta and finish_reason.
        let term_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
            req_id, created, model_esc, finish_reason
        );
        out.write_all(term_chunk.as_bytes())
            .map_err(|e| e.to_string())?;

        // Final usage + timings chunk (`choices: []`), always emitted before [DONE].
        let usage_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{},\"timings\":{}}}\n\ndata: [DONE]\n\n",
            req_id,
            created,
            model_esc,
            format_usage_json(&gen_out),
            format_timings_json(&gen_out),
        );
        out.write_all(usage_chunk.as_bytes())
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())
    } else {
        let gen_out = engine.generate_streaming_server(&gen_req, &bench_opts, &mut |_, _| {})?;
        let parsed = if is_qwen4_chat {
            if let Some(tok) = engine.qwen4_tokenizer() {
                parse_qwen4_assistant_response_ids(
                    &gen_out.tokens,
                    tok,
                    starts_in_thinking,
                    tools_enabled,
                    &schemas,
                    &call_id_prefix,
                )
            } else {
                parse_complete_qwen4_output_with_tools(
                    &gen_out.text,
                    starts_in_thinking,
                    tools_enabled,
                    &schemas,
                    &call_id_prefix,
                )
            }
        } else {
            parse_complete_output_with_tools(
                &gen_out.text,
                starts_in_thinking,
                tools_enabled,
                &schemas,
                &call_id_prefix,
            )
        };
        let finish_reason =
            resolve_finish_reason(!parsed.tool_calls.is_empty(), gen_out.stop_reason);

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
            req_id,
            created,
            json_escape(model_name),
            json_escape(&parsed.content),
            reasoning_field,
            tool_calls_field,
            finish_reason,
            format_usage_json(&gen_out),
            format_timings_json(&gen_out),
        );
        write_json_response(out, 200, &resp_body)
    }
}

fn emit_sse_event(
    out: &mut dyn Write,
    req_id: &str,
    created: u64,
    model_esc: &str,
    tok_id: Option<u32>,
    ev: &StreamEvent,
    emitted_tool_calls: &mut bool,
) {
    let tok_field = tok_id
        .map(|id| format!(",\"token_id\":{}", id))
        .unwrap_or_default();
    let chunk = match ev {
        StreamEvent::Reasoning(r) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id,
            created,
            model_esc,
            tok_field,
            json_escape(r)
        ),
        StreamEvent::Content(c) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id,
            created,
            model_esc,
            tok_field,
            json_escape(c)
        ),
        StreamEvent::ToolCall(tc) => {
            *emitted_tool_calls = true;
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
                req_id,
                created,
                model_esc,
                tok_field,
                tc.to_openai_delta_json()
            )
        }
    };
    let _ = out.write_all(chunk.as_bytes());
}

fn emit_inkling_sse_event(
    out: &mut dyn Write,
    req_id: &str,
    created: u64,
    model_esc: &str,
    tok_id: Option<u32>,
    ev: &InklingStreamEvent,
    emitted_tool_calls: &mut bool,
) {
    let tok_field = tok_id
        .map(|id| format!(",\"token_id\":{}", id))
        .unwrap_or_default();
    let chunk = match ev {
        InklingStreamEvent::Reasoning(r) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id,
            created,
            model_esc,
            tok_field,
            json_escape(r)
        ),
        InklingStreamEvent::Content(c) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id,
            created,
            model_esc,
            tok_field,
            json_escape(c)
        ),
        InklingStreamEvent::ToolCall(tc) => {
            *emitted_tool_calls = true;
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\"{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
                req_id,
                created,
                model_esc,
                tok_field,
                tc.to_openai_delta_json()
            )
        }
    };
    let _ = out.write_all(chunk.as_bytes());
}

#[allow(clippy::too_many_arguments)]
fn handle_inkling_chat_completions<E: ServerEngine>(
    engine: &mut E,
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    reasoning_effort: InklingReasoningEffort,
    max_tokens: usize,
    model_name: &str,
    is_stream: bool,
    bench_opts: &BenchRequestOptions,
    out: &mut dyn Write,
) -> Result<(), String> {
    let render_opts = InklingChatRenderOptions { reasoning_effort };
    let rendered = match render_inkling_chat_prompt(messages, tools, &render_opts) {
        Ok(r) => r,
        Err(msg) => return write_openai_error(out, 400, &msg, Some("messages")),
    };

    let mut gen_req = GenerationRequest::new(&rendered.prompt, max_tokens);
    gen_req.use_chat_template = false;
    gen_req.stop_on_eos = true;

    let seq = next_request_seq();
    let req_id = format!("chatcmpl-abyss-{}", seq);
    let call_id_prefix = format!("call_abyss_{}", seq);
    let created = unix_timestamp_secs();

    if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        out.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        let _ = out.flush();

        let mut parser = InklingStreamParser::new(&call_id_prefix);
        let mut sent_role = false;
        let mut emitted_tool_calls = false;
        let model_esc = json_escape(model_name);

        let gen_result =
            engine.generate_streaming_server(&gen_req, bench_opts, &mut |piece, tok_id| {
                if !sent_role {
                    let role_chunk = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"token_id\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                        req_id, created, model_esc, tok_id
                    );
                    let _ = out.write_all(role_chunk.as_bytes());
                    sent_role = true;
                }
                for ev in parser.push(piece) {
                    emit_inkling_sse_event(
                        out,
                        &req_id,
                        created,
                        &model_esc,
                        Some(tok_id),
                        &ev,
                        &mut emitted_tool_calls,
                    );
                }
                let _ = out.flush();
            });

        let gen_out = match gen_result {
            Ok(o) => o,
            Err(err) => {
                let err_chunk = format!(
                    "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                    json_escape(&err)
                );
                let _ = out.write_all(err_chunk.as_bytes());
                let _ = out.flush();
                return Err(err);
            }
        };

        if !sent_role {
            let role_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null}},\"finish_reason\":null}}]}}\n\n",
                req_id, created, model_esc
            );
            out.write_all(role_chunk.as_bytes())
                .map_err(|e| e.to_string())?;
        }

        for ev in parser.finish() {
            emit_inkling_sse_event(
                out,
                &req_id,
                created,
                &model_esc,
                None,
                &ev,
                &mut emitted_tool_calls,
            );
        }

        let finish_reason = resolve_finish_reason(emitted_tool_calls, gen_out.stop_reason);
        let term_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
            req_id, created, model_esc, finish_reason
        );
        out.write_all(term_chunk.as_bytes())
            .map_err(|e| e.to_string())?;

        let usage_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{},\"timings\":{}}}\n\ndata: [DONE]\n\n",
            req_id,
            created,
            model_esc,
            format_usage_json(&gen_out),
            format_timings_json(&gen_out),
        );
        out.write_all(usage_chunk.as_bytes())
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())
    } else {
        let gen_out = engine.generate_streaming_server(&gen_req, bench_opts, &mut |_, _| {})?;
        let parsed = parse_inkling_output(&gen_out.text, &call_id_prefix);
        let finish_reason =
            resolve_finish_reason(!parsed.tool_calls.is_empty(), gen_out.stop_reason);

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
            req_id,
            created,
            json_escape(model_name),
            json_escape(&parsed.content),
            reasoning_field,
            tool_calls_field,
            finish_reason,
            format_usage_json(&gen_out),
            format_timings_json(&gen_out),
        );
        write_json_response(out, 200, &resp_body)
    }
}

pub(crate) fn resolve_finish_reason(has_tool_calls: bool, stop_reason: ServerStopReason) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else if stop_reason == ServerStopReason::Length {
        "length"
    } else {
        "stop"
    }
}

/// Preserves the exact `ABYSS_BENCH_PROMPT_IDS` benchmark SSE & non-streaming contract:
/// 1:1 top-level `"token_id"` per generated token + `"usage"` + `"timings"` + `data: [DONE]`.
fn execute_benchmark_chat<E: ServerEngine>(
    engine: &mut E,
    gen_req: &GenerationRequest,
    bench_opts: &BenchRequestOptions,
    model_name: &str,
    is_stream: bool,
    out: &mut dyn Write,
) -> Result<(), String> {
    let created = unix_timestamp_secs();
    let model_esc = json_escape(model_name);
    if is_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        out.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        let _ = out.flush();

        let gen_result =
            engine.generate_streaming_server(gen_req, bench_opts, &mut |piece, tok_id| {
                let chunk = format!(
                    "data: {{\"id\":\"chatcmpl-abyss\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"token_id\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    created,
                    model_esc,
                    tok_id,
                    json_escape(piece)
                );
                let _ = out.write_all(chunk.as_bytes());
                let _ = out.flush();
            });

        let gen_out = match gen_result {
            Ok(o) => o,
            Err(err) => {
                let err_chunk = format!(
                    "data: {{\"error\":\"{}\"}}\n\ndata: [DONE]\n\n",
                    json_escape(&err)
                );
                let _ = out.write_all(err_chunk.as_bytes());
                let _ = out.flush();
                return Err(err);
            }
        };

        let finish_reason = resolve_finish_reason(false, gen_out.stop_reason);
        let final_chunk = format!(
            "data: {{\"id\":\"chatcmpl-abyss\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{},\"timings\":{}}}\n\ndata: [DONE]\n\n",
            created,
            model_esc,
            finish_reason,
            format_usage_json(&gen_out),
            format_timings_json(&gen_out),
        );
        out.write_all(final_chunk.as_bytes())
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())
    } else {
        let gen_out = engine.generate_streaming_server(gen_req, bench_opts, &mut |_, _| {})?;
        let finish_reason = resolve_finish_reason(false, gen_out.stop_reason);
        let resp_body = format!(
            r#"{{"id":"chatcmpl-abyss","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"{}"}}],"usage":{},"timings":{}}}"#,
            created,
            model_esc,
            json_escape(&gen_out.text),
            finish_reason,
            format_usage_json(&gen_out),
            format_timings_json(&gen_out),
        );
        write_json_response(out, 200, &resp_body)
    }
}

fn handle_text_completions<E: ServerEngine>(
    engine: &mut E,
    cfg: &ServerConfig,
    body: &str,
    out: &mut dyn Write,
) -> Result<(), String> {
    let req_json = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => return write_openai_error(out, 400, "Request body must be a JSON object", None),
        Err(e) => return write_openai_error(out, 400, &e.to_string(), None),
    };

    let prompt = req_json
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("Hello");
    let max_tokens = req_json
        .get("max_tokens")
        .and_then(|v| v.as_usize())
        .or_else(|| req_json.get("n_predict").and_then(|v| v.as_usize()))
        .unwrap_or(cfg.default_n_predict);
    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen3.8-27b-q8-dflash2");

    let req = GenerationRequest::new(prompt, max_tokens);
    let opts = BenchRequestOptions {
        temperature: req_json.get("temperature").and_then(|v| v.as_f32()),
        top_p: req_json.get("top_p").and_then(|v| v.as_f32()),
        top_k: req_json
            .get("top_k")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
        repeat_penalty: req_json
            .get("repeat_penalty")
            .or_else(|| req_json.get("repetition_penalty"))
            .and_then(|v| v.as_f32()),
        seed: req_json
            .get("seed")
            .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i as u64))),
        stop_sequences: extract_stop_sequences(req_json.get("stop")),
        ..Default::default()
    };

    let gen_out = engine.generate_streaming_server(&req, &opts, &mut |_, _| {})?;
    let finish_reason = resolve_finish_reason(false, gen_out.stop_reason);
    let created = unix_timestamp_secs();
    let resp_body = format!(
        r#"{{"id":"cmpl-abyss-{}","object":"text_completion","created":{},"model":"{}","choices":[{{"index":0,"text":"{}","finish_reason":"{}"}}],"usage":{},"timings":{}}}"#,
        next_request_seq(),
        created,
        json_escape(model_name),
        json_escape(&gen_out.text),
        finish_reason,
        format_usage_json(&gen_out),
        format_timings_json(&gen_out),
    );
    write_json_response(out, 200, &resp_body)
}

fn format_usage_json(out: &ServerGenerationOutput) -> String {
    format!(
        r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
        out.prompt_tokens,
        out.tokens.len(),
        out.prompt_tokens + out.tokens.len(),
        out.cached_tokens
    )
}

fn format_timings_json(out: &ServerGenerationOutput) -> String {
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

/// Parses reasoning (`<think>...</think>`) and one or more `<tool_call>` blocks
/// (native Qwen3.8 XML or fallback JSON) using the unified `qwen38_chat` state machine.
pub fn split_reasoning_and_tool_calls(text: &str) -> (Option<String>, String, Option<String>) {
    let schemas = ToolSchemaMap::default();
    let parsed = parse_complete_output(text, false, &schemas, "call_abyss");
    let tool_calls_json = if parsed.tool_calls.is_empty() {
        None
    } else {
        let items: Vec<String> = parsed
            .tool_calls
            .iter()
            .map(ParsedToolCall::to_openai_message_json)
            .collect();
        Some(format!("[{}]", items.join(",")))
    };
    (parsed.reasoning_content, parsed.content, tool_calls_json)
}

pub(crate) fn write_openai_error(
    out: &mut dyn Write,
    status: u16,
    message: &str,
    param: Option<&str>,
) -> Result<(), String> {
    let param_field = param
        .map(|p| format!(",\"param\":\"{}\"", json_escape(p)))
        .unwrap_or_default();
    let body = format!(
        r#"{{"error":{{"message":"{}","type":"invalid_request_error"{}}}}}"#,
        json_escape(message),
        param_field
    );
    write_json_response(out, status, &body)
}

pub(crate) fn write_json_response(out: &mut dyn Write, status: u16, body: &str) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        reason,
        body.len(),
        body
    );
    out.write_all(resp.as_bytes()).map_err(|e| e.to_string())
}

pub(crate) fn extract_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{build_synthetic_qwen38_and_dflash2_ggufs, EngineConfig};
    use std::io::Cursor;

    fn make_test_engine() -> AbyssEngine {
        let (tgt, dft) = build_synthetic_qwen38_and_dflash2_ggufs();
        let mut cfg = EngineConfig::default();
        cfg.slot_save_path = std::env::temp_dir().join("abyss-server-test-slots");
        AbyssEngine::from_gguf_files(tgt, Some(dft), None, cfg).unwrap()
    }

    struct MockServerEngine {
        aliases: Vec<String>,
        pieces: Vec<String>,
        cached_tokens: usize,
        stop_reason: ServerStopReason,
        last_prompt: String,
        last_opts: BenchRequestOptions,
        last_max_tokens: usize,
    }

    impl MockServerEngine {
        fn new(pieces: Vec<&str>, cached_tokens: usize, stop_reason: ServerStopReason) -> Self {
            Self {
                aliases: vec!["qwen3.8-27b-q8-dflash2".into()],
                pieces: pieces.into_iter().map(String::from).collect(),
                cached_tokens,
                stop_reason,
                last_prompt: String::new(),
                last_opts: BenchRequestOptions::default(),
                last_max_tokens: 0,
            }
        }
    }

    impl ServerEngine for MockServerEngine {
        fn ctx_size(&self) -> usize {
            262_144
        }
        fn model_path_display(&self) -> String {
            "/mock/qwen3.8.gguf".into()
        }
        fn aliases(&self) -> &[String] {
            &self.aliases
        }
        fn kv_type(&self) -> KvCacheType {
            KvCacheType::Q8_0
        }
        fn set_kv_type(&mut self, _kv: KvCacheType) -> Result<(), String> {
            Ok(())
        }
        fn sampling(&self) -> SamplingParams {
            SamplingParams::default()
        }
        fn set_temperature(&mut self, _temp: f32) {}
        fn set_top_p(&mut self, _top_p: f32) {}
        fn set_seed(&mut self, _seed: u64) {}
        fn set_reasoning_effort(&mut self, _effort: ReasoningEffort) {}
        fn active_slot_tokens(&self) -> usize {
            self.cached_tokens
        }
        fn encode_text(&self, text: &str) -> Vec<u32> {
            vec![1u32; text.len().max(1)]
        }
        fn save_slot_file(&self, _filename: &str) -> Result<usize, String> {
            Ok(0)
        }
        fn restore_slot_file(&mut self, _filename: &str) -> Result<usize, String> {
            Ok(0)
        }
        fn erase_slot_state(&mut self) -> usize {
            let prev = self.cached_tokens;
            self.cached_tokens = 0;
            prev
        }
        fn generate_streaming_server(
            &mut self,
            req: &GenerationRequest,
            opts: &BenchRequestOptions,
            on_token: &mut dyn FnMut(&str, u32),
        ) -> Result<ServerGenerationOutput, String> {
            self.last_prompt = req.prompt.to_string();
            self.last_opts = opts.clone();
            self.last_max_tokens = req.max_new_tokens;
            let mut full = String::new();
            let mut tokens = Vec::new();
            for (i, p) in self.pieces.iter().enumerate() {
                let tid = (100 + i) as u32;
                tokens.push(tid);
                full.push_str(p);
                on_token(p, tid);
            }
            Ok(ServerGenerationOutput {
                text: full,
                tokens,
                prompt_tokens: 1024,
                cached_tokens: self.cached_tokens,
                prefill_ms: 42.5,
                decode_ms: 100.0,
                tok_per_sec: 40.0,
                draft_n: 10,
                draft_n_accepted: 8,
                acceptance_rate: 0.8,
                steps: 3,
                draft_ms: 10.0,
                target_ms: 85.0,
                finish_ms: 5.0,
                target_n_past: 1024 + self.pieces.len(),
                draft_inject_pos: (1024 + self.pieces.len()) as i32,
                stop_reason: self.stop_reason,
            })
        }
    }

    #[test]
    fn test_server_routes_health_props_models_and_reasoning_validation() {
        let mut engine = make_test_engine();
        let srv_cfg = ServerConfig::default();

        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, "GET /health HTTP/1.1\r\n\r\n", &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("200 OK"));
        assert!(resp.contains(r#"{"status":"ok"}"#));

        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, "GET /props HTTP/1.1\r\n\r\n", &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("\"n_ctx\":262144"));
        assert!(resp.contains("\"supports_preserve_reasoning\":true"));

        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, "GET /v1/models HTTP/1.1\r\n\r\n", &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("qwen3.8-27b-q8-dflash2"));
        assert!(resp.contains("qwen3.8-27b-rocmfp4-mtp"));

        let bad_req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"model\":\"qwen3.8-27b-q8-dflash2\",\"reasoning_effort\":\"minimal\",\"messages\":[{\"role\":\"user\",\"content\":\"t1\"}]}";
        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, bad_req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400 Bad Request"));
    }

    #[test]
    fn test_server_chat_completions_streaming_and_slots() {
        let mut engine = make_test_engine();
        let srv_cfg = ServerConfig {
            default_n_predict: 8,
            ..Default::default()
        };

        let chat_req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"model\":\"qwen3.8-27b-q8-dflash2\",\"reasoning_effort\":\"xhigh\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"t1 t2 t3\"}]}";
        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, chat_req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("200 OK"));
        assert!(resp.contains("\"cached_tokens\":"));
        assert!(resp.contains("\"predicted_per_second\":"));
        assert!(resp.contains("\"draft_ms\":"));
        assert!(resp.contains("\"target_ms\":"));
        assert!(resp.contains("\"finish_ms\":"));
        assert!(resp.contains("\"steps\":"));

        let stream_req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"model\":\"qwen3.8-27b-q8-dflash2\",\"stream\":true,\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"t1 t2 t3 t4\"}]}";
        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, stream_req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("text/event-stream"));
        assert!(resp.contains("\"token_id\":"));
        assert!(resp.contains("data: [DONE]"));

        let stop_req = "POST /_benchmark/stop HTTP/1.1\r\n\r\n{}";
        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, stop_req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("200 OK"));

        let save_req = "POST /slots/0?action=save HTTP/1.1\r\n\r\n{\"filename\":\"http_slot.bin\"}";
        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, save_req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("\"n_saved\":"));

        let restore_req = "POST /slots/0?action=restore HTTP/1.1\r\n\r\n{\"filename\":\"http_slot.bin\"}";
        let mut buf = Vec::new();
        handle_http_request(&mut engine, &srv_cfg, restore_req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains("\"n_restored\":"));
    }

    #[test]
    fn test_split_reasoning_and_tool_calls_parsing() {
        let sample = "<think>\nstep 1\n</think>\nAnswer<tool_call>{\"name\":\"exec\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>";
        let (r, c, tc) = split_reasoning_and_tool_calls(sample);
        assert_eq!(r.as_deref(), Some("step 1"));
        assert_eq!(c, "Answer");
        let tc_json = tc.unwrap();
        assert!(tc_json.contains("\"name\":\"exec\""));
        assert!(tc_json.contains(r#"\"cmd\":\"ls\""#));
    }

    #[test]
    fn test_http_body_with_embedded_crlf_crlf_and_chunked_encoding() {
        // 1. Body containing literal `\r\n\r\n` must NEVER be truncated.
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"note\":\"a\\r\\n\\r\\nb\"}\r\n\r\n";
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut cur = Cursor::new(raw.as_bytes());
        let read_back = read_full_http_request(&mut cur);
        assert_eq!(read_back, raw);
        let (_, extracted_body) = read_back.split_once("\r\n\r\n").unwrap();
        assert_eq!(extracted_body, body);

        // 2. Transfer-Encoding: chunked with multiple chunks, chunk extension, and trailers.
        let p1 = r#"{"model":"qwen3.8-27b-q8-dflash2","messages":[{"role":"user","#;
        let p2 = r#""content":"chunked ok"}]}"#;
        let chunked_raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x};ext=1\r\n{}\r\n{:x}\r\n{}\r\n0\r\nX-Trailer: done\r\n\r\n",
            p1.len(),
            p1,
            p2.len(),
            p2
        );
        let mut cur = Cursor::new(chunked_raw.as_bytes());
        let decoded_req = read_full_http_request(&mut cur);
        let mut engine = MockServerEngine::new(
            vec!["Thinking.\n</think>\n\n", "Chunked reply"],
            0,
            ServerStopReason::Eos,
        );
        let srv_cfg = ServerConfig::default();
        let mut resp_buf = Vec::new();
        handle_http_request_engine(&mut engine, &srv_cfg, &decoded_req, &mut resp_buf).unwrap();
        let resp_str = String::from_utf8(resp_buf).unwrap();
        assert!(resp_str.starts_with("HTTP/1.1 200 OK"));
        let (_, resp_body) = resp_str.split_once("\r\n\r\n").unwrap();
        let resp_json = parse_json(resp_body).unwrap();
        assert_eq!(
            resp_json.get("choices").unwrap().as_array().unwrap()[0]
                .get("message")
                .unwrap()
                .get("content")
                .unwrap()
                .as_str(),
            Some("Chunked reply")
        );
    }

    #[test]
    fn test_streaming_and_non_streaming_exact_parity_for_hermes_parallel_tool_calls() {
        let pieces = vec![
            "Let's inspect ",
            "both files.",
            "\n</th",
            "ink>\n\n",
            "Reading ",
            "now.\n\n",
            "<tool_",
            "call>\n<function=read_file>\n<parameter=path>\n/a.py\n</parameter>\n<parameter=offset>\n10\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=terminal>\n<parameter=command>\npytest -q\n</parameter>\n<parameter=background>\nfalse\n</parameter>\n</function>\n</tool_call>",
        ];

        let req_obj = r#"{
          "model": "qwen3.8-27b-q8-dflash2",
          "messages": [
            {"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": "Check /a.py and run pytest."}
          ],
          "tools": [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}}}}},
            {"type": "function", "function": {"name": "terminal", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "background": {"type": "boolean"}}}}}
          ],
          "max_completion_tokens": 512,
          "temperature": 0.2,
          "top_p": 0.9,
          "top_k": 40,
          "repeat_penalty": 1.05,
          "seed": 777,
          "stop": ["<|endoftext|>", "STOP_NOW"],
          "stream_options": {"include_usage": true},
          "chat_template_kwargs": {"preserve_reasoning": true}
        }"#;

        // 1. Streaming request
        let stream_body = req_obj.replacen('{', "{\"stream\":true,", 1);
        let stream_http = format!("POST /v1/chat/completions HTTP/1.1\r\n\r\n{}", stream_body);
        let mut engine_s = MockServerEngine::new(pieces.clone(), 800, ServerStopReason::Eos);
        let mut s_buf = Vec::new();
        handle_http_request_engine(&mut engine_s, &ServerConfig::default(), &stream_http, &mut s_buf)
            .unwrap();
        let s_resp = String::from_utf8(s_buf).unwrap();

        // Verify request options were forwarded cleanly!
        assert_eq!(engine_s.last_max_tokens, 512);
        assert_eq!(engine_s.last_opts.temperature, Some(0.2));
        assert_eq!(engine_s.last_opts.top_p, Some(0.9));
        assert_eq!(engine_s.last_opts.top_k, Some(40));
        assert_eq!(engine_s.last_opts.repeat_penalty, Some(1.05));
        assert_eq!(engine_s.last_opts.seed, Some(777));
        assert_eq!(
            engine_s.last_opts.stop_sequences,
            vec!["<|endoftext|>".to_string(), "STOP_NOW".to_string()]
        );

        // Reassemble SSE stream identically to OpenAI Python SDK / Hermes.
        let mut sse_reasoning = String::new();
        let mut sse_content = String::new();
        let mut sse_reasoning_chunks = 0usize;
        let mut sse_content_chunks = 0usize;
        let mut sse_tool_calls: Vec<(usize, String, String)> = Vec::new();
        let mut sse_finish_reason: Option<String> = None;
        let mut sse_usage_chunk: Option<JsonValue> = None;
        let mut saw_done = false;

        let (_, sse_body) = s_resp.split_once("\r\n\r\n").unwrap();
        for line in sse_body.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                saw_done = true;
                continue;
            }
            let obj = parse_json(payload).expect("valid SSE JSON chunk");
            let choices = obj.get("choices").unwrap().as_array().unwrap();
            if choices.is_empty() {
                assert!(obj.get("usage").is_some());
                assert!(obj.get("timings").is_some());
                sse_usage_chunk = Some(obj);
                continue;
            }
            let ch0 = &choices[0];
            if let Some(fr) = ch0.get("finish_reason").and_then(|v| v.as_str()) {
                sse_finish_reason = Some(fr.to_string());
            }
            let delta = ch0.get("delta").unwrap();
            if let Some(r) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                sse_reasoning.push_str(r);
                sse_reasoning_chunks += 1;
            }
            if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                sse_content.push_str(c);
                sse_content_chunks += 1;
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").unwrap().as_usize().unwrap();
                    let fn_obj = tc.get("function").unwrap();
                    let name = fn_obj.get("name").unwrap().as_str().unwrap().to_string();
                    let args = fn_obj.get("arguments").unwrap().as_str().unwrap().to_string();
                    sse_tool_calls.push((idx, name, args));
                }
            }
        }
        assert!(saw_done);
        assert!(sse_reasoning_chunks >= 2, "reasoning must stream incrementally");
        assert!(sse_content_chunks >= 2, "content must stream incrementally without re-sending");
        assert_eq!(sse_finish_reason.as_deref(), Some("tool_calls"));
        let usage_obj = sse_usage_chunk.expect("final usage chunk with choices: []");
        assert_eq!(
            usage_obj
                .get("usage")
                .unwrap()
                .get("prompt_tokens_details")
                .unwrap()
                .get("cached_tokens"),
            Some(&JsonValue::Int(800))
        );

        // 2. Non-streaming request
        let nonstream_http = format!("POST /v1/chat/completions HTTP/1.1\r\n\r\n{}", req_obj);
        let mut engine_ns = MockServerEngine::new(pieces, 800, ServerStopReason::Eos);
        let mut ns_buf = Vec::new();
        handle_http_request_engine(
            &mut engine_ns,
            &ServerConfig::default(),
            &nonstream_http,
            &mut ns_buf,
        )
        .unwrap();
        let ns_resp = String::from_utf8(ns_buf).unwrap();
        let (_, ns_body) = ns_resp.split_once("\r\n\r\n").unwrap();
        let ns_json = parse_json(ns_body).unwrap();
        let ns_ch0 = &ns_json.get("choices").unwrap().as_array().unwrap()[0];
        let ns_msg = ns_ch0.get("message").unwrap();

        // Streaming and non-streaming MUST match 100% identically!
        assert_eq!(
            ns_msg.get("reasoning_content").unwrap().as_str().unwrap(),
            sse_reasoning
        );
        assert_eq!(ns_msg.get("content").unwrap().as_str().unwrap(), sse_content);
        assert_eq!(
            ns_ch0.get("finish_reason").unwrap().as_str().unwrap(),
            sse_finish_reason.as_deref().unwrap()
        );
        assert_eq!(sse_reasoning, "Let's inspect both files.");
        assert_eq!(sse_content, "Reading now.");

        let ns_tcs = ns_msg.get("tool_calls").unwrap().as_array().unwrap();
        assert_eq!(ns_tcs.len(), 2);
        assert_eq!(sse_tool_calls.len(), 2);
        for (i, tc) in ns_tcs.iter().enumerate() {
            let fn_obj = tc.get("function").unwrap();
            assert_eq!(sse_tool_calls[i].0, i);
            assert_eq!(sse_tool_calls[i].1, fn_obj.get("name").unwrap().as_str().unwrap());
            assert_eq!(
                sse_tool_calls[i].2,
                fn_obj.get("arguments").unwrap().as_str().unwrap()
            );
        }
        assert_eq!(sse_tool_calls[0].1, "read_file");
        assert_eq!(sse_tool_calls[0].2, r#"{"path":"/a.py","offset":10}"#);
        assert_eq!(sse_tool_calls[1].1, "terminal");
        assert_eq!(
            sse_tool_calls[1].2,
            r#"{"command":"pytest -q","background":false}"#
        );
    }

    #[test]
    fn test_finish_reason_length_when_max_tokens_reached() {
        let req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"model\":\"qwen3.8-27b-q8-dflash2\",\"stream\":true,\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let mut engine =
            MockServerEngine::new(vec!["Still ", "thinking..."], 0, ServerStopReason::Length);
        let mut buf = Vec::new();
        handle_http_request_engine(&mut engine, &ServerConfig::default(), req, &mut buf).unwrap();
        let resp = String::from_utf8(buf).unwrap();
        assert!(resp.contains(r#""finish_reason":"length""#));
    }

    struct MockInklingEngine {
        pieces: Vec<String>,
        captured_prompt: String,
    }

    impl ServerEngine for MockInklingEngine {
        fn ctx_size(&self) -> usize {
            16_384
        }
        fn model_path_display(&self) -> String {
            "Inkling-2-Mini-Native-Q5.gguf".into()
        }
        fn aliases(&self) -> &[String] {
            &[]
        }
        fn kv_type(&self) -> KvCacheType {
            KvCacheType::TurboQuant4
        }
        fn set_kv_type(&mut self, _kv: KvCacheType) -> Result<(), String> {
            Ok(())
        }
        fn sampling(&self) -> SamplingParams {
            SamplingParams::default()
        }
        fn set_temperature(&mut self, _temp: f32) {}
        fn set_top_p(&mut self, _top_p: f32) {}
        fn set_seed(&mut self, _seed: u64) {}
        fn set_reasoning_effort(&mut self, _effort: ReasoningEffort) {}
        fn is_inkling_chat(&self) -> bool {
            true
        }
        fn inkling_reasoning_effort(&self) -> InklingReasoningEffort {
            InklingReasoningEffort::High
        }
        fn active_slot_tokens(&self) -> usize {
            0
        }
        fn encode_text(&self, text: &str) -> Vec<u32> {
            vec![1; text.len().min(8)]
        }
        fn save_slot_file(&self, _filename: &str) -> Result<usize, String> {
            Err("unsupported".into())
        }
        fn restore_slot_file(&mut self, _filename: &str) -> Result<usize, String> {
            Err("unsupported".into())
        }
        fn erase_slot_state(&mut self) -> usize {
            0
        }
        fn generate_streaming_server(
            &mut self,
            req: &GenerationRequest,
            _opts: &BenchRequestOptions,
            on_token: &mut dyn FnMut(&str, u32),
        ) -> Result<ServerGenerationOutput, String> {
            self.captured_prompt = req.prompt.to_string();
            let mut full = String::new();
            let mut tokens = Vec::new();
            for (idx, p) in self.pieces.iter().enumerate() {
                let tid = 100 + idx as u32;
                full.push_str(p);
                tokens.push(tid);
                on_token(p, tid);
            }
            Ok(ServerGenerationOutput {
                text: full,
                tokens,
                prompt_tokens: 32,
                cached_tokens: 0,
                prefill_ms: 1.0,
                decode_ms: 2.0,
                tok_per_sec: 100.0,
                draft_n: 0,
                draft_n_accepted: 0,
                acceptance_rate: 0.0,
                steps: self.pieces.len(),
                draft_ms: 0.0,
                target_ms: 2.0,
                finish_ms: 0.0,
                target_n_past: 32 + self.pieces.len(),
                draft_inject_pos: 0,
                stop_reason: ServerStopReason::Eos,
            })
        }
    }

    #[test]
    fn test_inkling_chat_completions_streaming_and_non_streaming() {
        let pieces: Vec<String> = vec![
            "<|message_model|><|content_thinking|>Let's ",
            "check weather.<|end_message|>",
            "<|message_model|><|content_text|>Checking ",
            "now.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{"city":"NYC"}}<|end_message|>"#,
            "<|content_model_end_sampling|>",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let body = r#"{"model":"inkling-2-mini","reasoning_effort":"max","messages":[{"role":"user","content":"weather in NYC"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#;
        let stream_body = format!("{{\"stream\":true,{}", &body[1..]);

        // 1. Streaming
        let mut eng_s = MockInklingEngine {
            pieces: pieces.clone(),
            captured_prompt: String::new(),
        };
        let mut s_buf = Vec::new();
        handle_http_request_engine(
            &mut eng_s,
            &ServerConfig::default(),
            &format!("POST /v1/chat/completions HTTP/1.1\r\n\r\n{}", stream_body),
            &mut s_buf,
        )
        .unwrap();
        assert!(eng_s.captured_prompt.contains("<|message_user|>"));
        assert!(eng_s.captured_prompt.contains("Thinking effort level: 0.99"));
        let s_resp = String::from_utf8(s_buf).unwrap();
        assert!(s_resp.contains(r#""reasoning_content":"Let's "#));
        assert!(s_resp.contains(r#""content":"Checking "#));
        assert!(s_resp.contains(r#""name":"get_weather""#));
        assert!(s_resp.contains(r#""finish_reason":"tool_calls""#));
        assert!(s_resp.contains("data: [DONE]"));

        // 2. Non-streaming
        let mut eng_ns = MockInklingEngine {
            pieces,
            captured_prompt: String::new(),
        };
        let mut ns_buf = Vec::new();
        handle_http_request_engine(
            &mut eng_ns,
            &ServerConfig::default(),
            &format!("POST /v1/chat/completions HTTP/1.1\r\n\r\n{}", body),
            &mut ns_buf,
        )
        .unwrap();
        let ns_resp = String::from_utf8(ns_buf).unwrap();
        let (_, ns_json_str) = ns_resp.split_once("\r\n\r\n").unwrap();
        let ns_json = parse_json(ns_json_str).unwrap();
        let ch0 = &ns_json.get("choices").unwrap().as_array().unwrap()[0];
        let msg = ch0.get("message").unwrap();
        assert_eq!(
            msg.get("reasoning_content").unwrap().as_str().unwrap(),
            "Let's check weather."
        );
        assert_eq!(msg.get("content").unwrap().as_str().unwrap(), "Checking now.");
        assert_eq!(
            ch0.get("finish_reason").unwrap().as_str().unwrap(),
            "tool_calls"
        );
        let tcs = msg.get("tool_calls").unwrap().as_array().unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(
            tcs[0].get("function").unwrap().get("name").unwrap().as_str().unwrap(),
            "get_weather"
        );
        assert_eq!(
            tcs[0].get("function").unwrap().get("arguments").unwrap().as_str().unwrap(),
            r#"{"city":"NYC"}"#
        );
    }
}
