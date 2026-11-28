use crate::gguf::GgufFile;
use std::collections::HashMap;

pub const TOKEN_ENDOFTEXT: u32 = 248044;
pub const TOKEN_IM_START: u32 = 248045;
pub const TOKEN_IM_END: u32 = 248046;
pub const TOKEN_VISION_START: u32 = 248053;
pub const TOKEN_VISION_END: u32 = 248054;
pub const TOKEN_VISION_PAD: u32 = 248055;
pub const TOKEN_IMAGE_PAD: u32 = 248056;
pub const TOKEN_VIDEO_PAD: u32 = 248057;
pub const TOKEN_TOOL_CALL: u32 = 248058;
pub const TOKEN_TOOL_CALL_END: u32 = 248059;
pub const TOKEN_TOOL_RESPONSE: u32 = 248066;
pub const TOKEN_TOOL_RESPONSE_END: u32 = 248067;
pub const TOKEN_THINK: u32 = 248068;
pub const TOKEN_THINK_END: u32 = 248069;
pub const TOKEN_DFLASH_MASK: u32 = 248070;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
    Default,
}

impl ReasoningEffort {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "false" => Self::None,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "default" | "" => Self::Default,
            _ => Self::XHigh,
        }
    }

    pub fn validate_api_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            "default" | "" => Ok(Self::Default),
            "minimal" | "max" | "ultra" => Err(format!(
                "Invalid reasoning_effort '{}': Qwen3.8 supports none, low, medium, high, xhigh, or default",
                s
            )),
            other => Err(format!("Unsupported reasoning_effort '{}'", other)),
        }
    }

    pub fn system_directive(self) -> Option<&'static str> {
        match self {
            Self::None | Self::Default => None,
            Self::Low => Some("Reasoning effort is set to low. Think briefly and answer directly."),
            Self::Medium => Some("Reasoning effort is set to medium. Think step by step before answering."),
            Self::High => Some("Reasoning effort is set to high. Think thoroughly and verify your steps."),
            Self::XHigh => Some(
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            ),
        }
    }
}

/// Incremental UTF-8 decoder that buffers trailing incomplete multi-byte UTF-8 sequences
/// across token boundaries so streamed tokens never emit spurious U+FFFD replacement chars.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Pushes raw decoded bytes from one or more tokens and returns the maximal valid UTF-8
    /// prefix. Any incomplete trailing UTF-8 sequence is held until subsequent bytes arrive.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `valid_up_to` is guaranteed valid UTF-8 by `std::str::from_utf8`.
                        let valid =
                            unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) };
                        out.push_str(valid);
                    }
                    match e.error_len() {
                        Some(invalid_len) => {
                            // Truly invalid UTF-8 bytes that cannot be completed by more bytes.
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid_up_to + invalid_len);
                        }
                        None => {
                            // Incomplete trailing UTF-8 sequence: keep waiting for more bytes.
                            self.pending.drain(..valid_up_to);
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// Flushes any trailing incomplete bytes at end-of-stream lossily.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    pub fn clear(&mut self) {
        self.pending.clear();
    }
}

pub struct QwenTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub bpe_ranks: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub byte_encoder: [char; 256],
    pub byte_decoder: HashMap<char, u8>,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub mask_token_id: u32,
}

impl QwenTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let id_to_token = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_vec())
            .ok_or_else(|| "Missing tokenizer.ggml.tokens in GGUF".to_string())?;

        let merges_raw = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_vec())
            .unwrap_or_default();

        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_vec())
            .unwrap_or_default();

        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(TOKEN_IM_END);

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(TOKEN_ENDOFTEXT);

        let mask_token_id = gguf
            .metadata
            .get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(TOKEN_DFLASH_MASK);

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in id_to_token.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_special = if !token_types.is_empty() {
                // Match llama.cpp: type 3 = CONTROL, type 4 = USER_DEFINED.
                // Exclude type 5 = UNUSED ([PAD248077]...) so we don't match pad stubs.
                let tt = token_types.get(idx).copied().unwrap_or(1);
                (tt == 3 || tt == 4) && !tok.is_empty()
            } else {
                ((tok.starts_with("<|") && tok.ends_with("|>"))
                    || (tok.starts_with("<tts_") && tok.ends_with('>')))
                    && tok.len() >= 3
            };
            if is_special {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut bpe_ranks = HashMap::with_capacity(merges_raw.len());
        for (rank, merge) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = merge.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();

        Ok(Self {
            id_to_token,
            token_to_id,
            bpe_ranks,
            special_tokens,
            byte_encoder,
            byte_decoder,
            eos_token_id,
            bos_token_id,
            mask_token_id,
        })
    }

    pub fn is_eog(&self, token_id: u32) -> bool {
        matches!(
            token_id,
            TOKEN_ENDOFTEXT | TOKEN_IM_END | 248063 | 248064 | 248065
        ) || token_id == self.eos_token_id
    }

    fn has_byte_bpe(&self) -> bool {
        if !self.bpe_ranks.is_empty() {
            return true;
        }
        let mut buf = [0u8; 4];
        (0..256usize).all(|b| {
            self.token_to_id
                .contains_key(self.byte_encoder[b].encode_utf8(&mut buf))
        })
    }

    /// Encodes `text` into token IDs in O(N) time with fast first-byte special-token scanning,
    /// exact Qwen3/Qwen3.5 pretokenization (preserving all leading spaces and boundaries), and
    /// per-call piece caching for rapid 250K-token prompt encoding.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() / 3).max(16));
        if text.is_empty() {
            return out;
        }

        // Build O(1) first-byte dispatch table for special tokens (typically <= 33 entries).
        let mut first_mask = [false; 256];
        let mut buckets: [Vec<(&str, u32)>; 256] = std::array::from_fn(|_| Vec::new());
        for (sp_str, sp_id) in &self.special_tokens {
            if let Some(&b) = sp_str.as_bytes().first() {
                first_mask[b as usize] = true;
                buckets[b as usize].push((sp_str.as_str(), *sp_id));
            }
        }
        // Ensure longest-first matching per bucket even if `special_tokens` was manually populated.
        for bucket in &mut buckets {
            if bucket.len() > 1 {
                bucket.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
            }
        }

        let byte_bpe = self.has_byte_bpe();
        let bytes = text.as_bytes();
        let mut piece_cache: HashMap<&str, Vec<u32>> = HashMap::new();
        let mut encoded_scratch = String::with_capacity(128);

        let mut seg_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            let b = bytes[pos];
            if first_mask[b as usize] {
                let tail = &text[pos..];
                let mut matched: Option<(usize, u32)> = None;
                for &(sp_str, sp_id) in &buckets[b as usize] {
                    if tail.starts_with(sp_str) {
                        matched = Some((sp_str.len(), sp_id));
                        break;
                    }
                }
                if let Some((sp_len, sp_id)) = matched {
                    if pos > seg_start {
                        self.encode_ordinary(
                            &text[seg_start..pos],
                            byte_bpe,
                            &mut out,
                            &mut piece_cache,
                            &mut encoded_scratch,
                        );
                    }
                    out.push(sp_id);
                    pos += sp_len;
                    seg_start = pos;
                    continue;
                }
            }
            pos += 1;
        }

        if seg_start < bytes.len() {
            self.encode_ordinary(
                &text[seg_start..],
                byte_bpe,
                &mut out,
                &mut piece_cache,
                &mut encoded_scratch,
            );
        }

        out
    }

    fn encode_ordinary<'a>(
        &self,
        text: &'a str,
        byte_bpe: bool,
        out: &mut Vec<u32>,
        piece_cache: &mut HashMap<&'a str, Vec<u32>>,
        encoded_scratch: &mut String,
    ) {
        if !byte_bpe {
            // Minimal synthetic vocab fallback (e.g. unit-test GGUFs with "t0".."t57" tokens).
            for word in text.split_whitespace() {
                if let Some(&id) = self.token_to_id.get(word) {
                    out.push(id);
                }
            }
            return;
        }

        for piece in split_pretokenize(text) {
            if let Some(cached) = piece_cache.get(piece) {
                out.extend_from_slice(cached);
                continue;
            }

            encoded_scratch.clear();
            for &b in piece.as_bytes() {
                encoded_scratch.push(self.byte_encoder[b as usize]);
            }

            // Direct exact vocab hit — NEVER strip leading spaces!
            if let Some(&id) = self.token_to_id.get(encoded_scratch.as_str()) {
                out.push(id);
                if piece.len() <= 64 {
                    piece_cache.insert(piece, vec![id]);
                }
                continue;
            }

            let mut piece_ids = Vec::with_capacity(piece.len().min(16));
            for bpe_tok in self.bpe(encoded_scratch.as_str()) {
                if let Some(&id) = self.token_to_id.get(&bpe_tok) {
                    piece_ids.push(id);
                } else {
                    for ch in bpe_tok.chars() {
                        let mut buf = [0u8; 4];
                        if let Some(&id) = self.token_to_id.get(ch.encode_utf8(&mut buf)) {
                            piece_ids.push(id);
                        }
                    }
                }
            }
            out.extend_from_slice(&piece_ids);
            if piece.len() <= 64 {
                piece_cache.insert(piece, piece_ids);
            }
        }
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if parts.len() <= 1 || self.bpe_ranks.is_empty() {
            return parts;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = 0usize;

            for i in 0..parts.len() - 1 {
                let pair = (parts[i].clone(), parts[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }

            if best_rank == usize::MAX {
                break;
            }

            let first = parts[best_idx].clone();
            let second = parts[best_idx + 1].clone();
            let mut new_parts = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == first && parts[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_parts.push(merged);
                    i += 2;
                } else {
                    new_parts.push(parts[i].clone());
                    i += 1;
                }
            }
            parts = new_parts;
            if parts.len() == 1 {
                break;
            }
        }
        parts
    }

    /// Appends the raw decoded UTF-8 bytes of a single token to `out` (used by streaming UTF-8).
    pub fn decode_token_bytes(&self, token_id: u32, skip_special: bool, out: &mut Vec<u8>) {
        if skip_special && self.is_eog(token_id) {
            return;
        }
        if let Some(tok_str) = self.id_to_token.get(token_id as usize) {
            if tok_str.starts_with("<|") && tok_str.ends_with("|>") {
                if !skip_special {
                    out.extend_from_slice(tok_str.as_bytes());
                }
                return;
            }
            if tok_str.starts_with('<') && self.special_tokens.iter().any(|(_, id)| *id == token_id)
            {
                out.extend_from_slice(tok_str.as_bytes());
                return;
            }
            for ch in tok_str.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            self.decode_token_bytes(id, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn format_chat_prompt(
        &self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        n_image_tokens: usize,
        effort: ReasoningEffort,
    ) -> String {
        let sys_body = system_prompt.unwrap_or("You are a helpful assistant.");
        let mut prompt = String::from("<|im_start|>system\n");
        if let Some(directive) = effort.system_directive() {
            prompt.push_str(directive);
            prompt.push_str("\n\n");
        }
        prompt.push_str(sys_body);
        prompt.push_str("<|im_end|>\n<|im_start|>user\n");
        if n_image_tokens > 0 {
            prompt.push_str("<|vision_start|>");
            for _ in 0..n_image_tokens {
                prompt.push_str("<|image_pad|>");
            }
            prompt.push_str("<|vision_end|>");
        }
        prompt.push_str(user_prompt);
        prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");
        if effort == ReasoningEffort::None {
            prompt.push_str("<think>\n\n</think>\n\n");
        } else {
            prompt.push_str("<think>\n");
        }
        prompt
    }
}

#[inline]
fn is_unicode_mark(c: char) -> bool {
    if c.is_ascii() {
        return false;
    }
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xE0100..=0xE01EF
    )
}

#[inline]
fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        c.is_alphabetic()
    }
}

#[inline]
fn is_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        c.is_numeric()
    }
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    is_letter(c) || is_unicode_mark(c)
}

#[inline]
fn is_ws(c: char) -> bool {
    if c.is_ascii() {
        matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C')
    } else {
        c.is_whitespace()
    }
}

#[inline]
fn is_punct_or_symbol(c: char) -> bool {
    !is_ws(c) && !is_letter(c) && !is_unicode_mark(c) && !is_number(c)
}

#[inline]
fn next_char_at(s: &str, idx: usize) -> Option<(char, usize)> {
    let ch = s[idx..].chars().next()?;
    Some((ch, idx + ch.len_utf8()))
}

/// Exact O(N) Qwen3/Qwen3.5 (`qwen35`) BPE pretokenizer matching:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn split_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::with_capacity((text.len() / 4).max(8));
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        // Alternative 1: English contractions (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if bytes[i] == b'\'' && i + 1 < len {
            let b1 = bytes[i + 1].to_ascii_lowercase();
            let contr_len = match b1 {
                b's' | b't' | b'm' | b'd' => Some(2),
                b'r' if i + 2 < len && bytes[i + 2].to_ascii_lowercase() == b'e' => Some(3),
                b'v' if i + 2 < len && bytes[i + 2].to_ascii_lowercase() == b'e' => Some(3),
                b'l' if i + 2 < len && bytes[i + 2].to_ascii_lowercase() == b'l' => Some(3),
                _ => None,
            };
            if let Some(clen) = contr_len {
                out.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let (c0, next0) = next_char_at(text, i).unwrap();

        // Alternative 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(c0) {
            let mut end = next0;
            while let Some((c, n)) = next_char_at(text, end) {
                if is_letter_or_mark(c) {
                    end = n;
                } else {
                    break;
                }
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_number(c0) {
            if let Some((c1, next1)) = next_char_at(text, next0) {
                if is_letter_or_mark(c1) {
                    let mut end = next1;
                    while let Some((c, n)) = next_char_at(text, end) {
                        if is_letter_or_mark(c) {
                            end = n;
                        } else {
                            break;
                        }
                    }
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // Alternative 3: \p{N} (single digit/number per pretoken)
        if is_number(c0) {
            out.push(&text[i..next0]);
            i = next0;
            continue;
        }

        // Alternative 4: " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        let alt4_start = if c0 == ' ' {
            if let Some((c1, next1)) = next_char_at(text, next0) {
                if is_punct_or_symbol(c1) {
                    Some(next1)
                } else {
                    None
                }
            } else {
                None
            }
        } else if is_punct_or_symbol(c0) {
            Some(next0)
        } else {
            None
        };
        if let Some(mut end) = alt4_start {
            while let Some((c, n)) = next_char_at(text, end) {
                if is_punct_or_symbol(c) {
                    end = n;
                } else {
                    break;
                }
            }
            while end < len && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                end += 1;
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alternatives 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if is_ws(c0) {
            let mut ws_end = next0;
            let mut last_nl_end: Option<usize> = if c0 == '\r' || c0 == '\n' {
                Some(next0)
            } else {
                None
            };
            let mut prev_ws_start = i;
            let mut ws_count = 1usize;

            while let Some((c, n)) = next_char_at(text, ws_end) {
                if is_ws(c) {
                    prev_ws_start = ws_end;
                    ws_end = n;
                    ws_count += 1;
                    if c == '\r' || c == '\n' {
                        last_nl_end = Some(n);
                    }
                } else {
                    break;
                }
            }

            // Alternative 5: \s*[\r\n]+
            if let Some(nl_end) = last_nl_end {
                out.push(&text[i..nl_end]);
                i = nl_end;
                continue;
            }

            // Alternative 6: \s+(?!\S)
            if ws_end == len {
                out.push(&text[i..ws_end]);
                i = ws_end;
                continue;
            }
            if ws_count >= 2 {
                // Leave the last whitespace char for the next token so (?!\S) succeeds.
                out.push(&text[i..prev_ws_start]);
                i = prev_ws_start;
                continue;
            }

            // Alternative 7: \s+
            out.push(&text[i..ws_end]);
            i = ws_end;
            continue;
        }

        // Defensive fallback: always advance at least one char.
        out.push(&text[i..next0]);
        i = next0;
    }

    out
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        encoder[b as usize] = ch;
        decoder.insert(ch, b);
    }
    (encoder, decoder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufFile, GgufValue};

    #[test]
    fn test_pretokenize_preserves_indentation_code_json_xml() {
        assert_eq!(
            split_pretokenize("    def foo(x=12):"),
            vec!["   ", " def", " foo", "(x", "=", "1", "2", "):"]
        );
        assert_eq!(
            split_pretokenize("  \"key\": 42,\n"),
            vec![" ", " \"", "key", "\":", " ", "4", "2", ",\n"]
        );
        assert_eq!(
            split_pretokenize("don't I've we'll"),
            vec!["don", "'t", " I", "'ve", " we", "'ll"]
        );
        assert_eq!(
            split_pretokenize("   \n\n   foo"),
            vec!["   \n\n", "  ", " foo"]
        );
    }

    #[test]
    fn test_encode_never_strips_leading_spaces() {
        let (byte_encoder, _) = build_gpt2_byte_maps();
        let mut vocab: Vec<GgufValue> = Vec::new();
        for b in 0..256usize {
            vocab.push(GgufValue::String(byte_encoder[b].to_string()));
        }
        // Add "foo" (without leading space) to vocab, but NOT "Ġfoo".
        vocab.push(GgufValue::String("foo".to_string()));
        vocab.push(GgufValue::String("<|im_start|>".to_string()));
        vocab.push(GgufValue::String("<|im_end|>".to_string()));

        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", "qwen35");
        let mut gguf = GgufFile::from_bytes(b.build()).unwrap();
        gguf.metadata
            .insert("tokenizer.ggml.tokens".to_string(), GgufValue::Array(vocab));

        let tok = QwenTokenizer::from_gguf(&gguf).unwrap();
        let input = "    foo\n  foo";
        let ids = tok.encode(input);
        let decoded = tok.decode(&ids, false);
        assert_eq!(decoded, input, "leading spaces must round-trip losslessly");
    }

    #[test]
    fn test_utf8_stream_decoder_splits_multibyte_cleanly() {
        let mut dec = Utf8StreamDecoder::new();
        // Em-dash "—" (E2 80 94) + rocket "🚀" (F0 9F 9A 80) + CJK "中" (E4 B8 AD)
        let full = "hi — 🚀 中!";
        let bytes = full.as_bytes();
        let mut assembled = String::new();
        // Feed 1 byte at a time (worst-case split across BPE tokens)
        for &b in bytes {
            let chunk = dec.push_bytes(&[b]);
            assert!(
                !chunk.contains('\u{FFFD}'),
                "must never emit U+FFFD on valid split UTF-8"
            );
            assembled.push_str(&chunk);
        }
        assembled.push_str(&dec.flush());
        assert_eq!(assembled, full);
    }

    #[test]
    #[ignore]
    fn test_real_qwen38_tokenizer_parity_and_250k_speed() {
        let Ok(model_env) = std::env::var("ABYSS_TEST_QWEN38_MODEL") else {
            return;
        };
        let model_path = std::path::Path::new(&model_env);
        if !model_path.exists() {
            return;
        }
        let gguf = GgufFile::open(model_path).unwrap();
        let tok = QwenTokenizer::from_gguf(&gguf).unwrap();

        let sample = concat!(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
            "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}}}}}\n",
            "</tools><|im_end|>\n<|im_start|>user\n",
            "Inspect `service.py`:\n```python\n    def compute_fee(amount_cents: int, tier=\"inst\") -> int:\n",
            "        # don't strip leading spaces! I've checked 1234567890.\n",
            "        if amount_cents >= 250_000:\n",
            "            return (amount_cents * 14) // 10_000  # em-dash — rocket 🚀 中文\n",
            "        return 0\n```\n<|im_end|>\n<|im_start|>assistant\n<think>\nLet's check!\n</think>\n\n",
            "<tool_call>\n<function=read_file>\n<parameter=path>\nservice.py\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
            "<|im_start|>user\n<tool_response>\n{\"ok\": true, \"lines\": [\"  a\", \"    b\"]}\n</tool_response><|im_end|>\n"
        );

        let ids = tok.encode(sample);
        assert_eq!(tok.decode(&ids, false), sample, "exact round-trip failed");

        // Compare token-for-token against llama-tokenize if configured via ABYSS_TEST_LLAMA_TOKENIZE
        let llama_tok = std::env::var("ABYSS_TEST_LLAMA_TOKENIZE")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists());
        if let Some(ref llama_tok) = llama_tok {
            let tmp = std::env::temp_dir().join("abyss_tok_parity_sample.txt");
            std::fs::write(&tmp, sample).unwrap();
            let out = std::process::Command::new(llama_tok)
                .args(["-m", model_path.to_str().unwrap(), "-f", tmp.to_str().unwrap(), "--ids", "--no-bos", "--log-disable"])
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "llama-tokenize failed: {}", String::from_utf8_lossy(&out.stderr));
            let stdout = String::from_utf8_lossy(&out.stdout);
            let inner = stdout.trim().trim_start_matches('[').trim_end_matches(']');
            let expected: Vec<u32> = inner
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>().unwrap())
                .collect();
            if ids != expected {
                let first_diff = ids.iter().zip(&expected).position(|(a, b)| a != b).unwrap_or(ids.len().min(expected.len()));
                panic!(
                    "Token mismatch at idx {}: got len={} {:?}, expected len={} {:?} (got tok {:?} vs exp {:?})",
                    first_diff,
                    ids.len(),
                    &ids[first_diff..ids.len().min(first_diff + 10)],
                    expected.len(),
                    &expected[first_diff..expected.len().min(first_diff + 10)],
                    ids.get(first_diff).and_then(|&id| tok.id_to_token.get(id as usize)),
                    expected.get(first_diff).and_then(|&id| tok.id_to_token.get(id as usize)),
                );
            }
            eprintln!("EXACT llama-tokenize PARITY: {} tokens matched 100%!", ids.len());
        }

        // Benchmark ~250K-token (~1 MB) prompt encoding speed
        let mut big = String::with_capacity(1_100_000);
        for rep in 0..1600 {
            big.push_str(&format!("# shard {:04}\n", rep));
            big.push_str(sample);
        }
        let t0 = std::time::Instant::now();
        let big_ids = tok.encode(&big);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "250K benchmark: {} bytes -> {} tokens in {:.1} ms ({:.0} tok/s)",
            big.len(),
            big_ids.len(),
            ms,
            (big_ids.len() as f64) / (ms / 1000.0)
        );
        assert!(big_ids.len() > 200_000);

        // Also test on real non-repetitive 215K-token fixture repo if configured via ABYSS_TEST_AGENTIC_FIXTURE_DIR
        let fixture_dir = std::env::var("ABYSS_TEST_AGENTIC_FIXTURE_DIR")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists());
        if let (Some(ref fixture_dir), Some(ref llama_tok)) = (fixture_dir, llama_tok) {
            let mut corpus = String::new();
            let mut files: Vec<std::path::PathBuf> = vec![
                fixture_dir.join("service.py"),
                fixture_dir.join("test_service.py"),
            ];
            if let Ok(rd) = std::fs::read_dir(fixture_dir.join("shards")) {
                let mut shards: Vec<_> = rd.flatten().map(|e| e.path()).collect();
                shards.sort();
                files.extend(shards);
            }
            for f in files {
                if let Ok(s) = std::fs::read_to_string(&f) {
                    corpus.push_str(&s);
                    corpus.push('\n');
                }
            }
            let t_real = std::time::Instant::now();
            let real_ids = tok.encode(&corpus);
            let real_ms = t_real.elapsed().as_secs_f64() * 1000.0;
            let tmp = std::env::temp_dir().join("abyss_tok_fixture_corpus.txt");
            std::fs::write(&tmp, &corpus).unwrap();
            let out = std::process::Command::new(llama_tok)
                .args(["-m", model_path.to_str().unwrap(), "-f", tmp.to_str().unwrap(), "--ids", "--no-bos", "--log-disable"])
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success());
            let stdout = String::from_utf8_lossy(&out.stdout);
            let inner = stdout.trim().trim_start_matches('[').trim_end_matches(']');
            let expected: Vec<u32> = inner
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>().unwrap())
                .collect();
            if real_ids != expected {
                let first_diff = real_ids
                    .iter()
                    .zip(&expected)
                    .position(|(a, b)| a != b)
                    .unwrap_or(real_ids.len().min(expected.len()));
                panic!(
                    "Fixture corpus token mismatch at idx {}: got len={} {:?} ({:?}), expected len={} {:?} ({:?})",
                    first_diff,
                    real_ids.len(),
                    &real_ids[first_diff..real_ids.len().min(first_diff + 8)],
                    real_ids.get(first_diff).and_then(|&id| tok.id_to_token.get(id as usize)),
                    expected.len(),
                    &expected[first_diff..expected.len().min(first_diff + 8)],
                    expected.get(first_diff).and_then(|&id| tok.id_to_token.get(id as usize)),
                );
            }
            eprintln!(
                "EXACT FIXTURE CORPUS PARITY: {} bytes -> {} tokens matched llama-tokenize 100.00% in {:.1} ms ({:.0} tok/s)!",
                corpus.len(),
                real_ids.len(),
                real_ms,
                (real_ids.len() as f64) / (real_ms / 1000.0)
            );
        }
    }
}
