//! Exact `Inkling-2-Mini` BPE tokenizer (GPT-4o / `o200k` pretokenizer matching
//! `thinkingmachines/Inkling-2-Mini` `tokenizer.json` and `llama.cpp` `LLAMA_VOCAB_PRE_TYPE_GPT4O`)
//! plus verbatim `chat_template.jinja` renderer (`reasoning_effort` `none..max` & tool calls)
//! and incremental streaming response parser (`response_template`).

#![allow(dead_code)]

use crate::gguf::GgufFile;
use crate::openai_json::{json_escape, parse_json, write_json_escaped, JsonValue};
use std::collections::HashMap;
use std::path::Path;

// Exact Inkling-2-Mini special token IDs (`tokenizer_config.json` & `config.json`).
pub const INKLING_TOKEN_UNUSED: u32 = 199_998;
pub const INKLING_TOKEN_ENDOFTEXT: u32 = 199_999;
pub const INKLING_TOKEN_PAD: u32 = 199_999;
pub const INKLING_TOKEN_MESSAGE_USER: u32 = 200_000;
pub const INKLING_TOKEN_MESSAGE_MODEL: u32 = 200_001;
pub const INKLING_TOKEN_MESSAGE_SYSTEM: u32 = 200_002;
pub const INKLING_TOKEN_MESSAGE_TOOL: u32 = 200_003;
pub const INKLING_TOKEN_CONTENT_TEXT: u32 = 200_004;
pub const INKLING_TOKEN_CONTENT_IMAGE: u32 = 200_005;
pub const INKLING_TOKEN_CONTENT_MODEL_END_SAMPLING: u32 = 200_006;
pub const INKLING_TOKEN_EOS: u32 = 200_006;
pub const INKLING_TOKEN_CONTENT_THINKING: u32 = 200_008;
pub const INKLING_TOKEN_END_MESSAGE: u32 = 200_010;
pub const INKLING_TOKEN_CONTENT_TOOL_ERROR: u32 = 200_022;
pub const INKLING_TOKEN_CONTENT_XML: u32 = 200_024;
pub const INKLING_TOKEN_BEGIN_OF_TEXT: u32 = 200_028;
pub const INKLING_TOKEN_CONTENT_INVOKE_TOOL_JSON: u32 = 200_049;
pub const INKLING_TOKEN_IMAGE_PLACEHOLDER: u32 = 200_054;
pub const INKLING_TOKEN_DFLASH_MASK: u32 = 200_056;
pub const INKLING_TOKEN_CONTENT_INVOKE_TOOL_TEXT: u32 = 200_057;

// ============================================================================
// Exact Inkling-2-Mini GPT-4o (`o200k`) BPE Tokenizer
// ============================================================================

pub struct InklingTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub bpe_ranks: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub byte_encoder: [char; 256],
    pub byte_decoder: HashMap<char, u8>,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub mask_token_id: u32,
}

impl InklingTokenizer {
    /// Loads the Inkling-2-Mini tokenizer directly from a GGUF header (`tokenizer.ggml.*`).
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
            .unwrap_or(INKLING_TOKEN_EOS);

        let pad_token_id = gguf
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(INKLING_TOKEN_PAD);

        let mask_token_id = gguf
            .metadata
            .get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(INKLING_TOKEN_DFLASH_MASK);

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in id_to_token.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_special = if !token_types.is_empty() {
                let tt = token_types.get(idx).copied().unwrap_or(1);
                // Match llama.cpp: 3 = CONTROL, 4 = USER_DEFINED
                (tt == 3 || tt == 4) && !tok.is_empty()
            } else {
                tok.starts_with("<|") && tok.ends_with("|>") && tok.len() >= 4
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
            pad_token_id,
            mask_token_id,
        })
    }

    /// Loads the Inkling-2-Mini tokenizer directly from HuggingFace `tokenizer.json`.
    pub fn from_hf_tokenizer_json<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed to read {}: {}", path.as_ref().display(), e))?;
        let doc = parse_json(&raw).map_err(|e| format!("Failed to parse tokenizer.json: {}", e))?;

        let model = doc
            .get("model")
            .ok_or_else(|| "tokenizer.json missing 'model'".to_string())?;
        let vocab_entries = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "tokenizer.json missing 'model.vocab'".to_string())?;
        let added_tokens = doc
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .unwrap_or(&[]);

        let mut max_id = 0usize;
        for (_, v) in vocab_entries {
            if let Some(id) = v.as_usize() {
                if id > max_id {
                    max_id = id;
                }
            }
        }
        for item in added_tokens {
            if let Some(id) = item.get("id").and_then(|v| v.as_usize()) {
                if id > max_id {
                    max_id = id;
                }
            }
        }

        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(max_id + 1);
        for (tok, id_val) in vocab_entries {
            if let Some(id) = id_val.as_usize() {
                id_to_token[id] = tok.clone();
                token_to_id.insert(tok.clone(), id as u32);
            }
        }

        let mut special_tokens = Vec::with_capacity(added_tokens.len());
        for item in added_tokens {
            let Some(id) = item.get("id").and_then(|v| v.as_usize()) else {
                continue;
            };
            let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                continue;
            };
            id_to_token[id] = content.to_string();
            token_to_id.insert(content.to_string(), id as u32);
            special_tokens.push((content.to_string(), id as u32));
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .unwrap_or(&[]);
        let mut bpe_ranks = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            match entry {
                JsonValue::String(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                JsonValue::Array(pair) if pair.len() == 2 => {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                _ => {}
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
            eos_token_id: INKLING_TOKEN_EOS,
            pad_token_id: INKLING_TOKEN_PAD,
            mask_token_id: INKLING_TOKEN_DFLASH_MASK,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    #[inline]
    pub fn is_eog(&self, token_id: u32) -> bool {
        token_id == self.eos_token_id
            || token_id == INKLING_TOKEN_EOS
            || token_id == INKLING_TOKEN_ENDOFTEXT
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

    /// Encodes `text` into Inkling-2-Mini token IDs (never prepends BOS, matching
    /// `llama.cpp`'s `tokenizer_pre == "inkling2"` where `special_bos_id = LLAMA_TOKEN_NULL`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() / 3).max(16));
        if text.is_empty() {
            return out;
        }

        let mut first_mask = [false; 256];
        let mut buckets: [Vec<(&str, u32)>; 256] = std::array::from_fn(|_| Vec::new());
        for (sp_str, sp_id) in &self.special_tokens {
            if let Some(&b) = sp_str.as_bytes().first() {
                first_mask[b as usize] = true;
                buckets[b as usize].push((sp_str.as_str(), *sp_id));
            }
        }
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
            for word in text.split_whitespace() {
                if let Some(&id) = self.token_to_id.get(word) {
                    out.push(id);
                }
            }
            return;
        }

        for piece in split_pretokenize_gpt4o(text) {
            if let Some(cached) = piece_cache.get(piece) {
                out.extend_from_slice(cached);
                continue;
            }

            encoded_scratch.clear();
            for &b in piece.as_bytes() {
                encoded_scratch.push(self.byte_encoder[b as usize]);
            }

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

    /// Decodes a token while preserving Inkling structural framing markers
    /// (`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
    /// `<|content_invoke_tool_json|>`, `<|end_message|>`, etc.) needed by
    /// `InklingStreamParser` / `parse_inkling_output`, while skipping EOG tokens.
    pub fn decode_token_bytes_for_chat(&self, token_id: u32, out: &mut Vec<u8>) {
        if self.is_eog(token_id) {
            return;
        }
        self.decode_token_bytes(token_id, false, out);
    }

    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            self.decode_token_bytes(id, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// ---- Exact GPT-4o / o200k / Inkling2 pretokenizer ----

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
fn is_ws(c: char) -> bool {
    if c.is_ascii() {
        matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C')
    } else {
        c.is_whitespace()
    }
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: any letter or combining mark except lowercase `\p{Ll}`.
#[inline]
fn is_upper_other_or_mark(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_uppercase()
    } else {
        (c.is_alphabetic() && !c.is_lowercase()) || is_unicode_mark(c)
    }
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: any letter or combining mark except uppercase/titlecase `\p{Lu}\p{Lt}`.
#[inline]
fn is_lower_other_or_mark(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_lowercase()
    } else {
        (c.is_alphabetic() && !c.is_uppercase()) || is_unicode_mark(c)
    }
}

#[inline]
fn next_char_at(s: &str, idx: usize) -> Option<(char, usize)> {
    let ch = s[idx..].chars().next()?;
    Some((ch, idx + ch.len_utf8()))
}

/// Optionally consumes `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at `idx` and returns the new byte end.
#[inline]
fn consume_optional_contraction(bytes: &[u8], idx: usize) -> usize {
    let len = bytes.len();
    if idx + 1 < len && bytes[idx] == b'\'' {
        match bytes[idx + 1].to_ascii_lowercase() {
            b's' | b't' | b'm' | b'd' => return idx + 2,
            b'r' if idx + 2 < len && bytes[idx + 2].to_ascii_lowercase() == b'e' => return idx + 3,
            b'v' if idx + 2 < len && bytes[idx + 2].to_ascii_lowercase() == b'e' => return idx + 3,
            b'l' if idx + 2 < len && bytes[idx + 2].to_ascii_lowercase() == b'l' => return idx + 3,
            _ => {}
        }
    }
    idx
}

/// Matches `U* L+` starting at `start` with exact greedy NFA backtracking semantics.
fn match_u_star_l_plus(text: &str, start: usize) -> Option<usize> {
    let mut p = start;
    let mut last_l_end: Option<usize> = None;
    while let Some((c, n)) = next_char_at(text, p) {
        if is_upper_other_or_mark(c) {
            if is_lower_other_or_mark(c) {
                last_l_end = Some(n);
            }
            p = n;
        } else {
            break;
        }
    }
    // Check if there are pure `L` (`!U && L`) characters immediately after the `U*` run.
    let mut q = p;
    while let Some((c, n)) = next_char_at(text, q) {
        if is_lower_other_or_mark(c) {
            q = n;
        } else {
            break;
        }
    }
    if q > p {
        Some(q)
    } else {
        last_l_end
    }
}

/// Matches `U+ L*` starting at `start`.
fn match_u_plus_l_star(text: &str, start: usize) -> Option<usize> {
    let mut p = start;
    while let Some((c, n)) = next_char_at(text, p) {
        if is_upper_other_or_mark(c) {
            p = n;
        } else {
            break;
        }
    }
    if p == start {
        return None;
    }
    while let Some((c, n)) = next_char_at(text, p) {
        if is_lower_other_or_mark(c) {
            p = n;
        } else {
            break;
        }
    }
    Some(p)
}

/// Exact O(N) GPT-4o / `o200k` / `inkling2` BPE pretokenizer matching:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn split_pretokenize_gpt4o(text: &str) -> Vec<&str> {
    let mut out = Vec::with_capacity((text.len() / 4).max(8));
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let (c0, next0) = next_char_at(text, i).unwrap();
        let can_be_prefix = c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_number(c0);

        // Alternative 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
        let alt1_end = if can_be_prefix {
            match_u_star_l_plus(text, next0).or_else(|| match_u_star_l_plus(text, i))
        } else {
            match_u_star_l_plus(text, i)
        };
        if let Some(end) = alt1_end {
            let end = consume_optional_contraction(bytes, end);
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alternative 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
        let alt2_end = if can_be_prefix {
            match_u_plus_l_star(text, next0).or_else(|| match_u_plus_l_star(text, i))
        } else {
            match_u_plus_l_star(text, i)
        };
        if let Some(end) = alt2_end {
            let end = consume_optional_contraction(bytes, end);
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alternative 3: \p{N}{1,3}
        if is_number(c0) {
            let mut end = next0;
            let mut count = 1usize;
            while count < 3 {
                if let Some((c, n)) = next_char_at(text, end) {
                    if is_number(c) {
                        end = n;
                        count += 1;
                        continue;
                    }
                }
                break;
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alternative 4: " ?[^\s\p{L}\p{N}]+[\r\n/]*"
        let is_non_ws_ln = |c: char| !is_ws(c) && !is_letter(c) && !is_number(c);
        let alt4_start = if c0 == ' ' {
            if let Some((c1, next1)) = next_char_at(text, next0) {
                if is_non_ws_ln(c1) {
                    Some(next1)
                } else {
                    None
                }
            } else {
                None
            }
        } else if is_non_ws_ln(c0) {
            Some(next0)
        } else {
            None
        };
        if let Some(mut end) = alt4_start {
            while let Some((c, n)) = next_char_at(text, end) {
                if is_non_ws_ln(c) {
                    end = n;
                } else {
                    break;
                }
            }
            while end < len && matches!(bytes[end], b'\r' | b'\n' | b'/') {
                end += 1;
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // Alternatives 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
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

            if let Some(nl_end) = last_nl_end {
                out.push(&text[i..nl_end]);
                i = nl_end;
                continue;
            }
            if ws_end == len {
                out.push(&text[i..ws_end]);
                i = ws_end;
                continue;
            }
            if ws_count >= 2 {
                out.push(&text[i..prev_ws_start]);
                i = prev_ws_start;
                continue;
            }
            out.push(&text[i..ws_end]);
            i = ws_end;
            continue;
        }

        // Defensive fallback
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

// ============================================================================
// Exact Inkling-2-Mini `chat_template.jinja` Renderer
// ============================================================================

/// Exact `reasoning_effort` levels from `thinkingmachines/Inkling-2-Mini` `chat_template.jinja`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InklingReasoningEffort {
    None,    // 0.0 -> "0"
    Minimal, // 0.1
    Low,     // 0.2
    Medium,  // 0.7
    High,    // 0.9 (default)
    XHigh,   // 0.99
    Max,     // 0.99
    Numeric(f64),
}

impl Default for InklingReasoningEffort {
    fn default() -> Self {
        Self::High
    }
}

impl InklingReasoningEffort {
    pub fn from_api_str(s: &str) -> Result<Self, String> {
        let key = s.trim();
        match key {
            "" | "default" => Ok(Self::High),
            "none" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            "max" => Ok(Self::Max),
            other => {
                if let Ok(v) = other.parse::<f64>() {
                    Self::from_numeric(v)
                } else {
                    Err(format!("Unknown reasoning_effort: {}", s))
                }
            }
        }
    }

    pub fn from_numeric(v: f64) -> Result<Self, String> {
        if !v.is_finite() || v < 0.0 || v > 0.99 {
            return Err("reasoning_effort must be in [0.0, 0.99]".to_string());
        }
        Ok(Self::Numeric(v))
    }

    pub fn effort_value(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Minimal => 0.1,
            Self::Low => 0.2,
            Self::Medium => 0.7,
            Self::High => 0.9,
            Self::XHigh | Self::Max => 0.99,
            Self::Numeric(v) => v,
        }
    }

    pub fn format_level(self) -> Result<String, String> {
        let num = self.effort_value();
        if !num.is_finite() || num < 0.0 || num > 0.99 {
            return Err("reasoning_effort must be in [0.0, 0.99]".to_string());
        }
        if num == 0.0 {
            Ok("0".to_string())
        } else {
            // Matches Jinja `{{ num }}` on Python floats (e.g. 0.1, 0.2, 0.7, 0.9, 0.99).
            Ok(format!("{}", num))
        }
    }
}

#[derive(Debug, Clone)]
pub struct InklingChatRenderOptions {
    pub reasoning_effort: InklingReasoningEffort,
}

impl Default for InklingChatRenderOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: InklingReasoningEffort::High,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingRenderedPrompt {
    pub prompt: String,
    pub has_image: bool,
    /// Byte offset inside `prompt` immediately after tools + leading system/developer messages
    /// (used by the continuous-batching scheduler for priority `SystemBoundary` checkpoints).
    pub system_prefix_bytes: usize,
}

fn emit_thinking_effort(out: &mut String, effort: InklingReasoningEffort) -> Result<(), String> {
    let level = effort.format_level()?;
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(&level);
    out.push_str("<|end_message|>");
    Ok(())
}

/// Compact JSON serializer matching Python `json.dumps(..., sort_keys=True, separators=(",", ":"))`
/// (and `sort_keys=False` when `sort_keys == false`).
fn write_compact_json(val: &JsonValue, sort_keys: bool, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(i) => {
            use std::fmt::Write as _;
            let _ = write!(out, "{}", i);
        }
        JsonValue::Number(f) => {
            if !f.is_finite() {
                out.push_str("null");
            } else if *f == 0.0 {
                out.push_str("0.0");
            } else {
                let s = f.to_string();
                out.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(".0");
                }
            }
        }
        JsonValue::String(s) => {
            out.push('"');
            write_json_escaped(s, out);
            out.push('"');
        }
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_compact_json(item, sort_keys, out);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            out.push('{');
            if sort_keys {
                let mut sorted: Vec<&(String, JsonValue)> = entries.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                for (i, (k, v)) in sorted.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    write_json_escaped(k, out);
                    out.push_str("\":");
                    write_compact_json(v, true, out);
                }
            } else {
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    write_json_escaped(k, out);
                    out.push_str("\":");
                    write_compact_json(v, false, out);
                }
            }
            out.push('}');
        }
    }
}

/// Renders OpenAI `messages` and optional `tools` using `thinkingmachines/Inkling-2-Mini`'s
/// exact `chat_template.jinja` verbatim.
pub fn render_inkling_chat_prompt(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    opts: &InklingChatRenderOptions,
) -> Result<InklingRenderedPrompt, String> {
    let mut out = String::with_capacity(2048);
    let mut has_image = false;

    // 1. Tools declaration (`<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`)
    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            let mut specs = Vec::with_capacity(tool_list.len());
            for tool in tool_list {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "Tool declaration missing string 'name'".to_string())?;
                let desc = fn_obj
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let params = fn_obj
                    .get("parameters")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .unwrap_or_else(|| JsonValue::Object(Vec::new()));
                let ty = tool
                    .get("type")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("function");
                specs.push(JsonValue::Object(vec![
                    ("description".to_string(), JsonValue::String(desc.to_string())),
                    ("name".to_string(), JsonValue::String(name.to_string())),
                    ("parameters".to_string(), params),
                    ("type".to_string(), JsonValue::String(ty.to_string())),
                ]));
            }
            out.push_str("<|message_system|>tool_declare<|content_xml|>");
            write_compact_json(&JsonValue::Array(specs), true, &mut out);
            out.push_str("<|end_message|>");
        }
    }

    // 2. Render messages, emitting thinking effort immediately before the first non-system message.
    let mut effort_emitted = false;
    let mut system_prefix_bytes = 0usize;
    for (idx, message) in messages.iter().enumerate() {
        let role = message
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Message {} missing string 'role'", idx))?;
        let base_role_tok = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" | "developer" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            other => return Err(format!("Unknown message role: {}", other)),
        };

        if !effort_emitted && role != "system" && role != "developer" {
            emit_thinking_effort(&mut out, opts.reasoning_effort)?;
            effort_emitted = true;
            system_prefix_bytes = out.len();
        }

        let mut header = String::from(base_role_tok);
        let msg_name = message
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        if role == "tool" {
            if let Some(name) = msg_name {
                header.push_str(name);
            } else if let Some(tc_id) = message
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                for prev in messages {
                    if prev.get("role").and_then(|v| v.as_str()) == Some("assistant") {
                        if let Some(tcs) = prev.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                if tc.get("id").and_then(|v| v.as_str()) == Some(tc_id) {
                                    if let Some(fn_name) = tc
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(|n| n.as_str())
                                    {
                                        header.push_str(fn_name);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if role == "assistant" {
            if let Some(name) = msg_name {
                header.push_str(name);
            }
        }

        let reasoning = if role == "assistant" {
            message
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .or_else(|| message.get("reasoning").and_then(|v| v.as_str()))
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        let tool_calls = if role == "assistant" {
            message
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
        } else {
            None
        };

        if let Some(rc) = reasoning {
            out.push_str(&header);
            out.push_str("<|content_thinking|>");
            out.push_str(rc);
            out.push_str("<|end_message|>");
        }

        match message.get("content") {
            Some(JsonValue::String(s)) => {
                let emit_str = !s.is_empty()
                    || !(role == "assistant" && (tool_calls.is_some() || reasoning.is_some()));
                if emit_str {
                    out.push_str(&header);
                    out.push_str("<|content_text|>");
                    out.push_str(s);
                    out.push_str("<|end_message|>");
                }
            }
            Some(JsonValue::Array(parts)) if !parts.is_empty() => {
                for part in parts {
                    if let Some(s) = part.as_str() {
                        out.push_str(&header);
                        out.push_str("<|content_text|>");
                        out.push_str(s);
                        out.push_str("<|end_message|>");
                        continue;
                    }
                    let part_type = part.get("type").and_then(|v| v.as_str());
                    match part_type {
                        None | Some("text") | Some("input_text") => {
                            let text_part = part.get("text").and_then(|v| v.as_str()).unwrap_or("");
                            out.push_str(&header);
                            out.push_str("<|content_text|>");
                            out.push_str(text_part);
                            out.push_str("<|end_message|>");
                        }
                        Some("image") | Some("input_image") | Some("image_url") => {
                            if role != "user" && role != "tool" {
                                return Err(
                                    "Image content is only supported for user and tool messages"
                                        .to_string(),
                                );
                            }
                            has_image = true;
                            out.push_str(&header);
                            out.push_str("<|content_image|><|unused_200054|><|end_message|>");
                        }
                        Some("audio") | Some("input_audio") | Some("audio_url") => {
                            return Err("Inkling 2 does not accept audio input".to_string());
                        }
                        Some(other) => {
                            return Err(format!("Unsupported content part type: {}", other));
                        }
                    }
                }
            }
            _ => {}
        }

        if let Some(tcs) = tool_calls {
            for tc in tcs {
                let fn_obj = tc
                    .get("function")
                    .ok_or_else(|| "tool call missing 'function'".to_string())?;
                let fn_name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "tool call function name must be a string".to_string())?;
                if let Some(mname) = msg_name {
                    if mname != fn_name {
                        return Err(format!(
                            "assistant name {} does not match its tool call {}",
                            mname, fn_name
                        ));
                    }
                }
                // Canonicalize arguments: accept parsed JsonValue::Object directly, or parse a
                // JSON string encoding an object (OpenAI wire format) cleanly.
                let parsed_args_owned: JsonValue;
                let args_entries: &[(String, JsonValue)] = match fn_obj.get("arguments") {
                    None | Some(JsonValue::Null) => &[],
                    Some(JsonValue::Object(entries)) => entries.as_slice(),
                    Some(JsonValue::String(s)) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() || trimmed == "{}" {
                            &[]
                        } else {
                            parsed_args_owned = parse_json(trimmed).map_err(|e| {
                                format!("tool call arguments string is not valid JSON: {}", e)
                            })?;
                            parsed_args_owned.as_object().ok_or_else(|| {
                                "tool call arguments must be an object".to_string()
                            })?
                        }
                    }
                    _ => return Err("tool call arguments must be an object".to_string()),
                };

                out.push_str("<|message_model|>");
                out.push_str(fn_name);
                out.push_str("<|content_invoke_tool_json|>{\"name\":");
                write_compact_json(&JsonValue::String(fn_name.to_string()), true, &mut out);
                out.push_str(",\"args\":{");
                let mut sorted: Vec<&(String, JsonValue)> = args_entries.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                for (k_idx, (k, v)) in sorted.iter().enumerate() {
                    if k_idx > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    write_json_escaped(k, &mut out);
                    out.push_str("\":");
                    // Match template: `value | tojson(separators=(",", ":"))` (preserves nested key order)
                    write_compact_json(v, false, &mut out);
                }
                out.push_str("}}<|end_message|>");
            }
        }

        if role == "assistant" {
            out.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        emit_thinking_effort(&mut out, opts.reasoning_effort)?;
        system_prefix_bytes = out.len();
    }

    Ok(InklingRenderedPrompt {
        prompt: out,
        has_image,
        system_prefix_bytes,
    })
}

// ============================================================================
// Inkling-2-Mini Incremental Streaming & Batch Response Parser
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl InklingParsedToolCall {
    pub fn to_openai_message_json(&self) -> String {
        format!(
            r#"{{"id":"{}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}"#,
            json_escape(&self.id),
            json_escape(&self.name),
            json_escape(&self.arguments)
        )
    }

    pub fn to_openai_delta_json(&self) -> String {
        format!(
            r#"{{"index":{},"id":"{}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}"#,
            self.index,
            json_escape(&self.id),
            json_escape(&self.name),
            json_escape(&self.arguments)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InklingStreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(InklingParsedToolCall),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingParsedOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<InklingParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingBlockKind {
    Between,
    Thinking,
    Content,
    ToolJson,
}

const TAG_MESSAGE_MODEL: &str = "<|message_model|>";
const TAG_CONTENT_THINKING: &str = "<|content_thinking|>";
const TAG_CONTENT_TEXT: &str = "<|content_text|>";
const TAG_CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
const TAG_CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const TAG_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const TAG_END_MESSAGE: &str = "<|end_message|>";
const TAG_END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// Incremental streaming parser matching `tokenizer_config.json`'s `response_template`:
/// extracts `reasoning_content`, `content`, and structured `tool_calls` across arbitrary token chunks.
pub struct InklingStreamParser {
    state: InklingBlockKind,
    buf: String,
    tool_buf: String,
    pending_channel: String,
    next_tool_idx: usize,
    id_prefix: String,
}

impl InklingStreamParser {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            state: InklingBlockKind::Between,
            buf: String::new(),
            tool_buf: String::new(),
            pending_channel: String::new(),
            next_tool_idx: 0,
            id_prefix: id_prefix.into(),
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<InklingStreamEvent> {
        let mut events = Vec::new();
        if chunk.is_empty() {
            return events;
        }
        self.buf.push_str(chunk);
        self.drain_events(false, &mut events);
        events
    }

    pub fn finish(&mut self) -> Vec<InklingStreamEvent> {
        let mut events = Vec::new();
        self.drain_events(true, &mut events);
        events
    }

    fn drain_events(&mut self, eof: bool, events: &mut Vec<InklingStreamEvent>) {
        loop {
            match self.state {
                InklingBlockKind::Between => {
                    // Strip leading `<|content_model_end_sampling|>` or `<|end_message|>` markers.
                    if self.buf.starts_with(TAG_END_SAMPLING) {
                        self.buf.drain(..TAG_END_SAMPLING.len());
                        continue;
                    }
                    if self.buf.starts_with(TAG_END_MESSAGE) {
                        self.buf.drain(..TAG_END_MESSAGE.len());
                        continue;
                    }

                    // Locate earliest content-open tag in `self.buf`.
                    let open_tags: [(&str, InklingBlockKind); 5] = [
                        (TAG_CONTENT_THINKING, InklingBlockKind::Thinking),
                        (TAG_CONTENT_TEXT, InklingBlockKind::Content),
                        (TAG_CONTENT_TOOL_ERROR, InklingBlockKind::Content),
                        (TAG_CONTENT_INVOKE_TOOL_TEXT, InklingBlockKind::Content),
                        (TAG_CONTENT_INVOKE_TOOL_JSON, InklingBlockKind::ToolJson),
                    ];

                    let mut best: Option<(usize, usize, InklingBlockKind)> = None;
                    for &(tag, kind) in &open_tags {
                        if let Some(pos) = self.buf.find(tag) {
                            if best.map(|b| pos < b.0).unwrap_or(true) {
                                best = Some((pos, tag.len(), kind));
                            }
                        }
                    }

                    if let Some((pos, tag_len, kind)) = best {
                        let header = &self.buf[..pos];
                        self.pending_channel.clear();
                        if let Some(after_mm) = header.rfind(TAG_MESSAGE_MODEL) {
                            let chan = header[after_mm + TAG_MESSAGE_MODEL.len()..].trim();
                            if !chan.is_empty() && !chan.contains('<') {
                                self.pending_channel.push_str(chan);
                            }
                        }
                        self.buf.drain(..pos + tag_len);
                        self.tool_buf.clear();
                        self.state = kind;
                        continue;
                    }

                    if eof && !self.buf.is_empty() {
                        // Plain-text fallback if model generated text without framing tags.
                        let rem = self
                            .buf
                            .replace(TAG_MESSAGE_MODEL, "")
                            .replace(TAG_END_SAMPLING, "")
                            .replace(TAG_END_MESSAGE, "");
                        self.buf.clear();
                        if !rem.is_empty() {
                            events.push(InklingStreamEvent::Content(rem));
                        }
                    }
                    break;
                }
                InklingBlockKind::Thinking | InklingBlockKind::Content => {
                    let is_thinking = self.state == InklingBlockKind::Thinking;
                    if let Some((end_pos, end_len)) = find_earliest_end(&self.buf) {
                        if end_pos > 0 {
                            let piece = self.buf[..end_pos].to_string();
                            events.push(if is_thinking {
                                InklingStreamEvent::Reasoning(piece)
                            } else {
                                InklingStreamEvent::Content(piece)
                            });
                        }
                        self.buf.drain(..end_pos + end_len);
                        self.state = InklingBlockKind::Between;
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() {
                            let piece = std::mem::take(&mut self.buf);
                            events.push(if is_thinking {
                                InklingStreamEvent::Reasoning(piece)
                            } else {
                                InklingStreamEvent::Content(piece)
                            });
                        }
                        self.state = InklingBlockKind::Between;
                        break;
                    }
                    // Emit safe prefix excluding any partial suffix of `<|end_message|>` or `<|content_model_end_sampling|>`.
                    let hold = max_partial_suffix_len(&self.buf, &[TAG_END_MESSAGE, TAG_END_SAMPLING]);
                    let safe_len = self.buf.len().saturating_sub(hold);
                    if safe_len > 0 {
                        let piece = self.buf[..safe_len].to_string();
                        self.buf.drain(..safe_len);
                        events.push(if is_thinking {
                            InklingStreamEvent::Reasoning(piece)
                        } else {
                            InklingStreamEvent::Content(piece)
                        });
                    }
                    break;
                }
                InklingBlockKind::ToolJson => {
                    if let Some((end_pos, end_len)) = find_earliest_end(&self.buf) {
                        self.tool_buf.push_str(&self.buf[..end_pos]);
                        self.buf.drain(..end_pos + end_len);
                        self.flush_tool_call(events);
                        self.state = InklingBlockKind::Between;
                        continue;
                    }
                    if eof {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        self.flush_tool_call(events);
                        self.state = InklingBlockKind::Between;
                        break;
                    }
                    let hold = max_partial_suffix_len(&self.buf, &[TAG_END_MESSAGE, TAG_END_SAMPLING]);
                    let safe_len = self.buf.len().saturating_sub(hold);
                    if safe_len > 0 {
                        self.tool_buf.push_str(&self.buf[..safe_len]);
                        self.buf.drain(..safe_len);
                    }
                    break;
                }
            }
        }
    }

    fn flush_tool_call(&mut self, events: &mut Vec<InklingStreamEvent>) {
        let raw = self.tool_buf.trim();
        if raw.is_empty() {
            self.tool_buf.clear();
            return;
        }
        if let Ok(val) = parse_json(raw) {
            let name = val
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .or_else(|| {
                    if !self.pending_channel.is_empty() {
                        Some(self.pending_channel.clone())
                    } else {
                        None
                    }
                });
            if let Some(fn_name) = name {
                let args_json = match val.get("args").or_else(|| val.get("arguments")) {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(other) => other.to_json_string(),
                    None => "{}".to_string(),
                };
                let idx = self.next_tool_idx;
                self.next_tool_idx += 1;
                events.push(InklingStreamEvent::ToolCall(InklingParsedToolCall {
                    index: idx,
                    id: format!("{}_{}", self.id_prefix, idx),
                    name: fn_name,
                    arguments: args_json,
                }));
                self.tool_buf.clear();
                return;
            }
        }
        // Fallback if malformed JSON: preserve raw output as Content so nothing is silently dropped.
        events.push(InklingStreamEvent::Content(raw.to_string()));
        self.tool_buf.clear();
    }
}

fn find_earliest_end(s: &str) -> Option<(usize, usize)> {
    let a = s.find(TAG_END_MESSAGE).map(|p| (p, TAG_END_MESSAGE.len()));
    let b = s.find(TAG_END_SAMPLING).map(|p| (p, TAG_END_SAMPLING.len()));
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn max_partial_suffix_len(s: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    let s_bytes = s.as_bytes();
    for &tag in tags {
        let t_bytes = tag.as_bytes();
        let max_k = s_bytes.len().min(t_bytes.len().saturating_sub(1));
        for k in (best + 1..=max_k).rev() {
            if s_bytes[s_bytes.len() - k..] == t_bytes[..k] {
                best = k;
                break;
            }
        }
    }
    best
}

/// Non-streaming convenience wrapper around `InklingStreamParser`.
pub fn parse_inkling_output(raw: &str, id_prefix: &str) -> InklingParsedOutput {
    let mut parser = InklingStreamParser::new(id_prefix);
    let mut events = parser.push(raw);
    events.extend(parser.finish());

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for ev in events {
        match ev {
            InklingStreamEvent::Reasoning(r) => reasoning.push_str(&r),
            InklingStreamEvent::Content(c) => content.push_str(&c),
            InklingStreamEvent::ToolCall(tc) => tool_calls.push(tc),
        }
    }
    InklingParsedOutput {
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
        content,
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpt4o_pretokenize_exact_rules() {
        // Contractions attached to words (unlike Qwen3.5), 1-3 digit runs, CamelCase/ALLCAPS,
        // CJK + ASCII mixed boundaries, punctuation + trailing newlines/slashes, whitespace.
        assert_eq!(
            split_pretokenize_gpt4o("The capital of France is Paris, and the square root of 144 is"),
            vec![
                "The", " capital", " of", " France", " is", " Paris", ",", " and", " the",
                " square", " root", " of", " ", "144", " is"
            ]
        );
        assert_eq!(
            split_pretokenize_gpt4o("don't I've we'll 12345"),
            vec!["don't", " I've", " we'll", " ", "123", "45"]
        );
        assert_eq!(
            split_pretokenize_gpt4o("HTTPServer CamelCase ALLCAPS"),
            vec!["HTTPServer", " Camel", "Case", " ALLCAPS"]
        );
        assert_eq!(
            split_pretokenize_gpt4o("    def foo(x=1234):"),
            vec!["   ", " def", " foo", "(x", "=", "123", "4", "):"]
        );
        assert_eq!(
            split_pretokenize_gpt4o("你好WORLD 你好World"),
            vec!["你好", "WORLD", " 你好World"]
        );
    }

    #[test]
    fn test_inkling_chat_template_reasoning_efforts_and_tools() {
        let msgs = vec![
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("system".into())),
                ("content".into(), JsonValue::String("You are helpful.".into())),
            ]),
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("user".into())),
                ("content".into(), JsonValue::String("What is 2+2?".into())),
            ]),
        ];

        // Effort "none" emits `0` (NOT `0.0`) right after system and before user!
        let r_none = render_inkling_chat_prompt(
            &msgs,
            None,
            &InklingChatRenderOptions {
                reasoning_effort: InklingReasoningEffort::from_api_str("none").unwrap(),
            },
        )
        .unwrap();
        assert_eq!(
            r_none.prompt,
            "<|message_system|><|content_text|>You are helpful.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>What is 2+2?<|end_message|>"
        );

        // Effort "max" -> 0.99, "medium" -> 0.7, "minimal" -> 0.1
        for (name, expected_lvl) in [
            ("minimal", "0.1"),
            ("low", "0.2"),
            ("medium", "0.7"),
            ("high", "0.9"),
            ("xhigh", "0.99"),
            ("max", "0.99"),
        ] {
            let eff = InklingReasoningEffort::from_api_str(name).unwrap();
            assert_eq!(eff.format_level().unwrap(), expected_lvl);
        }
        assert!(InklingReasoningEffort::from_api_str("bogus").is_err());
        assert!(InklingReasoningEffort::from_numeric(1.0).is_err());

        // Tools + multi-turn assistant tool_calls + tool response matching template verbatim!
        let tools = vec![JsonValue::Object(vec![
            ("type".into(), JsonValue::String("function".into())),
            (
                "function".into(),
                JsonValue::Object(vec![
                    ("name".into(), JsonValue::String("get_weather".into())),
                    ("description".into(), JsonValue::String("Fetch weather".into())),
                    (
                        "parameters".into(),
                        JsonValue::Object(vec![("type".into(), JsonValue::String("object".into()))]),
                    ),
                ]),
            ),
        ])];
        let convo = vec![
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("user".into())),
                ("content".into(), JsonValue::String("Weather in Austin?".into())),
            ]),
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("assistant".into())),
                ("reasoning_content".into(), JsonValue::String("Need tool.".into())),
                ("content".into(), JsonValue::String(String::new())),
                (
                    "tool_calls".into(),
                    JsonValue::Array(vec![JsonValue::Object(vec![
                        ("id".into(), JsonValue::String("call_0".into())),
                        (
                            "function".into(),
                            JsonValue::Object(vec![
                                ("name".into(), JsonValue::String("get_weather".into())),
                                (
                                    "arguments".into(),
                                    JsonValue::Object(vec![
                                        ("units".into(), JsonValue::String("f".into())),
                                        ("city".into(), JsonValue::String("Austin".into())),
                                    ]),
                                ),
                            ]),
                        ),
                    ])]),
                ),
            ]),
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("tool".into())),
                ("tool_call_id".into(), JsonValue::String("call_0".into())),
                ("content".into(), JsonValue::String("75F".into())),
            ]),
        ];
        let rendered = render_inkling_chat_prompt(&convo, Some(&tools), &InklingChatRenderOptions::default()).unwrap();
        assert!(rendered.prompt.starts_with(
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Fetch weather\",\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>"
        ));
        assert!(rendered.prompt.contains(
            "<|message_model|><|content_thinking|>Need tool.<|end_message|>"
        ));
        assert!(rendered.prompt.contains(
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Austin\",\"units\":\"f\"}}<|end_message|><|content_model_end_sampling|>"
        ));
        assert!(rendered.prompt.ends_with(
            "<|message_tool|>get_weather<|content_text|>75F<|end_message|>"
        ));
    }

    #[test]
    fn test_inkling_stream_parser_chunk_invariance() {
        let sample = "<|message_model|><|content_thinking|>Step 1.\nStep 2.<|end_message|>\
                      <|message_model|><|content_text|>Calling tool now.<|end_message|>\
                      <|message_model|>calc<|content_invoke_tool_json|>{\"name\":\"calc\",\"args\":{\"x\":12,\"y\":3}}<|end_message|>\
                      <|content_model_end_sampling|>";

        let full = parse_inkling_output(sample, "call");
        assert_eq!(full.reasoning_content.as_deref(), Some("Step 1.\nStep 2."));
        assert_eq!(full.content, "Calling tool now.");
        assert_eq!(full.tool_calls.len(), 1);
        assert_eq!(full.tool_calls[0].name, "calc");
        assert_eq!(full.tool_calls[0].arguments, r#"{"x":12,"y":3}"#);

        // Verify byte/char-at-a-time streaming yields identical parsed result!
        let mut p = InklingStreamParser::new("call");
        let mut r = String::new();
        let mut c = String::new();
        let mut tcs = Vec::new();
        for ch in sample.chars() {
            let mut s = [0u8; 4];
            for ev in p.push(ch.encode_utf8(&mut s)) {
                match ev {
                    InklingStreamEvent::Reasoning(x) => r.push_str(&x),
                    InklingStreamEvent::Content(x) => c.push_str(&x),
                    InklingStreamEvent::ToolCall(tc) => tcs.push(tc),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                InklingStreamEvent::Reasoning(x) => r.push_str(&x),
                InklingStreamEvent::Content(x) => c.push_str(&x),
                InklingStreamEvent::ToolCall(tc) => tcs.push(tc),
            }
        }
        assert_eq!(Some(r), full.reasoning_content);
        assert_eq!(c, full.content);
        assert_eq!(tcs, full.tool_calls);
    }

    #[test]
    fn test_inkling_tokenizer_against_official_json_if_present() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let path = Path::new(&models_dir).join("inkling-2-mini/official/tokenizer.json");
        if !path.is_file() {
            return;
        }
        let tok = InklingTokenizer::from_hf_tokenizer_json(&path).unwrap();
        assert_eq!(tok.vocab_size(), 200_058);
        assert_eq!(tok.eos_token_id, 200_006);
        assert_eq!(tok.pad_token_id, 199_999);
        assert_eq!(tok.mask_token_id, 200_056);

        let prompt = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>The capital of France is Paris, and the square root of 144 is<|end_message|>";
        let ids = tok.encode(prompt);
        assert_eq!(ids[0], INKLING_TOKEN_MESSAGE_SYSTEM);
        assert_eq!(ids[1], INKLING_TOKEN_CONTENT_TEXT);
        assert_eq!(*ids.last().unwrap(), INKLING_TOKEN_END_MESSAGE);
        assert_eq!(tok.decode(&ids, false), prompt);

        // Verify 100% token-for-token parity against llama.cpp /tokenize oracle if present!
        if let Ok(oracle_env) = std::env::var("ABYSS_TEST_INKLING_TOKENIZE_ORACLE") {
            let oracle_path = Path::new(&oracle_env);
            if oracle_path.is_file() {
                let raw = std::fs::read_to_string(oracle_path).unwrap();
                let doc = parse_json(&raw).unwrap();
                let cases = doc.get("cases").and_then(|v| v.as_array()).unwrap();
                assert!(!cases.is_empty());
                for case in cases {
                    let label = case.get("label").and_then(|v| v.as_str()).unwrap_or("?");
                    let text = case.get("text").and_then(|v| v.as_str()).unwrap();
                    let expected: Vec<u32> = case
                        .get("tokens")
                        .and_then(|v| v.as_array())
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u32)
                        .collect();
                    let got = tok.encode(text);
                    assert_eq!(
                        got, expected,
                        "InklingTokenizer mismatch vs llama.cpp oracle on case '{}'",
                        label
                    );
                }
            }
        }
    }
}
