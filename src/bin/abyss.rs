use abyss::engine::{
    build_synthetic_qwen38_and_dflash2_ggufs, AbyssEngine, EngineConfig, GenerationRequest,
};
use abyss::flash_next_engine::{FlashNextEngine, FlashNextEngineConfig};
use abyss::inkling_engine::{InklingEngine, InklingEngineConfig};
use abyss::paged_kv::RadixKvConfig;
use abyss::quant::KvCacheType;
use abyss::qwen38_engine::{parse_prompt_ids_file, Qwen38Engine, Qwen38EngineConfig};
use abyss::qwen4_engine::{Qwen4Engine, Qwen4EngineConfig};
use abyss::scheduler::SchedulerConfig;
use abyss::server::{run_server, run_server_engine, BenchRequestOptions, ServerConfig};
use abyss::serving::run_concurrent_server;
use abyss::tokenizer::ReasoningEffort;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineChoice {
    Auto,
    Qwen4,
    Inkling,
    FlashNext,
    V2,
    Legacy,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cfg = EngineConfig::default();
    let mut srv_cfg = ServerConfig::default();
    let mut prompt =
        String::from("Explain why Gated DeltaNet + DFlash2 excels on unified LPDDR5X memory.");
    let mut n_predict = 128usize;
    let mut n_predict_explicit = false;
    let mut self_test = false;
    let mut serve_mode = false;
    let mut use_chat_template = true;
    let mut tree_temp: Option<f32> = None;
    let mut cli_top_k: Option<u32> = None;
    let mut cli_repeat_penalty: Option<f32> = None;
    let mut bench_prompt_ids: Option<PathBuf> = None;
    let mut cli_no_draft = false;
    let mut draft_model_explicit = false;
    let mut cli_draft_len: usize = 8;
    let mut cli_adaptive_draft = false;
    let mut ppl_file: Option<PathBuf> = None;
    let mut ppl_chunks: usize = 0;
    let mut ppl_ctx: Option<usize> = None;
    let mut ctx_size_explicit = false;
    let mut cache_ram_explicit = false;
    let mut cli_max_seqs: usize = 8;
    let mut cli_kv_pool_gb: Option<f64> = None;
    let mut cli_ram_checkpoint_gb: Option<f64> = None;
    let mut cli_prefill_chunk: usize = 512;
    let mut cli_cache_idle_ttl_secs: u64 = 300;
    let mut ple_in_ram = env::var("ABYSS_PLE_IN_RAM")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut ple_nvme = env::var("ABYSS_QWEN4_PLE_NVME")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut qwen4_slabs = env::var("ABYSS_QWEN4_SLABS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut cli_mtp_enabled: Option<bool> = None;
    let mut cli_mtp_steps: Option<usize> = None;
    let mut dn_state_is_f16 = env::var("ABYSS_DN_STATE_F16")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut print_token_ids = false;
    let mut raw_reasoning_effort: Option<String> = None;
    let mut engine_choice = match env::var("ABYSS_ENGINE").as_deref() {
        Ok("legacy") => EngineChoice::Legacy,
        Ok("v2") | Ok("qwen38") => EngineChoice::V2,
        Ok("qwen4") | Ok("qwen4moe") => EngineChoice::Qwen4,
        Ok("flash-next") | Ok("flash_next") | Ok("qwen4exp") => EngineChoice::FlashNext,
        Ok("inkling") | Ok("inkling2") | Ok("inkling2_loop") | Ok("inkling-2") => {
            EngineChoice::Inkling
        }
        _ => EngineChoice::Auto,
    };

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.model_path = PathBuf::from(v);
                }
            }
            "--draft-model" | "-md" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    draft_model_explicit = true;
                    cfg.draft_model_path = if v == "none" {
                        None
                    } else {
                        Some(PathBuf::from(v))
                    };
                }
            }
            "--mmproj" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.mmproj_path = if v == "none" {
                        None
                    } else {
                        Some(PathBuf::from(v))
                    };
                }
            }
            "--kv-type" | "--kv" | "-ctk" | "-ctv" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.kv_type = KvCacheType::from_str(v).expect("invalid --kv-type");
                }
            }
            "--ctx-size" | "-c" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.ctx_size = v.parse().unwrap_or(262_144);
                    ctx_size_explicit = true;
                }
            }
            "--cache-ram" | "--cache-ram-mib" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.cache_ram_mib = v.parse().unwrap_or(32_768);
                    cache_ram_explicit = true;
                }
            }
            "--checkpoint-every" | "--checkpoint-min-step" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.checkpoint_every = v.parse().unwrap_or(4096);
                }
            }
            "--slot-save-path" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.slot_save_path = PathBuf::from(v);
                }
            }
            "--alias" | "-a" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.aliases = v.split(',').map(|s| s.trim().to_string()).collect();
                }
            }
            "--temp" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.sampling.temperature = v.parse().unwrap_or(1.0);
                }
            }
            "--top-p" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.sampling.top_p = v.parse().unwrap_or(0.95);
                }
            }
            "--top-k" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cli_top_k = v.parse().ok();
                }
            }
            "--repeat-penalty" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cli_repeat_penalty = v.parse().ok();
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if let Ok(s) = v.parse::<u64>() {
                        cfg.seed = s;
                    }
                }
            }
            "--no-rejection" => {
                cfg.sampling.use_rejection_sampling = false;
            }
            "--tree-budget" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.tree_budget = v.parse().unwrap_or(16);
                }
            }
            "--tree-temp" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    tree_temp = v.parse().ok();
                }
            }
            "--engine" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    engine_choice = match v.trim().to_ascii_lowercase().as_str() {
                        "legacy" => EngineChoice::Legacy,
                        "v2" | "qwen38" => EngineChoice::V2,
                        "qwen4" | "qwen4moe" => EngineChoice::Qwen4,
                        "flash-next" | "flash_next" | "qwen4exp" => EngineChoice::FlashNext,
                        "inkling" | "inkling2" | "inkling2_loop" | "inkling-2" => {
                            EngineChoice::Inkling
                        }
                        _ => EngineChoice::Auto,
                    };
                }
            }
            "--mtp" => {
                cli_mtp_enabled = Some(true);
            }
            "--no-mtp" => {
                cli_mtp_enabled = Some(false);
            }
            "--mtp-steps" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if let Ok(k) = v.parse::<usize>() {
                        cli_mtp_steps = Some(k.clamp(1, 4));
                    }
                }
            }
            "--ple-nvme" => {
                ple_nvme = true;
            }
            "--slabs" => {
                qwen4_slabs = true;
            }
            "--ple-in-ram" => {
                ple_in_ram = true;
            }
            "--dn-state-f16" => {
                dn_state_is_f16 = true;
            }
            "--print-token-ids" => {
                print_token_ids = true;
            }
            "--bench-prompt-ids" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    bench_prompt_ids = Some(PathBuf::from(v));
                }
            }
            "--no-draft" => {
                cli_no_draft = true;
            }
            "--draft-len" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("adaptive") {
                        cli_draft_len = 8;
                        cli_adaptive_draft = true;
                    } else if let Ok(n) = v.parse::<usize>() {
                        cli_draft_len = n.clamp(1, 8);
                    }
                }
            }
            "--adaptive-draft" => {
                cli_adaptive_draft = true;
            }
            "--no-adaptive-draft" => {
                cli_adaptive_draft = false;
            }
            "--ppl" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ppl_file = Some(PathBuf::from(v));
                }
            }
            "--ppl-chunks" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ppl_chunks = v.parse().unwrap_or(0);
                }
            }
            "--ppl-ctx" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ppl_ctx = v.parse().ok();
                }
            }
            "--n-predict" | "--max-tokens" | "-n" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    n_predict = v.parse().unwrap_or(128);
                    n_predict_explicit = true;
                    srv_cfg.default_n_predict = n_predict;
                }
            }
            "--reasoning-effort" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.reasoning_effort = ReasoningEffort::from_str(v);
                    raw_reasoning_effort = Some(v.clone());
                }
            }
            "--prompt" | "-p" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    prompt = v.clone();
                }
            }
            "--prompt-file" | "-f" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    prompt = fs::read_to_string(v).expect("Failed to read --prompt-file");
                }
            }
            "--raw" => {
                use_chat_template = false;
            }
            "--self-test" => {
                self_test = true;
            }
            "--serve" => {
                serve_mode = true;
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') && next.contains(':') {
                        i += 1;
                        if let Some((h, p)) = next.split_once(':') {
                            srv_cfg.host = h.to_string();
                            srv_cfg.port = p.parse().unwrap_or(18080);
                        }
                    }
                }
            }
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    srv_cfg.host = v.clone();
                }
            }
            "--port" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    srv_cfg.port = v.parse().unwrap_or(18080);
                }
            }
            "--max-seqs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cli_max_seqs = v.parse::<usize>().unwrap_or(8).clamp(1, 8);
                }
            }
            "--kv-pool-gb" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if let Ok(gb) = v.parse::<f64>() {
                        cli_kv_pool_gb = Some(gb.max(1.0));
                    }
                }
            }
            "--ram-checkpoint-gb" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if let Ok(gb) = v.parse::<f64>() {
                        cli_ram_checkpoint_gb = Some(gb.max(0.0));
                    }
                }
            }
            "--prefill-chunk" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cli_prefill_chunk = v.parse::<usize>().unwrap_or(512).clamp(64, 2048);
                }
            }
            "--cache-idle-ttl" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cli_cache_idle_ttl_secs = v.parse::<u64>().unwrap_or(300).max(5);
                }
            }
            _ => {}
        }
        i += 1;
    }

    if serve_mode && !n_predict_explicit {
        srv_cfg.default_n_predict = 4096;
    }

    if self_test {
        run_self_test(cfg);
        return;
    }

    let resolved_engine = match engine_choice {
        EngineChoice::Legacy => EngineChoice::Legacy,
        EngineChoice::V2 => EngineChoice::V2,
        EngineChoice::Qwen4 => EngineChoice::Qwen4,
        EngineChoice::FlashNext => EngineChoice::FlashNext,
        EngineChoice::Inkling => EngineChoice::Inkling,
        EngineChoice::Auto => {
            if Qwen4Engine::can_handle_paths(&cfg.model_path, cfg.kv_type, cfg.device_id) {
                EngineChoice::Qwen4
            } else if InklingEngine::can_handle_paths(&cfg.model_path, cfg.kv_type, cfg.device_id)
            {
                EngineChoice::Inkling
            } else if FlashNextEngine::can_handle_paths(
                &cfg.model_path,
                cfg.kv_type,
                cfg.device_id,
            ) {
                EngineChoice::FlashNext
            } else if Qwen38Engine::can_handle_paths(
                &cfg.model_path,
                cfg.draft_model_path.as_deref(),
                cfg.kv_type,
                cfg.device_id,
            ) {
                EngineChoice::V2
            } else {
                EngineChoice::Legacy
            }
        }
    };

    if resolved_engine == EngineChoice::Qwen4 {
        let mut q4_cfg = Qwen4EngineConfig::new(cfg.model_path.clone());
        q4_cfg.kv_type = cfg.kv_type;
        q4_cfg.ctx_size = if ctx_size_explicit {
            cfg.ctx_size
        } else {
            32_768
        };
        q4_cfg.sampling = cfg.sampling;
        if let Some(k) = cli_top_k {
            q4_cfg.top_k = k;
        }
        if let Some(rp) = cli_repeat_penalty {
            q4_cfg.repeat_penalty = rp;
        }
        q4_cfg.seed = cfg.seed;
        q4_cfg.aliases = cfg.aliases.clone();
        if let Some(ref eff_str) = raw_reasoning_effort {
            match ReasoningEffort::validate_qwen4_api_str(eff_str) {
                Ok(e) => q4_cfg.reasoning_effort = e,
                Err(msg) => {
                    eprintln!("error: {}", msg);
                    std::process::exit(1);
                }
            }
        }
        q4_cfg.dn_state_is_f16 |= dn_state_is_f16;
        q4_cfg.residency.use_slabs = qwen4_slabs;
        q4_cfg.residency.ple_nvme = ple_nvme;
        q4_cfg.residency.ple_in_ram = ple_in_ram;
        q4_cfg.device_id = cfg.device_id;
        if draft_model_explicit {
            q4_cfg.draft_model_path = cfg.draft_model_path.clone();
        }
        q4_cfg.draft_len = cli_draft_len;
        q4_cfg.adaptive_draft = cli_adaptive_draft;
        if let Some(en) = cli_mtp_enabled {
            q4_cfg.mtp_enabled = en;
        }
        if cli_no_draft {
            q4_cfg.mtp_enabled = false;
            q4_cfg.draft_model_path = None;
        }
        if let Some(k) = cli_mtp_steps {
            q4_cfg.mtp_steps = k;
        }
        if serve_mode {
            q4_cfg.paged_serve_mode = true;
            q4_cfg.max_seqs = cli_max_seqs;
            q4_cfg.kv_pool_gb = cli_kv_pool_gb.unwrap_or(8.0);
        }

        if let Some(ref ppl_path) = ppl_file {
            let eval_ctx = ppl_ctx.unwrap_or(if ctx_size_explicit { cfg.ctx_size } else { 512 });
            if !ctx_size_explicit || q4_cfg.ctx_size < eval_ctx {
                q4_cfg.ctx_size = eval_ctx;
            }
            q4_cfg.mtp_enabled = false;
            q4_cfg.draft_model_path = None;
            let mut engine = match Qwen4Engine::load(q4_cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error loading Qwen4Engine: {}", err);
                    std::process::exit(1);
                }
            };
            let text = fs::read_to_string(ppl_path).unwrap_or_else(|e| {
                eprintln!("error reading --ppl file '{}': {}", ppl_path.display(), e);
                std::process::exit(1);
            });
            if let Err(err) = engine.eval_perplexity(&text, eval_ctx, ppl_chunks) {
                eprintln!("error computing perplexity: {}", err);
                std::process::exit(1);
            }
            return;
        }

        let mut engine = match Qwen4Engine::load(q4_cfg) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error loading Qwen4Engine: {}", err);
                std::process::exit(1);
            }
        };

        if serve_mode {
            let ram_ckpt_bytes = if let Some(gb) = cli_ram_checkpoint_gb {
                (gb * (1024.0 * 1024.0 * 1024.0)) as usize
            } else if cache_ram_explicit {
                cfg.cache_ram_mib.saturating_mul(1024 * 1024)
            } else {
                3 * 1024 * 1024 * 1024
            };
            let sched_cfg = SchedulerConfig {
                max_running_seqs: engine.target_max_slots(),
                prefill_chunk_tokens: cli_prefill_chunk,
                kv_config: RadixKvConfig {
                    num_pages: engine.target_num_kv_pages(),
                    short_leaf_ttl: Duration::from_secs(cli_cache_idle_ttl_secs),
                    deep_branch_ttl: Duration::from_secs(cli_cache_idle_ttl_secs.saturating_mul(3)),
                    ram_checkpoint_max_bytes: ram_ckpt_bytes,
                    ..RadixKvConfig::default()
                },
                ..SchedulerConfig::default()
            };
            if let Err(e) = run_concurrent_server(engine, &srv_cfg, sched_cfg) {
                eprintln!("server error: {}", e);
                std::process::exit(1);
            }
            return;
        }

        let prompt_ids_path = bench_prompt_ids
            .or_else(|| env::var_os("ABYSS_BENCH_PROMPT_IDS").map(PathBuf::from));
        let prompt_ids = prompt_ids_path.map(|p| match parse_prompt_ids_file(&p) {
            Ok(ids) => ids,
            Err(err) => {
                eprintln!("error loading prompt IDs: {}", err);
                std::process::exit(1);
            }
        });

        let mut req = GenerationRequest::new(&prompt, n_predict);
        if prompt_ids.is_some() {
            req.use_chat_template = false;
            req.stop_on_eos = false;
        } else {
            req.use_chat_template = use_chat_template;
        }
        let bench_opts = BenchRequestOptions {
            prompt_ids_override: prompt_ids,
            no_draft: cli_no_draft || (!engine.dflash2_active() && !engine.cfg.mtp_enabled),
            ..Default::default()
        };

        let out = match engine.generate_streaming(&req, &bench_opts, &mut |_, _| {}) {
            Ok(o) => o,
            Err(err) => {
                eprintln!("generation failed: {}", err);
                std::process::exit(1);
            }
        };
        println!("{}", out.text);
        if print_token_ids {
            eprintln!("[tokens] {:?}", out.tokens);
        }
        let pp_tps = if out.prefill_ms > 0.0 {
            out.prompt_tokens as f64 / (out.prefill_ms / 1000.0)
        } else {
            0.0
        };
        let tok_per_step = if out.steps > 0 {
            out.tokens.len().saturating_sub(1) as f64 / out.steps as f64
        } else {
            0.0
        };
        if out.draft_n > 0 {
            if engine.dflash2_active() {
                eprintln!(
                    "[abyss-qwen4] kv={} graph={} | prompt={} tok (cached={}, {:.1} ms, {:.2} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} accept={}/{} ({:.1}%, {:.2} tok/step) | draft={:.1}ms target={:.1}ms finish={:.1}ms | drafter=dflash2 draft_len={}{} T={:.2}",
                    engine.cfg.kv_type.as_str(),
                    if engine.hip_graph_enabled() { "on" } else { "off" },
                    out.prompt_tokens,
                    out.cached_tokens,
                    out.prefill_ms,
                    pp_tps,
                    out.tokens.len(),
                    out.decode_ms,
                    out.tok_per_sec,
                    out.steps,
                    out.draft_n_accepted,
                    out.draft_n,
                    out.acceptance_rate * 100.0,
                    tok_per_step,
                    out.draft_ms,
                    out.target_ms,
                    out.finish_ms,
                    engine.cfg.draft_len,
                    if engine.cfg.adaptive_draft { "(adaptive)" } else { "" },
                    engine.cfg.sampling.temperature,
                );
            } else {
                eprintln!(
                    "[abyss-qwen4] kv={} graph={} | prompt={} tok (cached={}, {:.1} ms, {:.2} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} accept={}/{} ({:.1}%, {:.2} tok/step) | draft={:.1}ms target={:.1}ms finish={:.1}ms | mtp_steps={} T={:.2}",
                    engine.cfg.kv_type.as_str(),
                    if engine.hip_graph_enabled() { "on" } else { "off" },
                    out.prompt_tokens,
                    out.cached_tokens,
                    out.prefill_ms,
                    pp_tps,
                    out.tokens.len(),
                    out.decode_ms,
                    out.tok_per_sec,
                    out.steps,
                    out.draft_n_accepted,
                    out.draft_n,
                    out.acceptance_rate * 100.0,
                    tok_per_step,
                    out.draft_ms,
                    out.target_ms,
                    out.finish_ms,
                    engine.cfg.mtp_steps,
                    engine.cfg.sampling.temperature,
                );
            }
        } else {
            eprintln!(
                "[abyss-qwen4] kv={} graph={} | prompt={} tok (cached={}, {:.1} ms, {:.2} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} target={:.1}ms | T={:.2}",
                engine.cfg.kv_type.as_str(),
                if engine.hip_graph_enabled() { "on" } else { "off" },
                out.prompt_tokens,
                out.cached_tokens,
                out.prefill_ms,
                pp_tps,
                out.tokens.len(),
                out.decode_ms,
                out.tok_per_sec,
                out.steps,
                out.target_ms,
                engine.cfg.sampling.temperature,
            );
        }
        return;
    }

    if resolved_engine == EngineChoice::Inkling {
        let mut ink_cfg =
            InklingEngineConfig::from_engine_config(&cfg, raw_reasoning_effort.as_deref());
        if !draft_model_explicit {
            ink_cfg.draft_model_path = None;
        }
        // In one-shot CLI mode (not --serve), skip multi-turn recurrent checkpoints unless
        // --cache-ram was explicitly passed, avoiding an unused 165 MiB D2H snapshot inside TTFT.
        if !serve_mode && !cache_ram_explicit {
            ink_cfg.cache_ram_mib = 0;
        }
        ink_cfg.draft_len = cli_draft_len;
        ink_cfg.adaptive_draft = cli_adaptive_draft;
        if let Some(k) = cli_top_k {
            ink_cfg.top_k = k;
        }
        if let Some(rp) = cli_repeat_penalty {
            ink_cfg.repeat_penalty = rp;
        }
        if serve_mode {
            ink_cfg.paged_serve_mode = true;
            ink_cfg.max_seqs = cli_max_seqs;
            ink_cfg.kv_pool_gb = cli_kv_pool_gb.unwrap_or(32.0);
        }
        if let Some(ref ppl_path) = ppl_file {
            let eval_ctx = ppl_ctx.unwrap_or(if ctx_size_explicit { cfg.ctx_size } else { 2048 });
            if !ctx_size_explicit || ink_cfg.ctx_size < eval_ctx {
                ink_cfg.ctx_size = eval_ctx;
            }
            ink_cfg.draft_model_path = None;
            let mut engine = match InklingEngine::from_config(ink_cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error loading InklingEngine: {}", err);
                    std::process::exit(1);
                }
            };
            let text = fs::read_to_string(ppl_path).unwrap_or_else(|e| {
                eprintln!("error reading --ppl file '{}': {}", ppl_path.display(), e);
                std::process::exit(1);
            });
            if let Err(err) = engine.eval_perplexity(&text, eval_ctx, ppl_chunks) {
                eprintln!("error computing perplexity: {}", err);
                std::process::exit(1);
            }
            return;
        }

        let mut engine = match InklingEngine::from_config(ink_cfg) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error loading InklingEngine: {}", err);
                std::process::exit(1);
            }
        };

        if serve_mode {
            let ram_ckpt_bytes = if let Some(gb) = cli_ram_checkpoint_gb {
                (gb * (1024.0 * 1024.0 * 1024.0)) as usize
            } else if cache_ram_explicit {
                cfg.cache_ram_mib.saturating_mul(1024 * 1024)
            } else {
                4 * 1024 * 1024 * 1024
            };
            let sched_cfg = SchedulerConfig {
                max_running_seqs: engine.target_exec.max_slots,
                prefill_chunk_tokens: cli_prefill_chunk,
                kv_config: RadixKvConfig {
                    num_pages: engine.target_exec.num_kv_pages,
                    short_leaf_ttl: Duration::from_secs(cli_cache_idle_ttl_secs),
                    deep_branch_ttl: Duration::from_secs(cli_cache_idle_ttl_secs.saturating_mul(3)),
                    ram_checkpoint_max_bytes: ram_ckpt_bytes,
                    ..RadixKvConfig::default()
                },
                ..SchedulerConfig::default()
            };
            if let Err(e) = run_concurrent_server(engine, &srv_cfg, sched_cfg) {
                eprintln!("server error: {}", e);
                std::process::exit(1);
            }
            return;
        }

        let prompt_ids_path = bench_prompt_ids
            .or_else(|| env::var_os("ABYSS_BENCH_PROMPT_IDS").map(PathBuf::from));
        let prompt_ids = prompt_ids_path.map(|p| match parse_prompt_ids_file(&p) {
            Ok(ids) => ids,
            Err(err) => {
                eprintln!("error loading prompt IDs: {}", err);
                std::process::exit(1);
            }
        });

        let mut req = GenerationRequest::new(&prompt, n_predict);
        if prompt_ids.is_some() {
            req.use_chat_template = false;
            req.stop_on_eos = false;
        } else {
            req.use_chat_template = use_chat_template;
        }

        let out = engine
            .generate_streaming_with_options(
                &req,
                prompt_ids.as_deref(),
                cli_no_draft,
                &mut |_, _| {},
            )
            .expect("generation failed");
        println!("{}", out.text);
        if print_token_ids {
            eprintln!("[tokens] {:?}", out.tokens);
        }
        let st = &out.stats;
        let pp_tps = if st.prefill_ms > 0.0 {
            st.prompt_tokens as f64 / (st.prefill_ms / 1000.0)
        } else {
            0.0
        };
        if st.draft_n > 0 {
            eprintln!(
                "[abyss-inkling] backend={} | kv={} graph={} | prompt={} tok (cached={}, {:.1} ms, {:.2} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} accept={}/{} ({:.1}%, {:.2} tok/step) | draft={:.1}ms target={:.1}ms finish={:.1}ms | draft_len={}{} T={:.2}",
                engine.backend_name,
                engine.cfg.kv_type.as_str(),
                if engine.target_exec.hip_graph_enabled() { "on" } else { "off" },
                st.prompt_tokens,
                st.cached_tokens,
                st.prefill_ms,
                pp_tps,
                out.tokens.len(),
                st.decode_ms,
                st.tok_per_sec,
                st.steps,
                st.draft_n_accepted,
                st.draft_n,
                st.acceptance_rate() * 100.0,
                st.mean_tokens_per_step(out.tokens.len()),
                st.draft_ms,
                st.target_ms,
                st.finish_ms,
                engine.cfg.draft_len,
                if engine.cfg.adaptive_draft { "(adaptive)" } else { "" },
                engine.cfg.sampling.temperature,
            );
        } else {
            eprintln!(
                "[abyss-inkling] backend={} | kv={} graph={} | prompt={} tok (cached={}, {:.1} ms, {:.2} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} target={:.1}ms | T={:.2}",
                engine.backend_name,
                engine.cfg.kv_type.as_str(),
                if engine.target_exec.hip_graph_enabled() { "on" } else { "off" },
                st.prompt_tokens,
                st.cached_tokens,
                st.prefill_ms,
                pp_tps,
                out.tokens.len(),
                st.decode_ms,
                st.tok_per_sec,
                st.steps,
                st.target_ms,
                engine.cfg.sampling.temperature,
            );
        }
        return;
    }

    if resolved_engine == EngineChoice::FlashNext {
        let mut fn_cfg =
            FlashNextEngineConfig::from_engine_config(&cfg, ple_in_ram, dn_state_is_f16);
        if !draft_model_explicit {
            fn_cfg.draft_model_path = None;
        }
        fn_cfg.draft_len = cli_draft_len;
        fn_cfg.adaptive_draft = cli_adaptive_draft;
        if let Some(k) = cli_top_k {
            fn_cfg.top_k = k;
        }
        if let Some(rp) = cli_repeat_penalty {
            fn_cfg.repeat_penalty = rp;
        }
        if serve_mode {
            fn_cfg.paged_serve_mode = true;
            fn_cfg.max_seqs = cli_max_seqs;
            fn_cfg.kv_pool_gb = cli_kv_pool_gb.unwrap_or(18.0);
        }
        if let Some(ref ppl_path) = ppl_file {
            // In PPL mode, default ctx_size to ppl_ctx (512) if --ctx-size wasn't explicitly set
            // so we don't allocate a huge 262K KV cache for a 512-token PPL evaluation!
            let eval_ctx = ppl_ctx.unwrap_or(if ctx_size_explicit { cfg.ctx_size } else { 512 });
            if !ctx_size_explicit || fn_cfg.ctx_size < eval_ctx {
                fn_cfg.ctx_size = eval_ctx;
            }
            // PPL never uses speculative drafting.
            fn_cfg.draft_model_path = None;
            let mut engine = match FlashNextEngine::from_config(fn_cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error loading FlashNextEngine: {}", err);
                    std::process::exit(1);
                }
            };
            let text = fs::read_to_string(ppl_path).unwrap_or_else(|e| {
                eprintln!("error reading --ppl file '{}': {}", ppl_path.display(), e);
                std::process::exit(1);
            });
            if let Err(err) = engine.eval_perplexity(&text, eval_ctx, ppl_chunks) {
                eprintln!("error computing perplexity: {}", err);
                std::process::exit(1);
            }
            return;
        }

        let mut engine = match FlashNextEngine::from_config(fn_cfg) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error loading FlashNextEngine: {}", err);
                std::process::exit(1);
            }
        };

        if serve_mode {
            let ram_ckpt_bytes = if let Some(gb) = cli_ram_checkpoint_gb {
                (gb * (1024.0 * 1024.0 * 1024.0)) as usize
            } else if cache_ram_explicit {
                cfg.cache_ram_mib.saturating_mul(1024 * 1024)
            } else {
                3 * 1024 * 1024 * 1024
            };
            let sched_cfg = SchedulerConfig {
                max_running_seqs: engine.target_exec.max_slots,
                prefill_chunk_tokens: cli_prefill_chunk,
                kv_config: RadixKvConfig {
                    num_pages: engine.target_exec.num_kv_pages,
                    short_leaf_ttl: Duration::from_secs(cli_cache_idle_ttl_secs),
                    deep_branch_ttl: Duration::from_secs(cli_cache_idle_ttl_secs.saturating_mul(3)),
                    ram_checkpoint_max_bytes: ram_ckpt_bytes,
                    ..RadixKvConfig::default()
                },
                ..SchedulerConfig::default()
            };
            if let Err(e) = run_concurrent_server(engine, &srv_cfg, sched_cfg) {
                eprintln!("server error: {}", e);
                std::process::exit(1);
            }
            return;
        }

        let prompt_ids_path = bench_prompt_ids
            .or_else(|| env::var_os("ABYSS_BENCH_PROMPT_IDS").map(PathBuf::from));
        let prompt_ids = prompt_ids_path.map(|p| match parse_prompt_ids_file(&p) {
            Ok(ids) => ids,
            Err(err) => {
                eprintln!("error loading prompt IDs: {}", err);
                std::process::exit(1);
            }
        });

        let mut req = GenerationRequest::new(&prompt, n_predict);
        if prompt_ids.is_some() {
            req.use_chat_template = false;
            req.stop_on_eos = false;
        } else {
            req.use_chat_template = use_chat_template;
        }

        let out = engine
            .generate_streaming_with_options(
                &req,
                prompt_ids.as_deref(),
                cli_no_draft,
                &mut |_, _| {},
            )
            .expect("generation failed");
        println!("{}", out.text);
        if print_token_ids {
            eprintln!("[tokens] {:?}", out.tokens);
        }
        let st = &out.stats;
        let pp_tps = if st.prefill_ms > 0.0 {
            st.prompt_tokens as f64 / (st.prefill_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "[abyss-flash-next] backend={} | kv={} dn_state={} ple={} | prompt={} tok (cached={}, {:.1} ms, {:.2} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} accept={}/{} ({:.1}%, {:.2} tok/step) | draft={:.1}ms target={:.1}ms finish={:.1}ms | draft_len={}{} T={:.2}",
            engine.backend_name,
            engine.cfg.kv_type.as_str(),
            if engine.cfg.dn_state_is_f16 { "f16" } else { "f32" },
            if engine.cfg.ple_in_ram { "ram" } else { "nvme" },
            st.prompt_tokens,
            st.cached_tokens,
            st.prefill_ms,
            pp_tps,
            out.tokens.len(),
            st.decode_ms,
            st.tok_per_sec,
            st.steps,
            st.draft_n_accepted,
            st.draft_n,
            st.acceptance_rate() * 100.0,
            st.mean_tokens_per_step(out.tokens.len()),
            st.draft_ms,
            st.target_ms,
            st.finish_ms,
            engine.cfg.draft_len,
            if engine.cfg.adaptive_draft { "(adaptive)" } else { "" },
            engine.cfg.sampling.temperature,
        );
        return;
    }

    if resolved_engine == EngineChoice::V2 {
        let mut v2_cfg = Qwen38EngineConfig::from_engine_config(&cfg, tree_temp);
        if let Some(k) = cli_top_k {
            v2_cfg.top_k = k;
        }
        if let Some(rp) = cli_repeat_penalty {
            v2_cfg.repeat_penalty = rp;
        }
        let mut engine = match Qwen38Engine::from_config(v2_cfg) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error loading Qwen38Engine v2: {}", err);
                std::process::exit(1);
            }
        };

        if serve_mode {
            if let Err(e) = run_server_engine(&mut engine, &srv_cfg) {
                eprintln!("server error: {}", e);
                std::process::exit(1);
            }
            return;
        }

        let prompt_ids_path = bench_prompt_ids
            .or_else(|| env::var_os("ABYSS_BENCH_PROMPT_IDS").map(PathBuf::from));
        let prompt_ids = prompt_ids_path.map(|p| match parse_prompt_ids_file(&p) {
            Ok(ids) => ids,
            Err(err) => {
                eprintln!("error loading prompt IDs: {}", err);
                std::process::exit(1);
            }
        });

        let mut req = GenerationRequest::new(&prompt, n_predict);
        if prompt_ids.is_some() {
            req.use_chat_template = false;
            req.stop_on_eos = false;
            engine.cfg.seed = 424242;
        } else {
            req.use_chat_template = use_chat_template;
        }

        let out = engine
            .generate_streaming_with_options(
                &req,
                prompt_ids.as_deref(),
                cli_no_draft,
                &mut |_, _| {},
            )
            .expect("generation failed");
        println!("{}", out.text);
        let st = &out.stats;
        eprintln!(
            "[abyss-v2] backend={} | kv={} | prompt={} tok ({:.1} ms) | gen={} tok ({:.1} ms, {:.2} tok/s) | steps={} accept={}/{} ({:.1}%, {:.2} tok/step) | draft={:.1}ms target={:.1}ms finish={:.1}ms | budget={} T={:.2}",
            engine.backend_name,
            engine.cfg.kv_type.as_str(),
            st.prompt_tokens,
            st.prefill_ms,
            out.tokens.len(),
            st.decode_ms,
            st.tok_per_sec,
            st.steps,
            st.draft_n_accepted,
            st.draft_n,
            st.acceptance_rate() * 100.0,
            st.mean_tokens_per_step(out.tokens.len()),
            st.draft_ms,
            st.target_ms,
            st.finish_ms,
            engine.cfg.tree_budget,
            engine.cfg.sampling.temperature,
        );
        return;
    }

    let mut engine = match AbyssEngine::from_paths(cfg) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("error loading models: {}", err);
            std::process::exit(1);
        }
    };

    if serve_mode {
        if let Err(e) = run_server(&mut engine, &srv_cfg) {
            eprintln!("server error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let mut req = GenerationRequest::new(&prompt, n_predict);
    req.use_chat_template = use_chat_template;
    let out = engine.generate(&req).expect("generation failed");
    println!("{}", out.text);
    eprintln!(
        "[abyss] backend={} | kv={} | prompt={} tok (cached={}, {:.1} ms) | gen={} tok ({:.1} ms, {:.2} tok/s) | accept={}/{} ({:.1}%, {:.2} tok/step) | T={:.2} top_p={:.2} rejection={}",
        engine.device.backend_name,
        engine.cfg.kv_type.as_str(),
        out.prompt_tokens,
        out.cached_tokens,
        out.prefill_ms,
        out.tokens.len(),
        out.decode_ms,
        out.tok_per_sec,
        out.spec_stats.draft_tokens_accepted,
        out.spec_stats.draft_tokens_proposed,
        out.spec_stats.acceptance_rate() * 100.0,
        out.spec_stats.mean_tokens_per_step(),
        engine.cfg.sampling.temperature,
        engine.cfg.sampling.top_p,
        engine.cfg.sampling.use_rejection_sampling,
    );
}

fn run_self_test(mut cfg: EngineConfig) {
    let (tgt_gguf, dft_gguf) = build_synthetic_qwen38_and_dflash2_ggufs();
    cfg.tree_budget = 16;
    let mut engine = AbyssEngine::from_gguf_files(tgt_gguf, Some(dft_gguf), None, cfg)
        .expect("failed to initialize self-test engine");

    let rgb = vec![0.25f32; 64 * 64 * 3];
    let mut req = GenerationRequest::new("t1 t2 t3", 32);
    req.stop_on_eos = false;
    req.image_rgb = Some((&rgb, 64, 64));

    let out = engine.generate(&req).expect("self-test generation failed");
    assert_eq!(out.tokens.len(), 32);
    assert_eq!(out.target_n_past, out.draft_inject_pos as usize);
    assert!(out.spec_stats.acceptance_rate() >= 0.99);

    println!(
        "SELF_TEST_OK backend=\"{}\" device=\"{}\" kv=\"{}\" ctx={} emitted={} steps={} accept_rate={:.1}% tok_per_step={:.2} tok_s={:.1} temp={:.2} top_p={:.2} rejection={}",
        engine.device.backend_name,
        engine.device.device_name,
        engine.cfg.kv_type.as_str(),
        engine.cfg.ctx_size,
        out.tokens.len(),
        out.spec_stats.verification_steps,
        out.spec_stats.acceptance_rate() * 100.0,
        out.spec_stats.mean_tokens_per_step(),
        out.tok_per_sec,
        engine.cfg.sampling.temperature,
        engine.cfg.sampling.top_p,
        engine.cfg.sampling.use_rejection_sampling,
    );
}
