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

const ABYSS_VERSION: &str = env!("CARGO_PKG_VERSION");

fn build_backend_tag() -> &'static str {
    if cfg!(abyss_rocm) {
        "rocm"
    } else {
        "cpu"
    }
}

fn print_version() {
    println!("abyss {} ({})", ABYSS_VERSION, build_backend_tag());
}

fn print_usage() {
    println!(
        "\
abyss {ver} ({backend}) — Zero-dependency Rust + AMD ROCm/HIP LLM inference engine

USAGE:
    abyss --model <path.gguf> [OPTIONS]
    abyss serve [host:port] --model <path.gguf> [OPTIONS]
    abyss run --model <path.gguf> --prompt <text> [OPTIONS]
    abyss self-test

SUBCOMMANDS:
    serve [host:port]           Start the OpenAI-compatible HTTP/SSE server
    run                         Run one-shot generation (default when --serve is omitted)
    self-test                   Run synthetic GPU/CPU self-test (no model weights needed)
    help                        Show this help message
    version                     Print version and build backend

MODEL & ENGINE:
    -m, --model <path>          Primary GGUF file (or shard 1 of N; siblings auto-discovered)
    -md, --draft-model <path>   DFlash2 speculative drafter GGUF (or 'none')
        --mmproj <path>         Vision projector GGUF for Qwen3-VL (or 'none')
        --engine <mode>         auto | qwen4 | inkling | flash-next | v2 | legacy [default: auto]
        --self-test             Same as 'abyss self-test'

SERVER & CONTINUOUS BATCHING:
        --serve [host:port]     Launch OpenAI HTTP/SSE server (/v1/chat/completions, /v1/responses)
        --host <addr>           Bind address [default: 127.0.0.1]
        --port <u16>            TCP port [default: 18080]
    -a, --alias <csv>           Comma-separated model aliases advertised on /v1/models
        --max-seqs <1..8>       Max concurrent active sequences [default: 8]
        --kv-pool-gb <GiB>      GPU paged KV pool budget (auto-sized per engine if omitted)
        --ram-checkpoint-gb <G> Host-RAM recurrent prefix checkpoint budget
        --prefill-chunk <N>     Interleaved prefill chunk tokens (64..=2048) [default: 512]
        --cache-idle-ttl <sec>  Idle TTL for radix leaf eviction [default: 300]

CONTEXT, KV CACHE & MEMORY:
    -ctk, -ctv, --kv-type <t>   Attention KV format: f16 | q8_0 | turbo4 [default: q8_0]
    -c, --ctx-size <tokens>     Maximum context length [default: 262144; 32768 on Qwen4 CLI]
        --cache-ram <MiB>       Host-RAM recurrent checkpoint budget in MiB [default: 32768]
        --checkpoint-every <N>  Recurrent checkpoint interval in tokens [default: 4096]
        --slot-save-path <dir>  Directory for /slots/* state archives
        --dn-state-f16          Store Gated DeltaNet state in FP16 (Flash-Next / Qwen4)
        --ple-in-ram            Prefault Layer-1 PLE table into host RAM (Flash-Next / Qwen4)
        --ple-nvme              Keep Layer-1 PLE table NVMe-lazy on CPU (Qwen4)
        --slabs                 Pack Qwen4 weights into <=4 GiB hipMalloc slabs

SPECULATIVE DECODING (DFLASH2 / MTP):
        --no-draft              Disable speculative drafting (DFlash2 and MTP)
        --draft-len <1..8|auto> Linear chain length or 'auto' confidence truncation [default: 8]
        --adaptive-draft        Enable confidence-adaptive draft length truncation
        --no-adaptive-draft     Disable confidence-adaptive draft length truncation
        --mtp / --no-mtp        Enable or disable native 1-layer MTP drafting (Qwen4)
        --mtp-steps <1..4>      Number of MTP speculative steps (Qwen4) [default: 3]
        --tree-budget <N>       Speculative tree node budget (Qwen3.8-27B) [default: 16]
        --tree-temp <f32>       Tree calibration temperature (Qwen3.8-27B) [default: 1.65]

SAMPLING, PROMPTING & EVALUATION:
    -p, --prompt <text>         One-shot prompt text
    -f, --prompt-file <path>    Load one-shot prompt from a file
        --raw                   Skip chat template formatting
    -n, --n-predict <N>         Maximum tokens to generate [default: 128; 4096 in serve]
        --temp <f32>            Sampling temperature (0.0 = greedy) [default: 1.0]
        --top-p <f32>           Nucleus sampling threshold [default: 0.95]
        --top-k <u32>           Top-k sampling cutoff
        --repeat-penalty <f32>  Repetition penalty multiplier
        --seed <u64>            PRNG seed for sampling and rejection sampling
        --no-rejection          Disable lossless speculative rejection sampling (debug only)
        --reasoning-effort <l>  Reasoning effort (e.g. off/none, low, medium, high, xhigh, max)
        --print-token-ids       Print generated token IDs to stderr
        --bench-prompt-ids <p>  Pre-tokenized prompt IDs file for deterministic benchmarking
        --ppl <file>            Run sliding-window perplexity evaluation
        --ppl-ctx <N>           Context window for --ppl
        --ppl-chunks <N>        Limit number of --ppl chunks (0 = full file)

META:
    -h, --help                  Show this help message
    -V, --version               Print version and build backend

EXAMPLES:
    abyss self-test
    abyss serve 127.0.0.1:8080 -m /path/to/model.gguf --kv-type q8_0 --alias my-model
    abyss -m /path/to/model.gguf -p \"Explain Walsh-Hadamard rotation in 3 bullets.\" -n 256",
        ver = ABYSS_VERSION,
        backend = build_backend_tag(),
    );
}

#[derive(Debug)]
struct ParsedCli {
    cfg: EngineConfig,
    srv_cfg: ServerConfig,
    prompt: String,
    n_predict: usize,
    self_test: bool,
    serve_mode: bool,
    use_chat_template: bool,
    tree_temp: Option<f32>,
    cli_top_k: Option<u32>,
    cli_repeat_penalty: Option<f32>,
    bench_prompt_ids: Option<PathBuf>,
    cli_no_draft: bool,
    draft_model_explicit: bool,
    cli_draft_len: usize,
    cli_adaptive_draft: bool,
    ppl_file: Option<PathBuf>,
    ppl_chunks: usize,
    ppl_ctx: Option<usize>,
    ctx_size_explicit: bool,
    cache_ram_explicit: bool,
    cli_max_seqs: usize,
    cli_kv_pool_gb: Option<f64>,
    cli_ram_checkpoint_gb: Option<f64>,
    cli_prefill_chunk: usize,
    cli_cache_idle_ttl_secs: u64,
    ple_in_ram: bool,
    ple_nvme: bool,
    qwen4_slabs: bool,
    cli_mtp_enabled: Option<bool>,
    cli_mtp_steps: Option<usize>,
    dn_state_is_f16: bool,
    print_token_ids: bool,
    raw_reasoning_effort: Option<String>,
    engine_choice: EngineChoice,
}

#[derive(Debug)]
enum CliAction {
    Help,
    Version,
    Run(Box<ParsedCli>),
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("option '{}' requires a value", flag))
}

fn parse_engine_choice(v: &str) -> Result<EngineChoice, String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(EngineChoice::Auto),
        "legacy" => Ok(EngineChoice::Legacy),
        "v2" | "qwen38" => Ok(EngineChoice::V2),
        "qwen4" | "qwen4moe" => Ok(EngineChoice::Qwen4),
        "flash-next" | "flash_next" | "qwen4exp" => Ok(EngineChoice::FlashNext),
        "inkling" | "inkling2" | "inkling2_loop" | "inkling-2" => Ok(EngineChoice::Inkling),
        other => Err(format!(
            "unknown --engine '{}' (expected auto, qwen4, inkling, flash-next, v2, or legacy)",
            other
        )),
    }
}

fn parse_cli_args(args: &[String]) -> Result<CliAction, String> {
    if args.len() <= 1 {
        return Ok(CliAction::Help);
    }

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
    let mut model_explicit = false;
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
    let mut engine_choice = match env::var("ABYSS_ENGINE") {
        Ok(v) if !v.trim().is_empty() => parse_engine_choice(&v).unwrap_or(EngineChoice::Auto),
        _ => EngineChoice::Auto,
    };

    let mut i = 1usize;
    match args[1].as_str() {
        "help" => return Ok(CliAction::Help),
        "version" => return Ok(CliAction::Version),
        "self-test" => {
            self_test = true;
            i = 2;
        }
        "run" => {
            i = 2;
        }
        "serve" => {
            serve_mode = true;
            i = 2;
            if let Some(next) = args.get(i) {
                if !next.starts_with('-') && next.contains(':') {
                    if let Some((h, p)) = next.split_once(':') {
                        srv_cfg.host = h.to_string();
                        srv_cfg.port = p.parse().map_err(|_| {
                            format!("invalid port in serve address '{}'", next)
                        })?;
                    }
                    i += 1;
                }
            }
        }
        _ => {}
    }

    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => return Ok(CliAction::Help),
            "-V" | "--version" => return Ok(CliAction::Version),
            "--model" | "-m" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.model_path = PathBuf::from(v);
                model_explicit = true;
            }
            "--draft-model" | "-md" => {
                let v = next_arg(args, &mut i, flag)?;
                draft_model_explicit = true;
                cfg.draft_model_path = if v == "none" {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
            }
            "--mmproj" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.mmproj_path = if v == "none" {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
            }
            "--kv-type" | "--kv" | "-ctk" | "-ctv" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.kv_type = KvCacheType::from_str(v)?;
            }
            "--ctx-size" | "-c" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.ctx_size = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                ctx_size_explicit = true;
            }
            "--cache-ram" | "--cache-ram-mib" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.cache_ram_mib = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                cache_ram_explicit = true;
            }
            "--checkpoint-every" | "--checkpoint-min-step" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.checkpoint_every = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
            }
            "--slot-save-path" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.slot_save_path = PathBuf::from(v);
            }
            "--alias" | "-a" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.aliases = v.split(',').map(|s| s.trim().to_string()).collect();
            }
            "--temp" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.sampling.temperature = v
                    .parse()
                    .map_err(|_| format!("invalid float for '{}': '{}'", flag, v))?;
            }
            "--top-p" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.sampling.top_p = v
                    .parse()
                    .map_err(|_| format!("invalid float for '{}': '{}'", flag, v))?;
            }
            "--top-k" => {
                let v = next_arg(args, &mut i, flag)?;
                cli_top_k = Some(
                    v.parse()
                        .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?,
                );
            }
            "--repeat-penalty" => {
                let v = next_arg(args, &mut i, flag)?;
                cli_repeat_penalty = Some(
                    v.parse()
                        .map_err(|_| format!("invalid float for '{}': '{}'", flag, v))?,
                );
            }
            "--seed" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.seed = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
            }
            "--no-rejection" => {
                cfg.sampling.use_rejection_sampling = false;
            }
            "--tree-budget" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.tree_budget = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
            }
            "--tree-temp" => {
                let v = next_arg(args, &mut i, flag)?;
                tree_temp = Some(
                    v.parse()
                        .map_err(|_| format!("invalid float for '{}': '{}'", flag, v))?,
                );
            }
            "--engine" => {
                let v = next_arg(args, &mut i, flag)?;
                engine_choice = parse_engine_choice(v)?;
            }
            "--mtp" => {
                cli_mtp_enabled = Some(true);
            }
            "--no-mtp" => {
                cli_mtp_enabled = Some(false);
            }
            "--mtp-steps" => {
                let v = next_arg(args, &mut i, flag)?;
                let k: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                cli_mtp_steps = Some(k.clamp(1, 4));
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
                let v = next_arg(args, &mut i, flag)?;
                bench_prompt_ids = Some(PathBuf::from(v));
            }
            "--no-draft" => {
                cli_no_draft = true;
            }
            "--draft-len" => {
                let v = next_arg(args, &mut i, flag)?;
                if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("adaptive") {
                    cli_draft_len = 8;
                    cli_adaptive_draft = true;
                } else {
                    let n: usize = v.parse().map_err(|_| {
                        format!("invalid --draft-len '{}' (expected 1..8 or 'auto')", v)
                    })?;
                    cli_draft_len = n.clamp(1, 8);
                }
            }
            "--adaptive-draft" => {
                cli_adaptive_draft = true;
            }
            "--no-adaptive-draft" => {
                cli_adaptive_draft = false;
            }
            "--ppl" => {
                let v = next_arg(args, &mut i, flag)?;
                ppl_file = Some(PathBuf::from(v));
            }
            "--ppl-chunks" => {
                let v = next_arg(args, &mut i, flag)?;
                ppl_chunks = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
            }
            "--ppl-ctx" => {
                let v = next_arg(args, &mut i, flag)?;
                ppl_ctx = Some(
                    v.parse()
                        .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?,
                );
            }
            "--n-predict" | "--max-tokens" | "-n" => {
                let v = next_arg(args, &mut i, flag)?;
                n_predict = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                n_predict_explicit = true;
                srv_cfg.default_n_predict = n_predict;
            }
            "--reasoning-effort" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.reasoning_effort = ReasoningEffort::from_str(v);
                raw_reasoning_effort = Some(v.to_string());
            }
            "--prompt" | "-p" => {
                let v = next_arg(args, &mut i, flag)?;
                prompt = v.to_string();
            }
            "--prompt-file" | "-f" => {
                let v = next_arg(args, &mut i, flag)?;
                prompt = fs::read_to_string(v)
                    .map_err(|e| format!("failed to read --prompt-file '{}': {}", v, e))?;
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
                            srv_cfg.port = p.parse().map_err(|_| {
                                format!("invalid port in --serve address '{}'", next)
                            })?;
                        }
                    }
                }
            }
            "--host" => {
                let v = next_arg(args, &mut i, flag)?;
                srv_cfg.host = v.to_string();
            }
            "--port" => {
                let v = next_arg(args, &mut i, flag)?;
                srv_cfg.port = v
                    .parse()
                    .map_err(|_| format!("invalid port for '{}': '{}'", flag, v))?;
            }
            "--max-seqs" => {
                let v = next_arg(args, &mut i, flag)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                cli_max_seqs = n.clamp(1, 8);
            }
            "--kv-pool-gb" => {
                let v = next_arg(args, &mut i, flag)?;
                let gb: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid number for '{}': '{}'", flag, v))?;
                cli_kv_pool_gb = Some(gb.max(1.0));
            }
            "--ram-checkpoint-gb" => {
                let v = next_arg(args, &mut i, flag)?;
                let gb: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid number for '{}': '{}'", flag, v))?;
                cli_ram_checkpoint_gb = Some(gb.max(0.0));
            }
            "--prefill-chunk" => {
                let v = next_arg(args, &mut i, flag)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                cli_prefill_chunk = n.clamp(64, 2048);
            }
            "--cache-idle-ttl" => {
                let v = next_arg(args, &mut i, flag)?;
                let secs: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for '{}': '{}'", flag, v))?;
                cli_cache_idle_ttl_secs = secs.max(5);
            }
            other => {
                return Err(format!("unknown argument '{}'", other));
            }
        }
        i += 1;
    }

    if serve_mode && !n_predict_explicit {
        srv_cfg.default_n_predict = 4096;
    }

    if !self_test && !model_explicit && cfg.model_path.as_os_str().is_empty() {
        return Err("missing required option '--model <path>'".to_string());
    }

    Ok(CliAction::Run(Box::new(ParsedCli {
        cfg,
        srv_cfg,
        prompt,
        n_predict,
        self_test,
        serve_mode,
        use_chat_template,
        tree_temp,
        cli_top_k,
        cli_repeat_penalty,
        bench_prompt_ids,
        cli_no_draft,
        draft_model_explicit,
        cli_draft_len,
        cli_adaptive_draft,
        ppl_file,
        ppl_chunks,
        ppl_ctx,
        ctx_size_explicit,
        cache_ram_explicit,
        cli_max_seqs,
        cli_kv_pool_gb,
        cli_ram_checkpoint_gb,
        cli_prefill_chunk,
        cli_cache_idle_ttl_secs,
        ple_in_ram,
        ple_nvme,
        qwen4_slabs,
        cli_mtp_enabled,
        cli_mtp_steps,
        dn_state_is_f16,
        print_token_ids,
        raw_reasoning_effort,
        engine_choice,
    })))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let parsed = match parse_cli_args(&args) {
        Ok(CliAction::Help) => {
            print_usage();
            return;
        }
        Ok(CliAction::Version) => {
            print_version();
            return;
        }
        Ok(CliAction::Run(p)) => *p,
        Err(msg) => {
            eprintln!("error: {}", msg);
            eprintln!("Run 'abyss --help' for usage.");
            std::process::exit(2);
        }
    };

    let ParsedCli {
        cfg,
        srv_cfg,
        prompt,
        n_predict,
        self_test,
        serve_mode,
        use_chat_template,
        tree_temp,
        cli_top_k,
        cli_repeat_penalty,
        bench_prompt_ids,
        cli_no_draft,
        draft_model_explicit,
        cli_draft_len,
        cli_adaptive_draft,
        ppl_file,
        ppl_chunks,
        ppl_ctx,
        ctx_size_explicit,
        cache_ram_explicit,
        cli_max_seqs,
        cli_kv_pool_gb,
        cli_ram_checkpoint_gb,
        cli_prefill_chunk,
        cli_cache_idle_ttl_secs,
        ple_in_ram,
        ple_nvme,
        qwen4_slabs,
        cli_mtp_enabled,
        cli_mtp_steps,
        dn_state_is_f16,
        print_token_ids,
        raw_reasoning_effort,
        engine_choice,
    } = parsed;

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

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_cli_help_and_version() {
        assert!(matches!(parse_cli_args(&argv(&["abyss"])), Ok(CliAction::Help)));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "--help"])),
            Ok(CliAction::Help)
        ));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "-h"])),
            Ok(CliAction::Help)
        ));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "help"])),
            Ok(CliAction::Help)
        ));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "serve", "--help"])),
            Ok(CliAction::Help)
        ));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "--version"])),
            Ok(CliAction::Version)
        ));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "-V"])),
            Ok(CliAction::Version)
        ));
        assert!(matches!(
            parse_cli_args(&argv(&["abyss", "version"])),
            Ok(CliAction::Version)
        ));
    }

    #[test]
    fn test_cli_self_test_and_subcommands() {
        let CliAction::Run(p) = parse_cli_args(&argv(&["abyss", "self-test"])).unwrap() else {
            panic!("expected Run");
        };
        assert!(p.self_test);

        let CliAction::Run(p) = parse_cli_args(&argv(&[
            "abyss",
            "serve",
            "0.0.0.0:9090",
            "-m",
            "model.gguf",
            "--kv-type",
            "turbo4",
            "--max-seqs",
            "4",
            "--kv-pool-gb",
            "16",
            "--engine",
            "qwen4",
            "--mtp-steps",
            "4",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert!(p.serve_mode);
        assert_eq!(p.srv_cfg.host, "0.0.0.0");
        assert_eq!(p.srv_cfg.port, 9090);
        assert_eq!(p.srv_cfg.default_n_predict, 4096);
        assert_eq!(p.cfg.model_path, PathBuf::from("model.gguf"));
        assert_eq!(p.cfg.kv_type, KvCacheType::TurboQuant4);
        assert_eq!(p.cli_max_seqs, 4);
        assert_eq!(p.cli_kv_pool_gb, Some(16.0));
        assert_eq!(p.engine_choice, EngineChoice::Qwen4);
        assert_eq!(p.cli_mtp_steps, Some(4));
    }

    #[test]
    fn test_cli_rejects_unknown_flags_and_missing_values() {
        let err = parse_cli_args(&argv(&["abyss", "--bogus-flag"])).unwrap_err();
        assert!(err.contains("unknown argument '--bogus-flag'"));

        let err = parse_cli_args(&argv(&["abyss", "--model"])).unwrap_err();
        assert!(err.contains("requires a value"));

        let err = parse_cli_args(&argv(&["abyss", "--serve"])).unwrap_err();
        assert!(err.contains("missing required option '--model"));

        let err = parse_cli_args(&argv(&["abyss", "-m", "a.gguf", "--engine", "nope"])).unwrap_err();
        assert!(err.contains("unknown --engine"));

        let err = parse_cli_args(&argv(&["abyss", "-m", "a.gguf", "--kv-type", "int2"])).unwrap_err();
        assert!(err.contains("Unsupported") || !err.is_empty());
    }
}
