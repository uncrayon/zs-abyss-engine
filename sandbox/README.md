# Sandbox

This directory is reserved for experimental kernel prototypes, standalone microbenchmarks, and scratch validation harnesses that live outside the production inference engines (`src/qwen4_engine/`, `src/inkling_engine/`, `src/flash_next_engine/`, `src/qwen38_engine/`) and core benchmark suites (`scripts/`).

Guidelines for sandbox experiments:

- Keep generated artifacts, temporary model shards, and profiling dumps outside git (use `/tmp/` or paths covered by `.gitignore`).
- Do not commit local user paths, hostnames, or credentials.
- Promote validated optimizations into the corresponding engine module and HIP translation unit with unit tests and bit-exact parity checks.
