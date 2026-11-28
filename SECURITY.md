# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the latest release series:

| Version | Supported |
| --- | --- |
| `0.1.x` / `main` | Yes |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately using [GitHub Security Advisories](https://github.com/uncrayon/zs-abyss-engine/security/advisories/new) for this repository.

Please include as much of the following information as possible:

- Affected component (e.g., GGUF parser, safetensors reader, OpenAI HTTP/SSE server, tokenizer, HIP FFI / device memory handling)
- Steps to reproduce or a minimal proof-of-concept input
- Observed impact (crash, out-of-bounds read/write, denial of service, information disclosure, etc.)
- Environment details (OS, Rust version, ROCm version, GPU architecture)

We aim to acknowledge reports within **72 hours** and provide an assessment or remediation timeline as soon as possible.

## Security Scope & Operational Guidance

- **Local-First HTTP Server:** `abyss --serve` is designed for local or trusted-network inference and should bind to `127.0.0.1` unless placed behind an authenticating reverse proxy with TLS.
- **Untrusted Model Files:** GGUF and safetensors headers undergo structural bounds validation before mmap/upload, but loading untrusted multi-gigabyte model files on shared systems should still be treated with standard host isolation.
- **Zero External Crates:** Because `abyss` has zero third-party Rust dependencies, its supply-chain surface is limited to the Rust standard library, the local ROCm/HIP runtime (`libamdhip64`), and `libstdc++`.
