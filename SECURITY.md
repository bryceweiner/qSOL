# Security Policy

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities (especially consensus verification bypasses, remote memory safety issues in `qsol` / `qsol-relay`, or RPC auth flaws).

Instead, report vulnerabilities privately using **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab).

Please include:
- Affected component (`qsol-consensus`, `qsol-svm`, `qsol-relay`, `qsol-api`, `qsol-llm`, etc.)
- Commit SHA or version
- Minimal reproduction steps or proof of concept
- Impact assessment

## Scope & Design Notes

- `qsol` is designed to run with **zero signing keys** in the node process.
- By default, systemd templates bind RPC, WebSocket, and HTTP endpoints to `127.0.0.1`. Place a TLS-terminating reverse proxy and authentication in front of any externally exposed endpoint.
- Always keep `require_mountpoint = true` when storing SQLite WAL data on a dedicated volume.
