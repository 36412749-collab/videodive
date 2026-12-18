# Security Policy

VideoDive injects real Windows mouse and keyboard input and can capture your desktop screen. Please observe the following safeguards:

## Built-in Protections
- **Live by default (optional dry-run):** `videodive-mcp` runs in live computer-use mode by default so host agents can control the desktop immediately (relying on your MCP client's tool approval). Pass `--dry-run` or `VIDEODIVE_DRY_RUN=1` for read-only preview. Direct CLI (`videodive --task`) remains dry-run unless `--live` is passed.
- **Loopback-only HTTP:** `--http` defaults to `127.0.0.1` and refuses to bind to non-loopback addresses without `--token` / `VIDEODIVE_MCP_TOKEN`.
- **Mouse-move kill switch:** During live execution, moving your physical mouse beyond `--abort-px` (default 35 px) immediately aborts the remaining batch.
- **Optional risky-action blocking:** Start with `--guard-risky` (or `VIDEODIVE_GUARD_RISKY=1`) to block `delete` / `del`, `alt+f4`, and `type` followed by `enter` unless the caller passes `allow_risky: true`.
- **Stale-frame guard:** Live pointer actions are skipped if the screen changed significantly since capture.
- **Log redaction:** Typed text is logged as `type (N chars)` rather than plaintext.

## Best Practices
- Store API keys in `.env` (git-ignored) or environment variables—never paste keys into visible terminal windows while capturing frames.
- Avoid running live desktop control unattended over sensitive accounts, banking apps, or credential managers.
- Note that lightweight LLM models do not reliably obey prompt-only safety refusals; enable `--guard-risky` and keep human oversight when delegating risky tasks.

## Reporting a Vulnerability
Please open a private security advisory on GitHub or contact the maintainer listed in `README.md`.
