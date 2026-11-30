# Herta plan-verify-telemetry — PLE submission

Submission repository for the Kaggle **Google - Agent Harness on
Physical-Engineering's Last Exam** hackathon.

The root of this repository *is* the submission entry: `submission.yaml`,
`serve.py`, `harness.py`, `taskbridge.py`, `requirements.txt`, `LICENSE` and the
committed `artifacts/` directory sit where the evaluation server expects them.

## What it does

`serve.py` starts a WebSocket server on `0.0.0.0:$PORT`. The evaluator sends a
`task` frame; the harness answers with `exec`, `read_file`, `write_file`,
`usage`, `log` and `done` frames over the official Apache-2.0 protocol layer.

The harness runs a four-phase loop:

1. **Plan** — inspect the workspace read-only, locate the exact deliverables and
   acceptance criteria.
2. **Work** — a tool-calling loop performs the engineering work.
3. **Verify** — an independent pass reopens every deliverable with the tools and
   recomputes the key numbers.
4. **Fix** — up to `PLE_MAX_FIX_ROUNDS` correction rounds when the reviewer
   finds gaps.

Per-phase time is a share of the remaining budget, with a policy floor and a
wrap-up window so a `done` frame always lands before the deadline.

## Model

`model_api: google-cloud/claude-opus-5-5`. Only in-container function tools are
used — no provider-hosted search or code execution.

## Provenance

Built on the official Apache-2.0 `plan-verify` sample
(`google-research/ple`); `taskbridge.py` is the official protocol layer
unmodified. Nothing in the harness reads task ids, instruction text, grader
files or its own `artifacts/` at runtime.

Development history, design notes and decision records live in the companion
workspace project, not here.