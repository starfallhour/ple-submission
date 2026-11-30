# Herta Plan-Verify-Telemetry — PLE submission

Submission for the Kaggle **Google – Agent Harness on Physical-Engineering's Last
Exam** hackathon.

The repository root *is* the submission entry: `submission.yaml`, `serve.py`,
`harness.py`, `taskbridge.py`, `requirements.txt`, `LICENSE` and the
`artifacts/` directory sit where the evaluation server expects them, because it
reads `submission.yaml` at the root of the build context.

## What it does

`serve.py` starts a WebSocket server on `0.0.0.0:$PORT`. The evaluator sends a
`task` frame; the harness answers with `exec`, `read_file`, `write_file`,
`usage`, `log` and `done` frames over the official Apache-2.0 protocol layer
(`taskbridge.py`, unmodified).

The harness runs a four-phase loop:

1. **Plan** — inspect the workspace read-only (`bash` starts in the task's
   `workdir`), locate the exact deliverables and acceptance criteria. Uses the
   first `PLE_PLAN_SHARE` of the budget.
2. **Work** — a tool-calling loop does the engineering work. Only in-container
   function tools (`bash`, `read_file`, `write_file`); no provider-hosted search
   or code execution.
3. **Verify** — an independent pass decomposes the task into a numbered
   acceptance-check list (paths, required elements, numeric values, hard
   constraints), opens each deliverable, and judges every check PASS/FAIL,
   recomputing numbers from source files instead of trusting the worker's own
   summary. Read-only tools: a reviewer that can edit files will quietly repair
   what it is supposed to report.
4. **Fix** — up to `PLE_MAX_FIX_ROUNDS` correction rounds, then `done`.

### Why verification is the centre

The benchmark's published failure analysis (PLE, arXiv:2610.30537, CC BY 4.0)
reports that of the 23.2% of runs that score zero, **70.4% delivered files the
grader rejected**, 25.3% produced nothing gradable, and only **4.3%** ran out of
time or crashed. The expensive failure is therefore "finished the file, got it
wrong", not "ran out of time". That is why the verify phase is itemised and
strict, and why budget control — real, but secondary — is not the centre of the
design.

## Configuration

| key | default | meaning |
|---|---|---|
| `MODEL_NAME` | (set by evaluator) | model id |
| `REASONING_EFFORT` | per family | `max` for claude/glm/gpt-6/deepseek-v4, else `high` |
| `PLE_PLAN_SHARE` | `0.1` | share of remaining budget reserved for planning |
| `PLE_CHECK_SHARE` | `0.25` | work runs until this much budget remains |
| `PLE_MIN_STEP_SEC` | `120` | floor for starting another step |
| `PLE_MAX_FIX_ROUNDS` | `2` | repair rounds after a failed review |
| `MAX_OUTPUT_TOKENS` | `32000` | per model call |
| `WRAP_UP_SEC` | `240` | reserved window so `done` always lands |

Effort is selected from the model family name only — never from task content.

## Reproducing the verification

The harness has no dependency on the competition data, so its protocol
behaviour can be checked without the gated dev set:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# protocol round trip (exec / read_file / write_file / usage / log / done)
python scripts/smoke_protocol.py

# control flow with a local stub model: plan -> work -> verify -> done
python scripts/test_harness_offline.py

# the fix path: fail the first review, expect fix_1 then verify_2
python scripts/test_harness_offline.py --fix
```

With the official competition kit, the full entry can be exercised end to end:

```bash
uv run python -m kit check <this directory>
```

Observed with the official kit at development time, with only `model_api`
changed between runs:

| model family | smoke | requests | in / out tokens | cancel |
|---|---|---|---|---|
| Anthropic (`claude-opus-4-5`) | PASS 65 s | 5 | 5,221 / 763 | PASS ≤10 s |
| OpenAI OSS (`gpt-oss-120b`) | PASS 108 s | 7 | 3,982 / 738 | PASS ≤10 s |
| Qwen (`qwen3.8-27b`) | PASS 193 s | 3 | 4,511 / 902 | PASS ≤10 s |

These are protocol and robustness runs, not scored dev tasks.

## Fair play

The harness never reads task ids, instruction text, grader files, or its own
`artifacts/` at runtime, and never branches on which task is running. Only
in-container function tools are used. All external traffic goes through the
evaluator's egress proxy.

`artifacts/` is produced by the dev run of the declared local model; the
submitted `model_api` is `google-cloud/claude-opus-5-5`.

## License

Apache-2.0. `taskbridge.py` is the official protocol layer from
`google-research/ple` (Apache-2.0).