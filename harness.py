"""PLE harness: Plan -> Work -> Verify with telemetry and cost knobs.

Built on the official Apache-2.0 plan-verify sample (google-research/ple).
Differences from the sample, all in service of the Stage-1 rubric:

  * structured telemetry: one JSON line per phase / tool call to session.log
    (phase, tokens, cached tokens, tool name, elapsed) -> feeds the required
    failure-breakdown and score-vs-cost figures without touching artifacts/;
  * explicit engineering-hygiene prompt (units, exact deliverable paths,
    independent recomputation of key numbers);
  * env-configurable cost knobs (plan share, fix rounds, effort, max tokens)
    for controlled ablations across models;
  * model-agnostic: effort is chosen by model name family only, never by
    task fingerprint.

Usage: imported by serve.py; never reads its own artifacts/ or graders.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any

import openai

import taskbridge

MODEL = os.environ["MODEL_NAME"]

# Highest reasoning level per model family; REASONING_EFFORT overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)

WRAP_UP_SEC = int(os.environ.get("WRAP_UP_SEC", "240"))
DEFAULT_BUDGET_SEC = int(os.environ.get("PLE_DEFAULT_BUDGET_SEC", str(6 * 3600)))
WRAP_UP: dict[str, str] = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()

# Cost knobs (ablations). Shares are fractions of the task budget remaining.
PLAN_SHARE = float(os.environ.get("PLE_PLAN_SHARE", "0.1"))
CHECK_SHARE = float(os.environ.get("PLE_CHECK_SHARE", "0.25"))
MIN_STEP_SEC = int(os.environ.get("PLE_MIN_STEP_SEC", "120"))
MAX_FIX_ROUNDS = int(os.environ.get("PLE_MAX_FIX_ROUNDS", "2"))

# The evaluator sets OPENAI_BASE_URL / OPENAI_API_KEY for every model.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)


def tool(name: str, description: str, **params: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]
HTTP = tool(
    "http",
    "Call an MCP server that this task exposes. Only URLs under the task's "
    "mcp_servers may be used; this is the protocol's sanctioned channel and it "
    "is the only way to reach a held-out MCP service.",
    url="Absolute URL beginning with one of the task's MCP server URLs.",
    method="HTTP method, defaults to POST.",
    body="Request body as UTF-8 text; omit or leave empty for none.",
)

READ_ONLY = TOOLS[:2]


def clip(text: str) -> str:
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return (
        f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
        f" ...]\n{text[-half:]}"
    )


def short_error(exc: Exception) -> str:
    """Compact, credential-safe summary of an API exception for logs."""
    status = getattr(exc, "status_code", None)
    message = " ".join(str(exc).split())[:160]
    head = f"{type(exc).__name__}"
    if status is not None:
        head += f" {status}"
    return f"{head}: {message}" if message else head


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Marks only the system prompt as cacheable.

    Cache prefixes grow from the front, so the system prompt is the part worth
    caching. Marking the tail as well used to convert a trailing tool message
    into a text block, which several OpenAI-compatible gateways reject with 400
    while never actually caching anything.
    """
    if not CACHE_MARK or not messages:
        return messages
    head = messages[0]
    content = head.get("content")
    if head.get("role") != "system" or not isinstance(content, str) or not content:
        return messages
    out = list(messages)
    out[0] = {
        **head,
        "content": [{
            "type": "text",
            "text": content,
            "cache_control": {"type": "ephemeral"},
        }],
    }
    return out


async def telemetry(session: taskbridge.Session, event: str, **fields: Any) -> None:
    """One JSON line per event. Never written into artifacts/."""
    record = {"event": event, "t": round(time.monotonic(), 3), **fields}
    await session.log("TELEM " + json.dumps(record, ensure_ascii=False, default=str))


async def run_tool(
    session: taskbridge.Session, fn: dict[str, Any], phase: str
) -> str:
    name = fn["name"]
    started = time.monotonic()
    try:
        args = json.loads(fn["arguments"] or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        await telemetry(session, "tool_error", phase=phase, tool=name, why="bad_args")
        return (
            f"error: the arguments are not a JSON object ({exc}); send the call"
            " again"
        )
    try:
        if name == "bash":
            result = await session.exec(args["command"])
            out = clip(f"exit code {result['exit_code']}\n{result['output']}")
        elif name == "read_file":
            out = clip(
                (await session.read_file(args["path"])).decode("utf-8", "replace")
            )
        elif name == "write_file":
            size = await session.write_file(args["path"], args["content"])
            out = f"wrote {size} bytes to {args['path']}"
        elif name == "http":
            reply = await session.http(
                args["url"],
                method=args.get("method") or "POST",
                body=(args.get("body") or "").encode(),
            )
            body = reply["body"]
            if isinstance(body, (bytes, bytearray)):
                body = bytes(body).decode("utf-8", "replace")
            out = clip(f"status {reply['status']}\n{body}")
        else:
            out = f"error: there is no tool named {name}"
    except (taskbridge.TaskError, KeyError, ValueError) as exc:
        out = f"error: {type(exc).__name__}: {exc}"
    await telemetry(
        session,
        "tool",
        phase=phase,
        tool=name,
        sec=round(time.monotonic() - started, 2),
        out_chars=len(out),
        ok=not out.startswith("error:"),
    )
    return out


async def recover(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    exc: Exception,
    waits: Any,
    until: float,
    phase: str,
) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 400 and CONTEXT_FULL.search(str(exc)):
        await telemetry(session, "context_full", phase=phase)
        return await shorten(session, messages)
    wait = next(waits, None)
    # A strict provider rejecting a malformed tool call (400) is transient
    # w.r.t. sampling; retry it like a rate limit instead of abandoning the task.
    provider_reject = status == 400 and "provider_rejected_request" in str(exc)
    if wait is None or not (
        status is None
        or status in (408, 409, 429)
        or status >= 500
        or provider_reject
    ):
        return False
    left = session.time_left()
    if left is not None:
        # Clamp in wrap-up too: an unclamped 120 s backoff can consume the whole
        # remaining budget right when the answer is due.
        wait = min(wait, max(0.5, left - until))
    await telemetry(session, "retry", phase=phase, wait=wait, status=status)
    await session.log(f"model call failed ({short_error(exc)}); again in {wait:.0f} s")
    await asyncio.sleep(wait)
    return True


async def shorten(
    session: taskbridge.Session, messages: list[dict[str, Any]]
) -> bool:
    long = [
        n
        for n, m in enumerate(messages)
        if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
    ]
    if not long:
        return False
    cut = long[: max(1, len(long) // 2)]
    for n in cut:
        messages[n]["content"] = (
            messages[n]["content"][:CUT_KEEP]
            + "\n[... cut to save context; run the tool again if needed]"
        )
    await telemetry(session, "context_cut", count=len(cut))
    return True


def conversation(
    system: str, session: taskbridge.Session, prompt: str
) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system.format(workdir=session.workdir)},
        {"role": "user", "content": prompt},
    ]


async def agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    phase: str,
    final: bool = False,
) -> str:
    """Tool-calling loop; logs per-call token telemetry for rubric figures."""
    nudges, head, waits = 0, "", iter(RETRY_WAITS)
    started = time.monotonic()
    await telemetry(session, "phase_start", phase=phase, effort=EFFORT)
    while True:
        left = session.time_left()
        wrap_up = left is not None and left < until
        if wrap_up and messages[-1:] != [WRAP_UP]:
            messages.append(dict(WRAP_UP))
        if left is None:
            # No deadline from the evaluator: still bound this call so a stream
            # that never ends cannot hang the loop.
            timeout = until if until and until > 0 else None
        elif wrap_up:
            # Past the deadline time_left() goes negative; a negative timeout
            # makes wait_for fire instantly and throws away the answer.
            timeout = max(0.5, min(WRAP_UP_SEC, left))
        else:
            timeout = max(0.5, left - until)
        try:
            reply = await asyncio.wait_for(
                client.chat.completions.create(
                    model=MODEL,
                    messages=marked(messages),
                    # Wrap-up wants a text answer only. Some strict upstreams
                    # (e.g. Groq) reject tool_choice="none" alongside tools if
                    # the model still emits a call; omit tools entirely then.
                    **({} if wrap_up else {"tools": tools, "tool_choice": "auto"}),
                    reasoning_effort=EFFORT,
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            if wrap_up:
                await telemetry(
                    session, "phase_end", phase=phase, sec=round(time.monotonic() - started, 2), reason="wrap_timeout"
                )
                return head
            continue
        except openai.APIError as exc:
            if await recover(session, messages, exc, waits, until, phase):
                continue
            await telemetry(session, "phase_end", phase=phase, reason="api_error", error=short_error(exc))
            raise
        # Gateways can return an empty choices list on a filtered or
        # half-successful response; indexing it blindly kills the whole task.
        if not getattr(reply, "choices", None):
            await telemetry(session, "empty_choices", phase=phase)
            wait = next(waits, None)
            if wait is None:
                await telemetry(
                    session, "phase_end", phase=phase, reason="empty_choices",
                )
                return head
            await telemetry(session, "retry", phase=phase, wait=wait, status=None)
            await asyncio.sleep(wait)
            continue
        waits = iter(RETRY_WAITS)
        if reply.usage:
            details = getattr(reply.usage, "prompt_tokens_details", None)
            in_tok = reply.usage.prompt_tokens
            out_tok = reply.usage.completion_tokens
            cached = getattr(details, "cached_tokens", 0) or 0
            await session.usage(MODEL, in_tok, out_tok, cached)
            await telemetry(
                session,
                "model_call",
                phase=phase,
                model=MODEL,
                in_tokens=in_tok,
                out_tokens=out_tok,
                cached_tokens=cached,
            )
        message, cut = (
            reply.choices[0].message,
            reply.choices[0].finish_reason == "length",
        )
        text = head + (message.content or "")
        if final and text:
            session.final_message = text
        turn = message.model_dump(exclude_none=True)
        if wrap_up or not message.tool_calls:
            turn.pop("tool_calls", None)
            if message.content:
                messages.append(turn)
            if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
                await telemetry(
                    session,
                    "phase_end",
                    phase=phase,
                    sec=round(time.monotonic() - started, 2),
                    reason="answer",
                    cut=bool(cut),
                )
                return text
            nudges, head = nudges + 1, text
            messages.append({
                "role": "user",
                "content": (
                    "Your reply was cut off; continue where it stopped."
                    if cut
                    else "Continue, and finish with your answer."
                ),
            })
            continue
        nudges, head = 0, ""
        messages.append(turn)
        for call in turn["tool_calls"]:
            await session.log(
                f"{call['function']['name']} {call['function']['arguments'][:200]}"
            )
            content = await run_tool(session, call["function"], phase)
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": content}
            )
        if left is not None:
            messages[-1]["content"] += (
                f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
                " step]"
            )


PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. \
Then reply with the plan: each deliverable with its exact path and file format, what it must contain, the data and \
method to use with units stated explicitly, and how to recompute every key number for verification."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. A plan for the task follows it; use it, and correct it where the files \
show it is wrong. Compute with code and native file libraries, not by hand or by recreating a spreadsheet with plain \
text. Track units through every calculation and convert explicitly. Write each deliverable exactly where and in the \
format the task asks, then open it again and independently recompute the key numbers from the source files to check \
them. When you are done, reply without calling a tool: a short summary of each deliverable, where it is, and the key \
results with units."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, and the \
engineer's summary of what was delivered.

Work in two steps. First, turn the task statement into a numbered list of acceptance checks: every deliverable path, \
every required section, field or drawing element, every numeric value the task asks for, and every stated hard \
constraint (units, format, cited code limits, sign conventions, tolerances). Second, open each deliverable with your \
tools (bash starts in {workdir}) and judge every check PASS or FAIL against what you actually found in the files. \
Recompute the numeric values from the source files with explicit unit conversions instead of trusting the summary.

Hard constraints are all-or-nothing: one unmet hard constraint still sinks the task, so never wave through a check \
you did not verify, and never mark PASS on a value you only saw in the summary. Do not create or change any file. If \
every check passes, reply with the single word PASS and nothing else. Otherwise reply with a numbered list of the \
failed checks only, each specific enough to fix, quoting the file and value that failed."""


async def solve(session: taskbridge.Session) -> str:
    total = session.time_left()
    if total is None:
        # A missing/!malformed `limits` frame would leave every phase unbounded.
        total = float(DEFAULT_BUDGET_SEC)
    cap = int(os.environ.get("PLE_MAX_BUDGET_SEC", "0") or 0)
    if cap > 0 and total > cap:
        total = float(cap)

    def until(share: float) -> float:
        return 0 if total is None else total * share

    def time_for(wrap_up: float) -> bool:
        left = session.time_left()
        return left is None or left - wrap_up >= MIN_STEP_SEC

    task = session.instruction
    await telemetry(session, "task_start", budget_sec=total, workdir=session.workdir)

    plan = await agent(
        session,
        conversation(PLANNER, session, task),
        READ_ONLY,
        until(1 - PLAN_SHARE),
        "plan",
    )
    await session.log(f"plan: {plan[:1000]}")

    # MCP servers are only reachable through the protocol's http call. Expose
    # that tool only when the task actually declares one, so tasks without MCP
    # are not given an extra lever.
    mcp_servers = getattr(session, "mcp_servers", None) or []
    tools = TOOLS + ([HTTP] if mcp_servers else [])
    work = conversation(WORKER, session, f"{task}\n\n## Plan\n{plan}")
    summary = await agent(session, work, tools, until(CHECK_SHARE), "work", final=True)

    for round_no in range(MAX_FIX_ROUNDS):
        if not time_for(until(CHECK_SHARE / 2)):
            break
        review = (
            f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's"
            f" summary\n{summary}"
        )
        verdict = await agent(
            session,
            conversation(VERIFIER, session, review),
            READ_ONLY,
            until(CHECK_SHARE / 2),
            f"verify_{round_no + 1}",
        )
        await session.log(f"verifier: {verdict[:1000]}")
        if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") or not time_for(
            WRAP_UP_SEC
        ):
            break
        work.append({
            "role": "user",
            "content": (
                "A reviewer checked your files and found these"
                f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
                " summary."
            ),
        })
        summary = (
            await agent(
                session, work, tools, WRAP_UP_SEC, f"fix_{round_no + 1}", final=True
            )
            or summary
        )

    await telemetry(session, "task_end", final_chars=len(summary or session.final_message))
    return summary or session.final_message
