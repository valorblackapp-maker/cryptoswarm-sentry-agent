"""Before/after Sentry Agent Tracing demo for the DEV x Sentry Agent Tracing Challenge.

Runs entirely on built-in sample tasks with mocked model and tool responses.
No API keys, network access or private data are needed. If SENTRY_DSN is set,
the traces are also sent to your Sentry project.
"""
import json
import time
import urllib.error

import sentry_tracing

# Generic tool descriptions for the demo only.
TOOLS_DEF = [
    {"name": "load_sample_task", "description": "Load a sample task"},
    {"name": "read_sample_source", "description": "Read sample source for a task"},
    {"name": "prepare_sample_input", "description": "Prepare the sample input for review"},
]

# Placeholder instruction. The real agent instructions are not part of this demo.
SYSTEM_PROMPT = "You are a demo assistant. Review the sample task and reply with a short JSON verdict."

SAMPLE_TASKS = [
    {
        "id": "sample-001",
        "title": "Review a sample code change",
        "body": "Sample change: update a greeting message and add a small helper function.",
    },
    {
        "id": "sample-002",
        "title": "Summarize a sample pull request",
        "body": "Sample pull request: fix a typo in the documentation and add one test.",
    },
]


def mock_model_call(model: str, prompt: str, latency: float, prompt_tokens: int, completion_tokens: int):
    """Stand-in for a real model call. Returns a fixed sample answer and sample usage."""
    time.sleep(latency)
    return {
        "id": "sample-response",
        "model": model,
        "content": json.dumps({"verdict": "sample", "summary": "Sample review completed."}),
        "finish_reason": "stop",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def run_before(task):
    agent = "CryptoSwarm Demo Agent v1 (Before Fix)"
    conv = "conv_cryptoswarm_demo_before_v1"
    t0 = time.time()
    with sentry_tracing.trace_agent_run(agent, conv, {"cryptoswarm.stage": "before_fix", "cryptoswarm.task": task["id"]}):
        with sentry_tracing.trace_tool("load_sample_task", agent, conv, {"task": task["id"]}) as sp:
            sp.set_attribute("gen_ai.tool.call.result", json.dumps({"loaded": True}))

        # Simulated broken tool call: the sample source path does not exist (HTTP 404).
        try:
            with sentry_tracing.trace_tool("read_sample_source", agent, conv, {"task": task["id"], "path": "samples/missing.txt"}):
                raise urllib.error.HTTPError("https://example.invalid/samples/missing.txt", 404, "Not Found", None, None)
        except urllib.error.HTTPError as e:
            print(f"  [Before Fix] Captured broken tool call: HTTP {e.code}")

        prompt = f"Task: {task['title']}\n{task['body']}\n(Sample input, unprepared.)"
        result = sentry_tracing.record_chat_span(
            raw_model="openai/gpt-4.1",
            agent_name=agent,
            conversation_id=conv,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            call_fn=lambda: mock_model_call("openai/gpt-4.1", prompt, 0.6, 3100, 120),
            tools=TOOLS_DEF,
        )
    usage = result.get("usage", {})
    print(f"  [Before Fix] model={result.get('model')} | latency={time.time() - t0:.2f}s | "
          f"in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')}")


def run_after(task):
    agent = "CryptoSwarm Demo Agent v2 (After Fix)"
    conv = "conv_cryptoswarm_demo_after_v2"
    t0 = time.time()
    with sentry_tracing.trace_agent_run(agent, conv, {"cryptoswarm.stage": "after_fix", "cryptoswarm.task": task["id"]}):
        with sentry_tracing.trace_tool("load_sample_task", agent, conv, {"task": task["id"]}) as sp:
            sp.set_attribute("gen_ai.tool.call.result", json.dumps({"loaded": True}))

        with sentry_tracing.trace_tool("read_sample_source", agent, conv, {"task": task["id"], "path": "samples/example.txt"}) as sp:
            sp.set_attribute("gen_ai.tool.call.result", json.dumps({"found": True}))

        with sentry_tracing.trace_tool("prepare_sample_input", agent, conv, {"task": task["id"]}) as sp:
            sp.set_attribute("gen_ai.tool.call.result", json.dumps({"prepared": True}))

        prompt = f"Task: {task['title']}\n{task['body']}"
        result = sentry_tracing.record_chat_span(
            raw_model="openai/gpt-4.1-mini",
            agent_name=agent,
            conversation_id=conv,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            call_fn=lambda: mock_model_call("openai/gpt-4.1-mini", prompt, 0.1, 1200, 100),
            tools=TOOLS_DEF,
        )
    usage = result.get("usage", {})
    print(f"  [After Fix]  model={result.get('model')} | latency={time.time() - t0:.2f}s | "
          f"in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')}")


def main():
    sentry_tracing.init_sentry()
    mode = "sending traces to Sentry" if sentry_tracing.SENDS_TO_SENTRY else "local mode (no SENTRY_DSN, nothing is sent)"
    print(f"CryptoSwarm Sentry Agent Tracing demo - {mode}")
    print(f"Sample task: {SAMPLE_TASKS[0]['id']} - {SAMPLE_TASKS[0]['title']}")
    run_before(SAMPLE_TASKS[0])
    print(f"Sample task: {SAMPLE_TASKS[1]['id']} - {SAMPLE_TASKS[1]['title']}")
    run_after(SAMPLE_TASKS[1])
    sentry_tracing.flush(timeout=15)
    print("Demo finished. Open Sentry > Explore > Agents to inspect the traces (if SENTRY_DSN was set).")


if __name__ == "__main__":
    main()
