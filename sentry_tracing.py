"""Sentry AI Agent Tracing (SDK 3.x) for CryptoSwarm."""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import sentry_sdk

_INITIALIZED = False


def _load_dsn() -> str:
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if dsn:
        return dsn
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("SENTRY_DSN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def init_sentry(environment: str = "production") -> bool:
    global _INITIALIZED
    if _INITIALIZED:
        return True
    dsn = _load_dsn()
    if not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        release="cryptoswarm@2.1.0",
        environment=environment,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    _INITIALIZED = True
    return True


def normalize_model(raw_model: str) -> str:
    """Strip OpenRouter vendor prefix (e.g. openai/gpt-4.1-mini -> gpt-4.1-mini) so Sentry resolves model pricing."""
    m = str(raw_model or "gpt-4.1-mini").strip()
    if "/" in m:
        return m.split("/", 1)[1]
    return m


def _provider_from_model(raw_model: str) -> str:
    m = str(raw_model or "").lower()
    if "anthropic" in m or "claude" in m:
        return "anthropic"
    if "google" in m or "gemini" in m:
        return "google_genai"
    return "openai"


@contextmanager
def trace_agent_run(
    agent_name: str,
    conversation_id: str,
    extra_attrs: Optional[Dict[str, Any]] = None,
):
    init_sentry()
    with sentry_sdk.new_scope() as scope:
        scope.set_attribute("gen_ai.conversation.id", conversation_id)
        attrs: Dict[str, Any] = {
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent_name,
            "gen_ai.conversation.id": conversation_id,
            "gen_ai.pipeline.name": "cryptoswarm-fresh-commit-auditor",
        }
        if extra_attrs:
            for k, v in extra_attrs.items():
                attrs[k] = str(v) if not isinstance(v, (int, float, bool)) else v
        with sentry_sdk.start_span(name=f"invoke_agent {agent_name}", attributes=attrs) as span:
            yield span


@contextmanager
def trace_tool(
    tool_name: str,
    agent_name: str,
    conversation_id: str,
    arguments: Optional[Dict[str, Any]] = None,
):
    init_sentry()
    attrs: Dict[str, Any] = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": tool_name,
        "gen_ai.agent.name": agent_name,
        "gen_ai.conversation.id": conversation_id,
    }
    if arguments is not None:
        attrs["gen_ai.tool.call.arguments"] = json.dumps(arguments, default=str)[:4000]
    with sentry_sdk.start_span(name=f"execute_tool {tool_name}", attributes=attrs) as span:
        try:
            yield span
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            sentry_sdk.capture_exception(exc)
            raise


def record_chat_span(
    raw_model: str,
    agent_name: str,
    conversation_id: str,
    system_prompt: str,
    user_prompt: str,
    call_fn,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.1,
    max_tokens: int = 1200,
):
    """Wrap an LLM completion call in a Sentry 3.x gen_ai.chat span and record real token usage."""
    init_sentry()
    model_id = normalize_model(raw_model)
    provider = _provider_from_model(raw_model)
    input_msgs = [{"role": "user", "parts": [{"type": "text", "content": user_prompt[:6000]}]}]
    attrs: Dict[str, Any] = {
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": model_id,
        "gen_ai.provider.name": provider,
        "gen_ai.agent.name": agent_name,
        "gen_ai.conversation.id": conversation_id,
        "gen_ai.system_instructions": system_prompt[:3000],
        "gen_ai.input.messages": json.dumps(input_msgs),
        "gen_ai.request.temperature": float(temperature),
        "gen_ai.request.max_tokens": int(max_tokens),
    }
    if tools:
        attrs["gen_ai.tool.definitions"] = json.dumps(tools)
    with sentry_sdk.start_span(name=f"chat {model_id}", attributes=attrs) as span:
        res = call_fn()
        text = str(res.get("content", ""))
        resp_model = normalize_model(res.get("model") or raw_model)
        usage = res.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        span.set_attribute("gen_ai.response.model", resp_model)
        if res.get("id"):
            span.set_attribute("gen_ai.response.id", str(res["id"]))
        span.set_attribute(
            "gen_ai.output.messages",
            json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": text[:6000]}]}]),
        )
        span.set_attribute("gen_ai.response.finish_reasons", json.dumps([res.get("finish_reason") or "stop"]))
        span.set_attribute("gen_ai.usage.input_tokens", in_tok)
        span.set_attribute("gen_ai.usage.output_tokens", out_tok)
        span.set_attribute("gen_ai.usage.total_tokens", tot_tok)
        return res


def flush(timeout: float = 10.0) -> None:
    sentry_sdk.flush(timeout=timeout)

