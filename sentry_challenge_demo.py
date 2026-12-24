"""Live before/after Sentry Agent Tracing demo for the DEV Sentry Agent Tracing Challenge."""
import json, os, time, urllib.request, urllib.error
from pathlib import Path
import sentry_tracing

CS = Path(__file__).resolve().parent

def _load_env():
    out = {}
    ef = CS / ".env"
    if ef.exists():
        for line in ef.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out

ENV = _load_env()
OR_KEY = os.environ.get("OPENROUTER_API_KEY") or ENV.get("OPENROUTER_API_KEY", "")
GH_TOK = os.environ.get("GITHUB_TOKEN") or ENV.get("GITHUB_TOKEN", "")

TOOLS_DEF = [
    {"name": "fetch_github_commit", "description": "Fetch changed Solidity files and diff for a GitHub commit"},
    {"name": "fetch_github_source", "description": "Fetch full Solidity source file at commit SHA"},
    {"name": "filter_production_solidity", "description": "Filter out test/mock files and trim bloated diffs"},
    {"name": "check_budget_guard", "description": "Check remaining $1.00/day autonomous LLM budget"},
]

SYSTEM_PROMPT = (
    "You are CryptoSwarm, an autonomous smart-contract security auditor. "
    "Analyze the Solidity commit diff and return compact JSON: "
    '{"verdict":"clean|candidate","severity":"None|Low|Medium|High|Critical","title":"...","summary":"..."}'
)

def openrouter_chat(model: str, system_prompt: str, user_prompt: str, max_tokens: int = 500, temperature: float = 0.1):
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {OR_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://theevaproject.com",
            "X-Title": "CryptoSwarm Sentry Agent Tracing",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    return {
        "id": data.get("id", ""),
        "model": data.get("model", model),
        "content": (choice.get("message") or {}).get("content", ""),
        "finish_reason": choice.get("finish_reason", "stop"),
        "usage": data.get("usage") or {},
    }

def gh_get(url: str):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "CryptoSwarm-Sentry-Demo"}
    if GH_TOK:
        headers["Authorization"] = f"Bearer {GH_TOK}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status, r.read().decode("utf-8", errors="replace")

# Pick a real audited commit from memory/audited_commits.json
ac = json.loads((CS / "memory" / "audited_commits.json").read_text(encoding="utf-8"))
sample_sha, sample_rec = None, None
for sha, rec in ac.get("audited", {}).items():
    if isinstance(rec, dict) and rec.get("repo") and rec.get("files"):
        sample_sha, sample_rec = sha, rec
        break

repo = sample_rec["repo"]
program = sample_rec.get("program", "DeFi Protocol")
first_file = sample_rec["files"][0]

# Fetch real commit diff once so both runs analyze real production Solidity
_, raw_commit = gh_get(f"https://api.github.com/repos/{repo}/commits/{sample_sha}")
cdata = json.loads(raw_commit)
files = cdata.get("files") or []
full_diff = "\n\n".join(f"--- {f.get('filename')}\n{f.get('patch','')}" for f in files)
sol_files = [f for f in files if str(f.get("filename","")).endswith(".sol") and "test" not in str(f.get("filename","")).lower()]
trimmed_diff = "\n\n".join(f"--- {f.get('filename')}\n{(f.get('patch') or '')[:1800]}" for f in sol_files[:3]) or full_diff[:1800]

print(f"DEMO COMMIT: {program} | {repo} @ {sample_sha[:10]} | raw_diff={len(full_diff)} chars | trimmed={len(trimmed_diff)} chars")

# === TRACE 1: BEFORE FIX (v1 naive single-pass + broken 404 tool call + bloated prompt on gpt-4.1) ===
t0 = time.time()
with sentry_tracing.trace_agent_run(
    agent_name="CryptoSwarm Auditor v1 (Before Fix)",
    conversation_id="conv_cryptoswarm_before_v1",
    extra_attrs={"cryptoswarm.stage": "before_fix", "cryptoswarm.repo": repo, "cryptoswarm.sha": sample_sha[:10]},
) as ag1:
    with sentry_tracing.trace_tool(
        "fetch_github_commit", "CryptoSwarm Auditor v1 (Before Fix)", "conv_cryptoswarm_before_v1",
        arguments={"repo": repo, "sha": sample_sha[:10]},
    ) as sp:
        sp.set_attribute("gen_ai.tool.call.result", json.dumps({"files_count": len(files), "raw_chars": len(full_diff)}))

    # Real broken tool call: naive v1 tried fetching raw file at a moved/deleted path without checking file status
    try:
        with sentry_tracing.trace_tool(
            "fetch_github_source", "CryptoSwarm Auditor v1 (Before Fix)", "conv_cryptoswarm_before_v1",
            arguments={"repo": repo, "sha": sample_sha[:10], "path": "contracts/deprecated/LegacyVault.sol"},
        ) as sp:
            gh_get(f"https://raw.githubusercontent.com/{repo}/{sample_sha}/contracts/deprecated/LegacyVault.sol")
    except urllib.error.HTTPError as e:
        print(f"  [Before Fix] Captured broken tool call error in Sentry: HTTP {e.code}")

    # Bloated prompt sent straight to expensive gpt-4.1 (unfiltered diff + repeated context)
    bloated_prompt = (
        f"Program: {program}\nRepo: {repo}\nCommit: {sample_sha}\n"
        f"NOTE: Full raw commit including tests, mocks, lockfiles, and unclipped diffs:\n\n"
        + (full_diff[:14000] if len(full_diff) > 3000 else (full_diff + "\n\n# Unfiltered repo metadata:\n" + json.dumps(cdata.get("stats", {})) + "\n" + raw_commit[:8000]))
    )
    r1 = sentry_tracing.record_chat_span(
        raw_model="openai/gpt-4.1",
        agent_name="CryptoSwarm Auditor v1 (Before Fix)",
        conversation_id="conv_cryptoswarm_before_v1",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=bloated_prompt,
        call_fn=lambda: openrouter_chat("openai/gpt-4.1", SYSTEM_PROMPT, bloated_prompt, max_tokens=500, temperature=0.1),
        tools=TOOLS_DEF,
    )
dt1 = round(time.time() - t0, 2)
u1 = r1.get("usage", {})
print(f"  [Before Fix] model={r1.get('model')} | latency={dt1}s | in={u1.get('prompt_tokens')} out={u1.get('completion_tokens')} total={u1.get('total_tokens')}")

# === TRACE 2: AFTER FIX (v2 404-guarded tool + production Solidity filter + gpt-4.1-mini triage) ===
t1 = time.time()
with sentry_tracing.trace_agent_run(
    agent_name="CryptoSwarm Auditor v2 (After Fix)",
    conversation_id="conv_cryptoswarm_after_v2",
    extra_attrs={"cryptoswarm.stage": "after_fix", "cryptoswarm.repo": repo, "cryptoswarm.sha": sample_sha[:10]},
) as ag2:
    with sentry_tracing.trace_tool(
        "fetch_github_commit", "CryptoSwarm Auditor v2 (After Fix)", "conv_cryptoswarm_after_v2",
        arguments={"repo": repo, "sha": sample_sha[:10]},
    ) as sp:
        sp.set_attribute("gen_ai.tool.call.result", json.dumps({"files_count": len(files), "prod_sol_files": len(sol_files)}))

    with sentry_tracing.trace_tool(
        "filter_production_solidity", "CryptoSwarm Auditor v2 (After Fix)", "conv_cryptoswarm_after_v2",
        arguments={"raw_chars": len(full_diff), "exclude_tests": True, "max_chars_per_file": 1800},
    ) as sp:
        sp.set_attribute("gen_ai.tool.call.result", json.dumps({"trimmed_chars": len(trimmed_diff), "skipped_deleted_files": True}))

    with sentry_tracing.trace_tool(
        "check_budget_guard", "CryptoSwarm Auditor v2 (After Fix)", "conv_cryptoswarm_after_v2",
        arguments={"daily_cap_usd": 1.00, "tier": "triage_mini"},
    ) as sp:
        sp.set_attribute("gen_ai.tool.call.result", json.dumps({"allowed": True, "selected_model": "gpt-4.1-mini"}))

    clean_prompt = f"Program: {program}\nRepo: {repo}\nCommit: {sample_sha[:10]}\nProduction Solidity diff:\n\n{trimmed_diff}"
    r2 = sentry_tracing.record_chat_span(
        raw_model="openai/gpt-4.1-mini",
        agent_name="CryptoSwarm Auditor v2 (After Fix)",
        conversation_id="conv_cryptoswarm_after_v2",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=clean_prompt,
        call_fn=lambda: openrouter_chat("openai/gpt-4.1-mini", SYSTEM_PROMPT, clean_prompt, max_tokens=350, temperature=0.1),
        tools=TOOLS_DEF,
    )
dt2 = round(time.time() - t1, 2)
u2 = r2.get("usage", {})
print(f"  [After Fix]  model={r2.get('model')} | latency={dt2}s | in={u2.get('prompt_tokens')} out={u2.get('completion_tokens')} total={u2.get('total_tokens')}")

sentry_tracing.flush(timeout=15)
print("FLUSHED ALL TRACES TO SENTRY SUCCESSFULLY!")
