"""Step 0: Probe live Together AI chat models, pricing, Batch API, and reasoning suppression.

Goal: Before designing our dataset or spending any budget, verify empirically:
  1. Which serverless chat models are live and what they cost per 1M tokens.
  2. Whether Together's Batch API endpoint is enabled on this account (up to 50% off).
  3. Which models emit hidden reasoning tokens - and which request flags actually
     suppress reasoning so we never burn budget on invisible CoT tokens.

Usage:
    .venv/bin/python 00_probe_together.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

API_BASE = "https://api.together.xyz/v1"
TEST_PROMPT = "Write two crisp sentences explaining why freshly ground coffee smells good."
HEADERS_BASE = {"User-Agent": "open-pangram/0.1"}

# Suppression strategies to test if a model spends >80 completion tokens on a 2-sentence prompt.
SUPPRESSION_FLAGS = [
    ("reasoning_effort=none", {"reasoning_effort": "none"}),
    ("reasoning_effort=low", {"reasoning_effort": "low"}),
    ("thinking=false", {"chat_template_kwargs": {"thinking": False}}),
    ("reasoning.enabled=false", {"reasoning": {"enabled": False}}),
]


def make_client() -> httpx.Client:
    load_dotenv()
    key = os.environ.get("TOGETHER_API_KEY", "").strip()
    if not key:
        raise SystemExit("TOGETHER_API_KEY not found in .env or environment.")
    return httpx.Client(
        base_url=API_BASE,
        headers={**HEADERS_BASE, "Authorization": f"Bearer {key}"},
        timeout=45.0,
    )


def list_serverless_chat_models(client: httpx.Client) -> list[dict]:
    """Fetch live chat models with nonzero/known serverless pricing."""
    resp = client.get("/models")
    resp.raise_for_status()
    raw = resp.json()
    models = raw if isinstance(raw, list) else raw.get("data", [])

    chat = []
    for m in models:
        if m.get("type") != "chat":
            continue
        pricing = m.get("pricing") or {}
        in_p = float(pricing.get("input", 0) or 0)
        out_p = float(pricing.get("output", 0) or 0)
        chat.append({
            "id": m["id"],
            "org": m["id"].split("/")[0],
            "context_length": m.get("context_length", 0),
            "input_per_m": in_p,
            "output_per_m": out_p,
        })
    return sorted(chat, key=lambda x: (x["output_per_m"], x["input_per_m"], x["id"]))


def check_batch_api(client: httpx.Client) -> str:
    """Read-only check to see if Together's Batch API is accessible ($0 cost)."""
    r = client.get("/batches")
    return f"HTTP {r.status_code} ({'available' if r.status_code == 200 else r.text[:80]})"


def call_once(client: httpx.Client, model_id: str, extra: dict | None = None) -> dict:
    """Send one tiny test prompt; fall back to SSE streaming if required."""
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "max_tokens": 200,
        "temperature": 0.7,
        **(extra or {}),
    }
    r = client.post("/chat/completions", json=body)
    if r.status_code == 200:
        data = r.json()
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        return {
            "ok": True,
            "stream_only": False,
            "content": (msg.get("content") or "").strip(),
            "reasoning_present": bool(msg.get("reasoning") or msg.get("reasoning_content")),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }

    # Some Together endpoints only allow stream=True.
    if "stream" in r.text.lower() and "only" in r.text.lower():
        return call_stream(client, body)
    return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:140]}"}


def call_stream(client: httpx.Client, body: dict) -> dict:
    """Minimal SSE streaming fallback for streaming-only endpoints."""
    stream_body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    content, reasoning_seen, usage = [], False, {}
    with client.stream("POST", "/chat/completions", json=stream_body) as r:
        if r.status_code != 200:
            return {"ok": False, "error": f"Stream HTTP {r.status_code}: {r.read().decode()[:140]}"}
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            obj = json.loads(chunk)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning") or delta.get("reasoning_content"):
                    reasoning_seen = True
    return {
        "ok": True,
        "stream_only": True,
        "content": "".join(content).strip(),
        "reasoning_present": reasoning_seen,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def pick_candidates(models: list[dict], max_output_price: float = 3.0) -> list[dict]:
    """Return all priced chat models up to max_output_price (non-serverless fail fast at $0)."""
    return [m for m in models if 0 < m["output_per_m"] <= max_output_price]


def main() -> None:
    client = make_client()
    models = list_serverless_chat_models(client)
    batch_status = check_batch_api(client)
    candidates = pick_candidates(models)

    print(f"Total catalog chat models: {len(models)}  |  Probing <= $3.00/M: {len(candidates)}")
    print(f"Batch API check:           {batch_status}\n")
    print("=== Live serverless models & verified reasoning-suppression flags ===")

    results, skipped_non_serverless, total_cost = [], 0, 0.0

    for m in candidates:
        res = call_once(client, m["id"])
        if not res.get("ok") and "non-serverless" in res.get("error", "").lower():
            skipped_non_serverless += 1
            continue

        best_flag, best_res = "default", res
        tok_cost = lambda r: (
            r.get("prompt_tokens", 0) * m["input_per_m"]
            + r.get("completion_tokens", 0) * m["output_per_m"]
        ) / 1e6
        total_cost += tok_cost(res)

        # If default triggered reasoning or burned >80 tokens for 2 sentences, test suppression flags.
        if res.get("ok") and (res.get("reasoning_present") or res.get("completion_tokens", 0) > 80 or not res.get("content")):
            for flag_name, flag_body in SUPPRESSION_FLAGS:
                alt = call_once(client, m["id"], extra=flag_body)
                total_cost += tok_cost(alt)
                if alt.get("ok") and alt.get("content"):
                    better = (
                        not best_res.get("content")
                        or (best_res.get("reasoning_present") and not alt.get("reasoning_present"))
                        or (alt.get("reasoning_present") == best_res.get("reasoning_present")
                            and alt["completion_tokens"] < best_res["completion_tokens"])
                    )
                    if better:
                        best_flag, best_res = flag_name, alt

        status = "OK" if best_res.get("ok") and best_res.get("content") else "FAIL"
        ctok = best_res.get("completion_tokens", 0)
        preview = (best_res.get("content") or best_res.get("error") or "").replace("\n", " ")[:55]
        stream_tag = " [SSE]" if best_res.get("stream_only") else ""
        reas_tag = " [REAS]" if best_res.get("reasoning_present") else ""
        print(f"  {status:4s} {m['id']:44s} in=${m['input_per_m']:4.2f} out=${m['output_per_m']:4.2f} tok={ctok:3d} {best_flag:23s}{stream_tag}{reas_tag} | {preview}")

        results.append({
            **m,
            "status": status,
            "best_flag": best_flag,
            "default": res,
            "best": best_res,
        })

    Path("results").mkdir(exist_ok=True)
    out = {
        "total_chat_models": len(models),
        "batch_api": batch_status,
        "skipped_non_serverless": skipped_non_serverless,
        "probe_cost_usd": round(total_cost, 6),
        "live_serverless": results,
    }
    Path("results/together_probe.json").write_text(json.dumps(out, indent=2))
    print(f"\nLive serverless found: {len(results)} (skipped {skipped_non_serverless} non-serverless)")
    print(f"Total probe cost: ${total_cost:.5f}  (saved to results/together_probe.json)")


if __name__ == "__main__":
    main()
