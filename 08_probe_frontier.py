"""Step 6b: Frontier closed-model evaluation probe (Anthropic, OpenAI, Google).

Measure zero-shot recall of our open-weights-trained detectors on paired
synthetic mirrors from each major frontier provider (up to 100/model by default):
  - Anthropic: claude-sonnet-5-5 (thinking={"type": "between_tools"})
  - OpenAI:    gpt-5.5 (reasoning_effort="none")
  - Google:    gemini-3.5-flash (thinkingBudget=0)

All three providers mirror the exact same balanced set of pre-2022 human
documents (reusing Step 2's non-leaky prompt builder and Step-A topic briefs),
giving a paired comparison across providers with zero topic confounding.
Evaluates each saved detector (plus a diagnostic equal-weight mean-probability
ensemble when 2+ models are supplied), and supports `--eval-only` to re-score
cached mirrors on new checkpoints at $0 API cost.

Usage:
  # Generate mirrors and score models:
  .venv/bin/python 08_probe_frontier.py \
      --source data/splits_v2/dev.jsonl --n-per-model 100 --budget 6.0 \
      --mirrors-out data/mirrors/frontier_eval.jsonl \
      --sample-pairs results/frontier_pairs.md \
      --models models/v3_r1_bow models/v3_r1_ft \
      --golden data/splits_v2/golden.jsonl --golden-limit 20000 \
      --out results/eval_frontier_v3_r1.json

  # Re-evaluate existing cached mirrors at $0:
  .venv/bin/python 08_probe_frontier.py --eval-only \
      --mirrors-out data/mirrors/frontier_eval.jsonl \
      --models models/v3_r1_bow models/v3_r1_ft \
      --golden data/splits_v2/golden.jsonl --out results/eval_frontier_v3_r1.json
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from data_utils import load_jsonl

# Verified live frontier models and conservative $/1M token pricing estimates.
FRONTIER_MODELS: dict[str, dict] = {
    "anthropic/claude-sonnet-5-5": {
        "provider": "anthropic",
        "api_model": "claude-sonnet-5-5",
        "in": 3.00,
        "out": 15.00,
    },
    "openai/gpt-5.5": {
        "provider": "openai",
        "api_model": "gpt-5.5",
        "in": 2.50,
        "out": 15.00,
    },
    "google/gemini-3.5-flash": {
        "provider": "google",
        "api_model": "gemini-3.5-flash",
        "in": 0.50,
        "out": 3.00,
    },
}


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def call_frontier(
    client: httpx.Client,
    model_key: str,
    prompt: str,
    max_tokens: int,
    tracker,
    retries: int = 5,
) -> tuple[str, int, int, int]:
    """Call Anthropic, OpenAI, or Google REST API directly via httpx.

    Returns (text, prompt_tokens, completion_tokens, reasoning_tokens).
    """
    tracker.check()
    spec = FRONTIER_MODELS[model_key]
    provider = spec["provider"]
    api_model = spec["api_model"]

    for attempt in range(retries):
        try:
            if provider == "anthropic":
                r = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": api_model,
                        "max_tokens": max_tokens,
                        "thinking": {"type": "between_tools"},
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            elif provider == "openai":
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                        "content-type": "application/json",
                    },
                    json={
                        "model": api_model,
                        "max_completion_tokens": max_tokens,
                        "reasoning_effort": "none",
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            elif provider == "google":
                r = client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{api_model}:generateContent",
                    headers={
                        "x-goog-api-key": os.environ["GEMINI_API_KEY"],
                        "content-type": "application/json",
                    },
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "maxOutputTokens": max_tokens,
                            "thinkingConfig": {"thinkingBudget": 0},
                        },
                    },
                )
            else:
                raise ValueError(f"Unknown provider: {provider}")

            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"{model_key} HTTP {r.status_code}: {r.text[:200]}")

            data = r.json()
            if provider == "anthropic":
                parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
                text = "".join(parts).strip()
                usage = data.get("usage") or {}
                ptok = int(usage.get("input_tokens", 0))
                ctok = int(usage.get("output_tokens", 0))
                rtok = int((usage.get("output_tokens_details") or {}).get("thinking_tokens", 0))
            elif provider == "openai":
                text = (data["choices"][0]["message"].get("content") or "").strip()
                usage = data.get("usage") or {}
                ptok = int(usage.get("prompt_tokens", 0))
                ctok = int(usage.get("completion_tokens", 0))
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            else:
                cands = data.get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                usage = data.get("usageMetadata") or {}
                ptok = int(usage.get("promptTokenCount", 0))
                rtok = int(usage.get("thoughtsTokenCount", 0))
                ctok = int(usage.get("candidatesTokenCount", 0)) + rtok

            tracker.record(model_key, ptok, ctok)
            return text, ptok, ctok, rtok
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(f"{model_key}: failed after {retries} retries")


def generate_frontier_mirrors(args, gen_mod) -> list[dict]:
    """Generate paired mirrors across all frontier providers with resume + budget guards."""
    for env_var in ("TOGETHER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        if not os.environ.get(env_var, "").strip():
            raise SystemExit(f"{env_var} is not set in .env or environment.")

    gen_mod.MODELS.update(FRONTIER_MODELS)
    args.mirrors_out.parent.mkdir(parents=True, exist_ok=True)
    lock_file = (args.mirrors_out.parent / f".{args.mirrors_out.name}.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another process is already writing to {args.mirrors_out}.")

    source_docs = [json.loads(line) for line in args.source.open(encoding="utf-8") if line.strip()]
    target_docs = gen_mod.select_balanced(source_docs, args.n_per_model, seed=args.seed)
    human_by_id = {d["id"]: d for d in target_docs}
    models = args.only_gen if args.only_gen else list(FRONTIER_MODELS.keys())

    # Resume key is (source_id, model) so every provider mirrors the same target_docs.
    rejected_path = args.mirrors_out.with_suffix(".rejected.jsonl")
    done_pairs: set[tuple[str, str]] = set()
    existing: list[dict] = []
    scan_paths = (args.mirrors_out,) if args.retry_rejected else (args.mirrors_out, rejected_path)
    for p in scan_paths:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    done_pairs.add((rec["source_id"], rec["model"]))
                    if p == args.mirrors_out:
                        existing.append(rec)

    pending = [
        (doc, m)
        for doc in target_docs
        for m in models
        if (doc["id"], m) not in done_pairs
    ]
    print(f"Frontier probe: {len(target_docs)} human docs x {len(models)} models = {len(target_docs)*len(models)} | Done: {len(done_pairs)} | Pending: {len(pending)}")
    if not pending:
        return existing

    tracker = gen_mod.SpendTracker(run_budget=args.budget, tag=args.tag)
    together_client = httpx.Client(
        base_url=gen_mod.API_BASE,
        headers={"Authorization": f"Bearer {os.environ['TOGETHER_API_KEY']}", "User-Agent": "open-pangram/0.1"},
        timeout=90.0,
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    )
    api_client = httpx.Client(
        timeout=120.0,
        limits=httpx.Limits(max_connections=args.workers + 8, max_keepalive_connections=args.workers),
    )

    # Pre-build prompts once per needed human doc so all 3 providers receive identical prompts.
    needed_docs = {doc["id"]: doc for doc, _ in pending}
    prompts: dict[str, tuple[str, str]] = {}
    prompt_lock = threading.Lock()

    def build_one_prompt(doc: dict) -> None:
        prompt, label = gen_mod.build_mirror_prompt(together_client, doc, tracker)
        with prompt_lock:
            prompts[doc["id"]] = (prompt, label)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(build_one_prompt, d) for d in needed_docs.values()]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="briefs", unit="doc"):
            fut.result()
    together_client.close()

    write_lock = threading.Lock()
    stats = defaultdict(lambda: {"ok": 0, "rej": 0, "err": 0, "ptok": 0, "ctok": 0, "rtok": 0})
    new_mirrors: list[dict] = []

    def run_one(doc: dict, model_key: str) -> None:
        prompt, label = prompts[doc["id"]]
        max_tok = max(600, min(3500, int(doc["n_words"] * 3.0)))
        try:
            raw, ptok, ctok, rtok = call_frontier(api_client, model_key, prompt, max_tok, tracker)
            cleaned = gen_mod.clean_mirror(raw)
        except gen_mod.BudgetExceeded:
            raise
        except Exception as e:
            with write_lock:
                stats[model_key]["err"] += 1
                with rejected_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"source_id": doc["id"], "domain": doc["domain"], "model": model_key, "error": str(e)[:200]}) + "\n")
            return

        with write_lock:
            stats[model_key]["ptok"] += ptok
            stats[model_key]["ctok"] += ctok
            stats[model_key]["rtok"] += rtok
            if cleaned is None:
                stats[model_key]["rej"] += 1
                with rejected_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"source_id": doc["id"], "domain": doc["domain"], "model": model_key, "reason": "under_min_words", "raw": raw[:300]}) + "\n")
            else:
                stats[model_key]["ok"] += 1
                rec = {
                    "id": f"ai_{model_key.split('/')[0]}_{doc['id']}",
                    "source_id": doc["id"],
                    "domain": doc["domain"],
                    "model": model_key,
                    "n_words": len(cleaned.split()),
                    "human_words": doc["n_words"],
                    "prompt_label": label,
                    "text": cleaned,
                }
                new_mirrors.append(rec)
                with args.mirrors_out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, doc, m) for doc, m in pending]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=args.tag, unit="doc"):
                fut.result()
    except gen_mod.BudgetExceeded as e:
        print(f"\nSTOPPED EARLY: {e}")
    finally:
        api_client.close()

    all_mirrors = existing + new_mirrors
    if args.sample_pairs and all_mirrors:
        lines = ["# Frontier Closed-Model Mirror Samples (Manual Inspection)\n"]
        for m in FRONTIER_MODELS:
            m_docs = [r for r in all_mirrors if r["model"] == m][:3]
            lines.append(f"## Model: `{m}`\n")
            for i, rec in enumerate(m_docs, 1):
                h = human_by_id.get(rec["source_id"])
                if not h:
                    continue
                lines.append(f"### {rec['domain']} #{i} | Human {h['n_words']}w vs. AI {rec['n_words']}w")
                lines.append(f"**Conditioning ({rec['prompt_label'][:180]})**\n")
                lines.append("**Human (pre-2022):**")
                lines.append(f"> {h['text'][:700].replace(chr(10), chr(10) + '> ')}\n")
                lines.append(f"**AI Mirror (`{m}`):**")
                lines.append(f"> {rec['text'][:700].replace(chr(10), chr(10) + '> ')}\n")
                lines.append("---\n")
        args.sample_pairs.parent.mkdir(parents=True, exist_ok=True)
        args.sample_pairs.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote frontier sample pairs to {args.sample_pairs}")

    print(f"\n=== Frontier Generation Summary ({args.tag}) ===")
    print(f"Run spend: ${tracker.run_spend:.4f} | Global spend: ${tracker.global_spend:.4f} / ${gen_mod.GLOBAL_BUDGET_CAP_USD:.2f}")
    for m in models:
        s = stats[m]
        denom = max(1, s["ok"] + s["rej"])
        print(f"  {m:30s} ok={s['ok']:3d} rej={s['rej']:2d} err={s['err']:2d} avg_out={s['ctok']/denom:5.0f} avg_think={s['rtok']/denom:4.0f}")
    return all_mirrors


def evaluate_frontier(args, eval_mod) -> None:
    """Score frontier mirrors against saved detectors + optional equal-weight ensemble."""
    ai_docs = load_jsonl(args.mirrors_out)
    golden_docs = load_jsonl(args.golden, limit=args.golden_limit)
    source_docs = {d["id"]: d for d in load_jsonl(args.source)}
    paired_ids = sorted({d["source_id"] for d in ai_docs if d["source_id"] in source_docs})
    paired_human_docs = [source_docs[sid] for sid in paired_ids]

    ai_texts = [d["text"] for d in ai_docs]
    golden_texts = [d["text"] for d in golden_docs]
    paired_texts = [d["text"] for d in paired_human_docs]

    report: dict = {
        "n_frontier_mirrors": len(ai_docs),
        "n_paired_human": len(paired_human_docs),
        "n_golden_human": len(golden_docs),
        "models": {},
    }
    raw_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for mdir in args.models:
        meta = json.loads((mdir / "meta.json").read_text())
        thresholds = meta["thresholds"]
        name = mdir.name
        print(f"\n=== Frontier Zero-Shot Eval: {name} ({meta['model_type']}) ===")
        g_sc = eval_mod.score_texts(mdir, golden_texts, batch_size=args.batch_size, device_arg=args.device)
        p_sc = eval_mod.score_texts(mdir, paired_texts, batch_size=args.batch_size, device_arg=args.device)
        a_sc = eval_mod.score_texts(mdir, ai_texts, batch_size=args.batch_size, device_arg=args.device)
        raw_scores[name] = (g_sc, p_sc, a_sc)

        summary = _summarize_scores(ai_docs, a_sc, g_sc, p_sc, thresholds, eval_mod)
        report["models"][name] = {"model_type": meta["model_type"], **summary}
        _print_summary(summary)

    # Check whether a simple 50/50 probability average of the models improves frontier recall.
    # Uses fixed threshold 0.5 only (never calibrate thresholds on golden holdout).
    if len(args.models) >= 2:
        names = [m.name for m in args.models]
        g_ens = np.mean([raw_scores[n][0] for n in names], axis=0)
        p_ens = np.mean([raw_scores[n][1] for n in names], axis=0)
        a_ens = np.mean([raw_scores[n][2] for n in names], axis=0)
        ens_thr = {"thr_0.5": 0.5}
        print(f"\n=== Diagnostic Mean-Prob Ensemble ({' + '.join(names)}) ===")
        summary = _summarize_scores(ai_docs, a_ens, g_ens, p_ens, ens_thr, eval_mod)
        report["models"]["mean_ensemble_diagnostic"] = {"members": names, **summary}
        _print_summary(summary)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved frontier probe report to {args.out}")


def _summarize_scores(ai_docs, a_sc, g_sc, p_sc, thresholds, eval_mod) -> dict:
    res = eval_mod.eval_ai_split(ai_docs, a_sc, g_sc, thresholds)
    # Add per-model ROC-AUC vs golden and vs paired human twins, plus golden FPR.
    res["golden_fpr"] = {
        k: round(float((g_sc >= thr).mean()), 6) for k, thr in thresholds.items()
    }
    res["paired_human_fpr"] = {
        k: round(float((p_sc >= thr).mean()), 5) for k, thr in thresholds.items()
    }
    by_model_idx: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(ai_docs):
        by_model_idx[d["model"]].append(i)
    for m, idxs in by_model_idx.items():
        ms = a_sc[idxs]
        y_g = np.concatenate([np.zeros(len(g_sc)), np.ones(len(ms))])
        y_p = np.concatenate([np.zeros(len(p_sc)), np.ones(len(ms))])
        res["by_model"][m]["roc_auc_vs_golden"] = round(float(roc_auc_score(y_g, np.concatenate([g_sc, ms]))), 5)
        res["by_model"][m]["roc_auc_vs_paired"] = round(float(roc_auc_score(y_p, np.concatenate([p_sc, ms]))), 5)
        res["by_model"][m]["mean_p_ai"] = round(float(ms.mean()), 4)
        # Per-domain recall @0.5 so we can spot domain-specific blind spots.
        dom_idx: dict[str, list[int]] = defaultdict(list)
        for i in idxs:
            dom_idx[ai_docs[i]["domain"]].append(i)
        res["by_model"][m]["by_domain_thr_0.5"] = {
            dom: {"n": len(di), "recall": round(float((a_sc[di] >= 0.5).mean()), 3)}
            for dom, di in sorted(dom_idx.items())
        }
    return res


def _print_summary(s: dict) -> None:
    fpr_str = f"Golden FPR @0.5={s['golden_fpr']['thr_0.5']:.5f}"
    if "fpr_0.001" in s["golden_fpr"]:
        fpr_str += f", @0.1%cal={s['golden_fpr']['fpr_0.001']:.5f}"
    print(f"  Overall (n={s['n_docs']}): AUC_vs_golden={s['roc_auc']:.4f} | {fpr_str}")
    for m, mv in s["by_model"].items():
        extra = ""
        if "fpr_0.01" in mv and "fpr_0.001" in mv:
            extra = f"  rec@1%={mv['fpr_0.01']:.3f}  rec@0.1%={mv['fpr_0.001']:.3f}"
        print(
            f"    {m:30s} (n={mv['n']:3d}) "
            f"AUC={mv['roc_auc_vs_golden']:.4f}  "
            f"rec@0.5={mv['thr_0.5']:.3f}{extra}  "
            f"meanP={mv['mean_p_ai']:.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate and evaluate frontier closed-model probe mirrors.")
    ap.add_argument("--source", type=Path, default=Path("data/splits/dev.jsonl"))
    ap.add_argument("--n-per-model", type=int, default=100)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="frontier_probe")
    ap.add_argument("--mirrors-out", type=Path, default=Path("data/mirrors/frontier_eval.jsonl"))
    ap.add_argument("--sample-pairs", type=Path, default=Path("results/frontier_pairs.md"))
    ap.add_argument("--eval-only", action="store_true", help="Skip API generation and only score existing mirrors")
    ap.add_argument("--only-gen", nargs="+", default=None, help="Restrict generation to specific frontier model keys")
    ap.add_argument("--retry-rejected", action="store_true", help="Retry pairs previously logged to .rejected.jsonl")
    ap.add_argument("--models", type=Path, nargs="+", default=[Path("models/r1_bow"), Path("models/r1_ft")])
    ap.add_argument("--golden", type=Path, default=Path("data/splits/golden.jsonl"))
    ap.add_argument("--golden-limit", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=Path("results/eval_frontier_probe.json"))
    args = ap.parse_args()

    load_dotenv(".env")
    gen_mod = _load_module("gen_mirrors", "02_generate_mirrors.py")
    eval_mod = _load_module("eval_mod", "06_evaluate.py")

    if not args.eval_only:
        generate_frontier_mirrors(args, gen_mod)
    evaluate_frontier(args, eval_mod)


if __name__ == "__main__":
    main()
