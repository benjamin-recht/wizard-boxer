"""Step 5: Hard-Negative Mining (Pangram paper Algorithm 1).

After Round 0 training, most human documents are easy (p_AI ~ 0.001). Almost
all remaining false positives come from a small slice of human writing. So
instead of wasting budget mirroring random human documents, we:
  1. Stream one or more untouched human mining pools (e.g.,
     `data/splits_v2/mining.jsonl`) through one or more trained
     detectors, optionally skipping previously mined IDs via `--exclude` for
     multi-round mining.
  2. Collect the union of human documents falsely flagged as AI
     (`score >= threshold`, default `--threshold-key thr_0.5`), uniformly capped
     per domain (`--cap-per-domain`, default 5000) so no single domain dominates.
  3. Write the harvested hard negatives to JSONL (preserving the original schema
     plus `mined_scores`) so `02_generate_mirrors.py` can generate fresh AI
     twins for them before retraining.

Usage:
  .venv/bin/python 05_mine_hard_negatives.py \
      --models models/v3_r0_bow models/v3_r0_ft \
      --mining data/splits_v2/mining.jsonl \
      --out data/mirrors_v3/r1_mined_human.jsonl \
      --report results/mining_v3_round1.json \
      --samples results/mining_v3_round1_samples.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from tqdm import tqdm

from data_utils import normalize_text


def _load_neural_module():
    """Load `04_train_neural.py` helpers only when a neural model is in --models."""
    spec = importlib.util.spec_from_file_location("train_neural", Path(__file__).parent / "04_train_neural.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_neural"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_scorer(model_dir: Path, batch_size: int, device_arg: str):
    """Load a saved BoW or Neural model once and return (name, threshold, score_fn)."""
    meta = json.loads((model_dir / "meta.json").read_text())
    mtype = meta["model_type"]
    name = model_dir.name

    if mtype == "bow":
        pipe = joblib.load(model_dir / "pipeline.joblib")
        mask_digits = bool(meta.get("mask_digits", False))
        cw = bool(meta.get("collapse_whitespace", False))
        return name, meta, lambda texts: pipe.predict_proba([normalize_text(t, mask_digits=mask_digits, collapse_whitespace=cw) for t in texts])[:, 1]

    import torch
    from transformers import AutoModel, AutoTokenizer

    nm = _load_neural_module()
    device = nm.pick_device(device_arg)
    backbone = meta["backbone"]
    max_len = int(meta.get("max_length", 512))
    mask_digits = bool(meta.get("mask_digits", False))
    cw = bool(meta.get("collapse_whitespace", False))
    tokenizer = AutoTokenizer.from_pretrained(backbone)

    if mtype == "neural-frozen":
        clf = joblib.load(model_dir / "probe.joblib")
        encoder = AutoModel.from_pretrained(backbone).to(device)
        return name, meta, lambda texts: clf.predict_proba(
            nm.extract_embeddings(encoder, tokenizer, [normalize_text(t, mask_digits=mask_digits, collapse_whitespace=cw) for t in texts], device, max_length=max_len, batch_size=batch_size)
        )[:, 1]

    if mtype == "neural-finetune":
        model = nm.BinaryTextDetector(backbone).to(device)
        model.load_state_dict(torch.load(model_dir / "weights.pt", map_location=device, weights_only=True))
        return name, meta, lambda texts: nm.predict_finetuned(
            model, tokenizer, [normalize_text(t, mask_digits=mask_digits, collapse_whitespace=cw) for t in texts], device, max_length=max_len, batch_size=batch_size
        )

    if mtype == "causal-lora":
        model, tokenizer = nm.load_causal_lora(model_dir, meta, device, tokenizer=tokenizer)
        return name, meta, lambda texts: nm.predict_causal_lora(
            model, tokenizer, [normalize_text(t, mask_digits=mask_digits, collapse_whitespace=cw) for t in texts], device, max_length=max_len, batch_size=batch_size
        )

    raise ValueError(f"Unknown model_type: {mtype}")


def iter_jsonl_chunks(path: Path, chunk_size: int, limit: int | None = None):
    """Stream JSONL records in fixed-size chunks to keep peak RAM low."""
    buf: list[dict] = []
    seen = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            buf.append(json.loads(line))
            seen += 1
            if len(buf) >= chunk_size:
                yield buf
                buf = []
            if limit is not None and seen >= limit:
                break
    if buf:
        yield buf


def write_samples_md(path: Path, mined: list[dict], per_domain: int = 2) -> None:
    """Write a readable Markdown file of sample mined hard negatives for inspection."""
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for rec in mined:
        if len(by_dom[rec["domain"]]) < per_domain:
            by_dom[rec["domain"]].append(rec)

    lines = ["# Round 1 Mined Hard Negatives (Pre-2022 Human False Positives)\n"]
    for dom in sorted(by_dom):
        lines.append(f"## Domain: `{dom}`\n")
        for i, rec in enumerate(by_dom[dom], 1):
            scores_str = ", ".join(f"{k}={v:.3f}" for k, v in rec["mined_scores"].items())
            lines.append(f"### {dom} #{i} — `{rec['id']}` ({rec['n_words']}w) | {scores_str}")
            snippet = rec["text"][:800].replace("\n", "\n> ")
            lines.append(f"> {snippet}\n\n---\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine false-positive hard negatives from the human mining pool.")
    ap.add_argument("--models", type=Path, nargs="+", required=True, help="One or more Round 0 model dirs")
    ap.add_argument("--mining", type=Path, nargs="+", default=[Path("data/splits/mining.jsonl")])
    ap.add_argument("--exclude", type=Path, nargs="+", default=None, help="Previously mined JSONLs to skip")
    ap.add_argument("--out", type=Path, required=True, help="Output JSONL of harvested hard negatives")
    ap.add_argument("--report", type=Path, required=True, help="Output JSON mining summary")
    ap.add_argument("--samples", type=Path, default=None, help="Optional Markdown file of sample FPs")
    ap.add_argument("--threshold-key", default="thr_0.5", help="Threshold key from meta.json (default: thr_0.5)")
    ap.add_argument("--cap-per-domain", type=int, default=5000, help="Max mined FPs kept per domain")
    ap.add_argument("--chunk-size", type=int, default=20_000, help="Docs scored per streaming chunk")
    ap.add_argument("--limit", type=int, default=None, help="Optional limit on mining docs scored")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    t0 = time.time()
    scorers = []
    for mdir in args.models:
        name, meta, score_fn = load_scorer(mdir, args.batch_size, args.device)
        thr = float(meta["thresholds"].get(args.threshold_key, 0.5))
        print(f"Loaded {name} ({meta['model_type']}) | threshold ({args.threshold_key}) = {thr:.4f}")
        scorers.append((name, thr, score_fn))

    exclude_ids: set[str] = set()
    if args.exclude:
        for ep in args.exclude:
            if ep.exists():
                for line in ep.open(encoding="utf-8"):
                    if line.strip():
                        exclude_ids.add(json.loads(line)["id"])
    if exclude_ids:
        print(f"Excluding {len(exclude_ids):,} previously mined document IDs")

    total_scored = 0
    per_model_fps: dict[str, int] = defaultdict(int)
    per_domain_scored: dict[str, int] = defaultdict(int)
    fps_by_domain: dict[str, list[dict]] = defaultdict(list)

    pbar = tqdm(desc="mining", unit="doc")
    for mpath in args.mining:
      for chunk in iter_jsonl_chunks(mpath, args.chunk_size, limit=args.limit):
        chunk = [r for r in chunk if r["id"] not in exclude_ids]
        if not chunk:
            continue
        texts = [r["text"] for r in chunk]
        model_scores = {name: fn(texts) for name, _, fn in scorers}

        for i, rec in enumerate(chunk):
            dom = rec["domain"]
            per_domain_scored[dom] += 1
            flagged_by: dict[str, float] = {}
            for name, thr, _ in scorers:
                s = float(model_scores[name][i])
                if s >= thr:
                    per_model_fps[name] += 1
                    flagged_by[name] = round(s, 5)
            if flagged_by:
                # Keep original schema intact so 02_generate_mirrors.py consumes it directly.
                out_rec = {**rec, "mined_scores": flagged_by}
                fps_by_domain[dom].append(out_rec)

        total_scored += len(chunk)
        pbar.update(len(chunk))
    pbar.close()

    # Cap each domain uniformly at random (Pangram Algorithm 1) so no domain dominates.
    rng = random.Random(args.seed)
    harvested: list[dict] = []
    by_domain_summary: dict[str, dict] = {}
    for dom in sorted(per_domain_scored):
        dom_fps = fps_by_domain[dom]
        raw_n = len(dom_fps)
        if raw_n > args.cap_per_domain:
            rng.shuffle(dom_fps)
            kept = dom_fps[: args.cap_per_domain]
        else:
            kept = dom_fps
        harvested.extend(kept)
        by_domain_summary[dom] = {
            "scored": per_domain_scored[dom],
            "raw_fps": raw_n,
            "raw_fpr": round(raw_n / max(1, per_domain_scored[dom]), 5),
            "kept": len(kept),
        }

    rng.shuffle(harvested)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in harvested:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.samples and harvested:
        write_samples_md(args.samples, harvested, per_domain=2)

    elapsed = round(time.time() - t0, 1)
    est_mirror_cost = round(len(harvested) * 0.37 / 1000.0, 2)
    report = {
        "total_scored": total_scored,
        "threshold_key": args.threshold_key,
        "cap_per_domain": args.cap_per_domain,
        "per_model_fps": dict(per_model_fps),
        "total_union_fps_raw": sum(v["raw_fps"] for v in by_domain_summary.values()),
        "total_harvested": len(harvested),
        "est_mirror_cost_usd": est_mirror_cost,
        "elapsed_seconds": elapsed,
        "by_domain": by_domain_summary,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))

    print(f"\n=== Mining Summary ({elapsed}s) ===")
    print(f"Scored: {total_scored:,} docs | Union FPs (raw): {report['total_union_fps_raw']:,} | Harvested: {len(harvested):,}")
    print(f"Per-model FPs: {dict(per_model_fps)}")
    print(f"Estimated Round 1 mirror cost (@ $0.37/1k): ~${est_mirror_cost:.2f}")
    print(f"\n{'domain':12s} {'scored':>8s} {'raw_fps':>8s} {'raw_fpr':>8s} {'kept':>7s}")
    for dom, s in by_domain_summary.items():
        print(f"{dom:12s} {s['scored']:8d} {s['raw_fps']:8d} {s['raw_fpr']:8.5f} {s['kept']:7d}")
    print(f"\nSaved harvested hard negatives to {args.out}")


if __name__ == "__main__":
    main()
