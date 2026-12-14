"""Step 3c / Step 6: Evaluation Suite for AI Detectors.

Evaluates any saved `bow`, `neural-frozen`, `neural-finetune`, or `causal-lora`
checkpoint (automatically reading `mask_digits`, `collapse_whitespace`, and calibrated
thresholds from `meta.json`) across four core axes (Pangram paper Sec 5):
  1. Golden-holdout FPR - measured on untouched pre-Nov-2022 human documents
     that were NEVER trained on and NEVER mined.
  2. Per-domain FPR & ESL fairness - verify the detector does not penalize
     non-native English student writers (`esl`) or specific domains.
  3. Recall & ROC-AUC across all saved thresholds (0.5, 1% FPR, 0.1% FPR, and
     0.01% FPR) on:
       - In-roster held-out AI mirrors (`--ai-eval`)
       - Unseen-generator AI mirrors (`--ai-heldout`, e.g. Kimi-K3.1-Pro)
  4. Out-of-distribution (OOD) FPR on untouched Enron emails (`--ood`).

(For zero-shot evaluation on Pangram's public `pangram/editlens_iclr` dataset,
see `07_eval_editlens.py`.)

Usage:
  .venv/bin/python 06_evaluate.py \
      --model models/v3_r1_ft \
      --golden data/splits_v2/golden.jsonl --golden-limit 0 \
      --ai-eval data/mirrors_v2/r0_dev_fresh.jsonl \
      --ai-heldout data/mirrors_v2/r0_heldout_fresh.jsonl \
      --ood data/splits_v2/ood.jsonl --ood-limit 0 \
      --out results/eval_v3_r1_ft_full.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from data_utils import load_jsonl, normalize_text


def _load_neural_module():
    """Import helpers from `04_train_neural.py` only when scoring a neural model."""
    spec = importlib.util.spec_from_file_location("train_neural", Path(__file__).parent / "04_train_neural.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_texts(model_dir: Path, texts: list[str], batch_size: int = 32, device_arg: str = "auto") -> np.ndarray:
    """Unified scorer: works identically for `bow`, `neural-frozen`, `neural-finetune`, and `causal-lora`."""
    meta = json.loads((model_dir / "meta.json").read_text())
    mtype = meta["model_type"]
    mask_digits = bool(meta.get("mask_digits", False))
    cw = bool(meta.get("collapse_whitespace", False))
    norm_texts = [normalize_text(t, mask_digits=mask_digits, collapse_whitespace=cw) for t in texts]

    if mtype == "bow":
        pipe = joblib.load(model_dir / "pipeline.joblib")
        return pipe.predict_proba(norm_texts)[:, 1]

    import torch
    from transformers import AutoTokenizer

    nm = _load_neural_module()
    device = nm.pick_device(device_arg)
    backbone = meta["backbone"]
    max_len = int(meta.get("max_length", 512))

    if mtype == "neural-frozen":
        from transformers import AutoModel
        clf = joblib.load(model_dir / "probe.joblib")
        tokenizer = AutoTokenizer.from_pretrained(backbone)
        encoder = AutoModel.from_pretrained(backbone).to(device)
        emb = nm.extract_embeddings(encoder, tokenizer, norm_texts, device, max_length=max_len, batch_size=batch_size)
        return clf.predict_proba(emb)[:, 1]

    if mtype == "neural-finetune":
        tokenizer = AutoTokenizer.from_pretrained(backbone)
        model = nm.BinaryTextDetector(backbone).to(device)
        model.load_state_dict(torch.load(model_dir / "weights.pt", map_location=device, weights_only=True))
        return nm.predict_finetuned(model, tokenizer, norm_texts, device, max_length=max_len, batch_size=batch_size)

    if mtype == "causal-lora":
        model, tokenizer = nm.load_causal_lora(model_dir, meta, device)
        return nm.predict_causal_lora(model, tokenizer, norm_texts, device, max_length=max_len, batch_size=batch_size)

    raise ValueError(f"Unknown model_type: {mtype}")


def eval_human_split(docs: list[dict], scores: np.ndarray, thresholds: dict[str, float]) -> dict:
    """Compute overall FPR and per-domain FPR breakdown."""
    n = len(scores)
    by_thr = {}
    for key, thr in thresholds.items():
        fp = int((scores >= thr).sum())
        by_thr[key] = {"threshold": round(thr, 5), "fp": fp, "fpr": round(fp / max(1, n), 6)}

    dom_scores: dict[str, list[float]] = defaultdict(list)
    for d, s in zip(docs, scores):
        dom_scores[d["domain"]].append(float(s))

    by_dom = {}
    for dom in sorted(dom_scores):
        arr = np.array(dom_scores[dom])
        by_dom[dom] = {
            "n": len(arr),
            **{key: round(float((arr >= thr).mean()), 5) for key, thr in thresholds.items()},
        }
    return {"n_docs": n, "by_threshold": by_thr, "by_domain": by_dom}


def eval_ai_split(docs: list[dict], scores: np.ndarray, human_scores: np.ndarray, thresholds: dict[str, float]) -> dict:
    """Compute AI recall at each calibrated threshold, ROC-AUC, and per-model breakdown."""
    y_true = np.concatenate([np.zeros(len(human_scores)), np.ones(len(scores))])
    auc = float(roc_auc_score(y_true, np.concatenate([human_scores, scores])))

    by_thr = {
        key: {"threshold": round(thr, 5), "recall": round(float((scores >= thr).mean()), 5)}
        for key, thr in thresholds.items()
    }
    by_model_scores: dict[str, list[float]] = defaultdict(list)
    for d, s in zip(docs, scores):
        by_model_scores[d.get("model", "unknown")].append(float(s))

    by_model = {}
    for m in sorted(by_model_scores):
        arr = np.array(by_model_scores[m])
        by_model[m] = {
            "n": len(arr),
            **{key: round(float((arr >= thr).mean()), 5) for key, thr in thresholds.items()},
        }
    return {"n_docs": len(scores), "roc_auc": round(auc, 5), "by_threshold": by_thr, "by_model": by_model}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate any saved BoW or Neural detector.")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--golden-limit", type=int, default=10_000, help="0 = all")
    ap.add_argument("--ai-eval", type=Path, nargs="+", required=True, help="In-roster held-out AI mirrors")
    ap.add_argument("--ai-heldout", type=Path, nargs="+", default=None, help="Unseen-generator AI mirrors")
    ap.add_argument("--ood", type=Path, default=None, help="OOD human split (Enron email)")
    ap.add_argument("--ood-limit", type=int, default=5_000, help="0 = all")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta = json.loads((args.model / "meta.json").read_text())
    thresholds: dict[str, float] = meta["thresholds"]

    g_lim = None if args.golden_limit <= 0 else args.golden_limit
    o_lim = None if args.ood_limit <= 0 else args.ood_limit
    golden_docs = load_jsonl(args.golden, limit=g_lim)
    ai_eval_docs = [d for p in args.ai_eval for d in load_jsonl(p)]

    print(f"=== Evaluating {args.model} ({meta['model_type']}) ===")
    golden_scores = score_texts(args.model, [d["text"] for d in golden_docs], args.batch_size, args.device)
    ai_eval_scores = score_texts(args.model, [d["text"] for d in ai_eval_docs], args.batch_size, args.device)

    report: dict = {
        "model_dir": str(args.model),
        "model_type": meta["model_type"],
        "n_train_pairs": meta.get("n_train_pairs"),
        "golden": eval_human_split(golden_docs, golden_scores, thresholds),
        "ai_in_roster": eval_ai_split(ai_eval_docs, ai_eval_scores, golden_scores, thresholds),
    }

    if args.ai_heldout:
        held_docs = [d for p in args.ai_heldout if p.exists() for d in load_jsonl(p)]
        if held_docs:
            held_scores = score_texts(args.model, [d["text"] for d in held_docs], args.batch_size, args.device)
            report["ai_unseen_generators"] = eval_ai_split(held_docs, held_scores, golden_scores, thresholds)

    if args.ood and args.ood.exists():
        ood_docs = load_jsonl(args.ood, limit=o_lim)
        ood_scores = score_texts(args.model, [d["text"] for d in ood_docs], args.batch_size, args.device)
        report["ood"] = eval_human_split(ood_docs, ood_scores, thresholds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    # Print a crisp, scannable console summary.
    print(f"\nGolden holdout (n={report['golden']['n_docs']:,}):")
    for k, v in report["golden"]["by_threshold"].items():
        print(f"  {k:10s} thr={v['threshold']:.4f}  FPR={v['fpr']:.5f}  (fp={v['fp']})")

    print(f"\nIn-roster AI recall (n={report['ai_in_roster']['n_docs']:,}, ROC-AUC={report['ai_in_roster']['roc_auc']:.4f}):")
    for k, v in report["ai_in_roster"]["by_threshold"].items():
        print(f"  {k:10s} recall={v['recall']:.4f}")

    if "ai_unseen_generators" in report:
        ug = report["ai_unseen_generators"]
        print(f"\nUnseen-generator recall (n={ug['n_docs']:,}, ROC-AUC={ug['roc_auc']:.4f}):")
        for k, v in ug["by_threshold"].items():
            print(f"  {k:10s} recall={v['recall']:.4f}")
        for m, mv in ug["by_model"].items():
            print(f"    {m:35s} n={mv['n']:3d}  rec@1%FPR={mv.get('fpr_0.01', 0):.3f}  rec@0.5={mv['thr_0.5']:.3f}")

    if "ood" in report:
        print(f"\nOOD Enron email (n={report['ood']['n_docs']:,}):")
        for k, v in report["ood"]["by_threshold"].items():
            print(f"  {k:10s} FPR={v['fpr']:.5f}  (fp={v['fp']})")

    print("\nPer-domain Golden FPR (@ fpr_0.01 threshold):")
    for dom, dv in report["golden"]["by_domain"].items():
        print(f"  {dom:12s} n={dv['n']:5d}  FPR={dv.get('fpr_0.01', 0):.5f}")
    print(f"\nSaved evaluation report to {args.out}")


if __name__ == "__main__":
    main()
