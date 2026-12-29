"""Step 6a: Benchmark on Pangram's public `pangram/editlens_iclr` dataset.

Evaluates any saved BoW or Neural detector across EditLens's three test splits 
(`test`, `test_enron`, `test_llama`):
  1. Pure Binary (`human_written` vs. `ai_generated`):
       ROC-AUC, F1, Human FPR, and per-generator recall (Claude Sonnet 4, GPT-4.1,
       Gemini 2.5 Flash, Llama) at our calibrated thresholds.
  2. AI-Edited / Co-Written (`human_written` vs. `ai_edited`):
       ROC-AUC, recall at our thresholds, and Spearman rank correlation between
       predicted P(AI) and EditLens's continuous `soft_ngrams_score`.

Usage:
  .venv/bin/python 07_eval_editlens.py \
      --models models/v3_r1_bow models/v3_r1_ft \
      --out results/eval_editlens_v3_r1.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from data_utils import normalize_text

if TYPE_CHECKING:
    import numpy as np

SPLITS = ("test", "test_enron", "test_llama")


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_mod", Path(__file__).parent / "06_evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def summarize_split(rows: list[dict], scores: np.ndarray, thresholds: dict[str, float]) -> dict:
    """Compute binary (Human vs AI), edited (Human vs AI-edited), and per-model metrics."""
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import f1_score, roc_auc_score

    types = np.array([r["text_type"] for r in rows])
    soft = np.array([float(r["soft_ngrams_score"]) for r in rows])

    is_human = types == "human_written"
    is_ai = types == "ai_generated"
    is_edit = types == "ai_edited"

    h_scores = scores[is_human]
    a_scores = scores[is_ai]
    e_scores = scores[is_edit]

    # 1. Pure binary: human_written vs. ai_generated
    bin_y = np.concatenate([np.zeros(len(h_scores)), np.ones(len(a_scores))])
    bin_s = np.concatenate([h_scores, a_scores])
    bin_auc = float(roc_auc_score(bin_y, bin_s))

    bin_by_thr = {}
    for key, thr in thresholds.items():
        fpr = float((h_scores >= thr).mean())
        rec = float((a_scores >= thr).mean())
        f1 = float(f1_score(bin_y, (bin_s >= thr).astype(int)))
        bin_by_thr[key] = {
            "threshold": round(thr, 5),
            "human_fpr": round(fpr, 5),
            "ai_recall": round(rec, 5),
            "f1": round(f1, 5),
        }

    # Per-generator breakdown on ai_generated
    ai_by_model: dict[str, list[float]] = defaultdict(list)
    for r, s in zip(rows, scores):
        if r["text_type"] == "ai_generated":
            ai_by_model[r["model"]].append(float(s))
    by_model = {
        m: {
            "n": len(v),
            **{k: round(float((np.array(v) >= thr).mean()), 5) for k, thr in thresholds.items()},
        }
        for m, v in sorted(ai_by_model.items())
    }

    # 2. Co-written / AI-edited: human_written vs. ai_edited
    ed_y = np.concatenate([np.zeros(len(h_scores)), np.ones(len(e_scores))])
    ed_s = np.concatenate([h_scores, e_scores])
    ed_auc = float(roc_auc_score(ed_y, ed_s))
    ed_by_thr = {
        key: {"threshold": round(thr, 5), "edit_recall": round(float((e_scores >= thr).mean()), 5)}
        for key, thr in thresholds.items()
    }

    # 3. Continuous edit-extent correlation across ALL examples in split
    rho = float(spearmanr(scores, soft).statistic)
    mean_p = {
        "human_written": round(float(h_scores.mean()), 4),
        "ai_edited": round(float(e_scores.mean()), 4),
        "ai_generated": round(float(a_scores.mean()), 4),
    }

    return {
        "counts": {"human": int(is_human.sum()), "ai_edited": int(is_edit.sum()), "ai_generated": int(is_ai.sum())},
        "binary_human_vs_ai": {"roc_auc": round(bin_auc, 5), "by_threshold": bin_by_thr, "by_model": by_model},
        "edited_human_vs_edit": {"roc_auc": round(ed_auc, 5), "by_threshold": ed_by_thr},
        "spearman_vs_soft_ngrams": round(rho, 5),
        "mean_p_ai": mean_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot evaluation on pangram/editlens_iclr.")
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from datasets import load_dataset
    from dotenv import load_dotenv

    load_dotenv(".env")
    eval_mod = _load_eval_module()

    datasets_by_split = {}
    for sp in args.splits:
        ds = load_dataset("pangram/editlens_iclr", split=sp)
        rows = list(ds)
        texts = [normalize_text(r["text"]) for r in rows]
        datasets_by_split[sp] = (rows, texts)
        print(f"Loaded editlens_iclr/{sp}: {len(rows):,} docs")

    results: dict[str, dict] = {}
    for mdir in args.models:
        meta = json.loads((mdir / "meta.json").read_text())
        thresholds = meta["thresholds"]
        name = mdir.name
        results[name] = {"model_type": meta["model_type"], "splits": {}}
        print(f"\n=== Zero-shot EditLens Eval: {name} ({meta['model_type']}) ===")

        for sp in args.splits:
            rows, texts = datasets_by_split[sp]
            scores = eval_mod.score_texts(mdir, texts, batch_size=args.batch_size, device_arg=args.device)
            summary = summarize_split(rows, scores, thresholds)
            results[name]["splits"][sp] = summary

            b = summary["binary_human_vs_ai"]
            e = summary["edited_human_vs_edit"]
            t05 = b["by_threshold"]["thr_0.5"]
            t001 = b["by_threshold"]["fpr_0.001"]
            print(
                f"  [{sp:10s}] Binary AUC={b['roc_auc']:.4f} | "
                f"@0.5: FPR={t05['human_fpr']:.4f} Rec={t05['ai_recall']:.4f} F1={t05['f1']:.4f} | "
                f"@0.1%cal: FPR={t001['human_fpr']:.4f} Rec={t001['ai_recall']:.4f}"
            )
            print(
                f"               Edited AUC={e['roc_auc']:.4f} | "
                f"EditRec@0.5={e['by_threshold']['thr_0.5']['edit_recall']:.4f} | "
                f"Spearman(soft_ngrams)={summary['spearman_vs_soft_ngrams']:.4f} | "
                f"mean P(AI): H={summary['mean_p_ai']['human_written']:.3f} "
                f"E={summary['mean_p_ai']['ai_edited']:.3f} A={summary['mean_p_ai']['ai_generated']:.3f}"
            )
            for m, mv in b["by_model"].items():
                print(f"                 {m:28s} (n={mv['n']:4d}) rec@0.5={mv['thr_0.5']:.4f}  rec@0.1%cal={mv['fpr_0.001']:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved EditLens benchmark report to {args.out}")


if __name__ == "__main__":
    main()
