"""Step 7: CLI inference with sliding-window scoring and low-FPR support.

Works with any saved checkpoint produced by `03_train_bow.py` (`bow`) or
`04_train_neural.py` (`neural-frozen`, `neural-finetune`, `causal-lora`), automatically
applying each checkpoint's `mask_digits`, `collapse_whitespace`, and calibrated
thresholds from `meta.json`. Passing 2+ `--model` directories also reports
their equal-weight mean-probability ensemble.

Long documents (>380 words) are automatically split into overlapping 300-word
windows (with the final window right-aligned so it keeps full context) so
multi-page papers are never silently truncated at 512 tokens. By default, the
`k2` rule uses the 2nd-highest window on 3+ window documents (multi-page papers,
matching Paul Goldsmith-Pinkham's high-precision paper rule) and `max` on
2-window documents (381-550 words).

Usage:
  .venv/bin/python predict.py --model models/v3_r1_ft --file paper.txt
  .venv/bin/python predict.py --model models/v3_r1_ft --file paper.txt --operating-point fpr_0.0001 --show-windows
  pbpaste | .venv/bin/python predict.py --model models/v3_r1_bow models/v3_r1_ft
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from data_utils import make_windows, normalize_text


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_mod", Path(__file__).parent / "06_evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def read_input_text(file_path: Path | None, inline_text: str | None) -> str:
    if inline_text is not None:
        return inline_text
    if file_path is not None:
        return file_path.read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide input via --file PATH, --text '...', or stdin.")


def resolve_threshold(meta: dict, op_point: str, override: float | None) -> float:
    if override is not None:
        return override
    thrs = meta.get("thresholds") or {}
    if op_point in thrs:
        return float(thrs[op_point])
    # Graceful fallback for v0.1.0 checkpoints that predate fpr_0.0001 calibration.
    if op_point == "fpr_0.0001":
        return max(0.90, float(thrs.get("fpr_0.001", 0.5)))
    return float(thrs.get("thr_0.5", 0.5))


def aggregate_windows(scores: list[float], thr: float, paper_rule: str) -> dict:
    s_sorted = sorted(scores, reverse=True)
    p_max = s_sorted[0]
    p_k2 = s_sorted[1] if len(s_sorted) >= 2 else s_sorted[0]
    p_mean = sum(scores) / len(scores)
    n_flagged = sum(1 for s in scores if s >= thr)

    if len(scores) == 1:
        p_doc = p_max
    elif paper_rule == "k2":
        # Use 2nd-highest window on 3+ window docs (multi-page papers); on 2-window docs,
        # k2 collapses to min(w1, w2), so use max over the two full-length windows instead.
        p_doc = p_k2 if len(scores) >= 3 else p_max
    elif paper_rule == "max":
        p_doc = p_max
    else:
        p_doc = p_mean

    return {
        "p_ai": round(p_doc, 5),
        "p_max": round(p_max, 5),
        "p_k2": round(p_k2, 5),
        "p_mean": round(p_mean, 5),
        "n_windows": len(scores),
        "flagged_windows": n_flagged,
        "threshold": round(thr, 5),
        "verdict": "AI" if p_doc >= thr else "HUMAN",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score text or multi-page documents with trained detectors.")
    ap.add_argument("--model", type=Path, nargs="+", required=True, help="Saved model directory (e.g. models/v2_r2_ft)")
    ap.add_argument("--file", type=Path, default=None, help="Path to a UTF-8 text file to score")
    ap.add_argument("--text", type=str, default=None, help="Inline text string to score")
    ap.add_argument("--operating-point", choices=["fpr_0.0001", "fpr_0.001", "fpr_0.01", "thr_0.5"], default="fpr_0.001")
    ap.add_argument("--threshold", type=float, default=None, help="Manual probability threshold override")
    ap.add_argument("--window-words", type=int, default=300, help="Words per sliding window for long docs")
    ap.add_argument("--window-stride", type=int, default=250, help="Word stride between windows")
    ap.add_argument("--no-window", action="store_true", help="Disable sliding windows (score as single truncated chunk)")
    ap.add_argument("--paper-rule", choices=["k2", "max", "mean"], default="k2",
                    help="Multi-window aggregation: k2 (2nd-highest on 3+ windows, max on 2; default), max, or mean")
    ap.add_argument("--show-windows", action="store_true", help="Print per-window probabilities")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    raw = read_input_text(args.file, args.text)
    # Collapse before windowing (as standalone/predict.py does): make_windows drops newlines,
    # so PDF hyphen line breaks could no longer be rejoined later in score_texts.
    pre_cw = any(json.loads((m / "meta.json").read_text()).get("collapse_whitespace", False) for m in args.model)
    base_text = normalize_text(raw, mask_digits=False, collapse_whitespace=pre_cw)
    n_words = len(base_text.split())
    if n_words == 0:
        raise SystemExit("Input text is empty.")

    if args.no_window:
        win_tuples = [(0, n_words, base_text)]
    else:
        win_tuples = make_windows(base_text, window_words=args.window_words, stride_words=args.window_stride)
    win_texts = [w[2] for w in win_tuples]

    eval_mod = _load_eval_module()
    results = []
    all_win_scores: list[list[float]] = []
    for mdir in args.model:
        meta = json.loads((mdir / "meta.json").read_text())
        thr = resolve_threshold(meta, args.operating_point, args.threshold)
        scores = [float(x) for x in eval_mod.score_texts(mdir, win_texts, batch_size=32, device_arg=args.device)]
        all_win_scores.append(scores)
        agg = aggregate_windows(scores, thr, args.paper_rule)
        rec = {"model": str(mdir), "model_type": meta["model_type"], **agg}
        if args.show_windows or args.json:
            rec["windows"] = [
                {"start_word": s, "end_word": e, "p_ai": round(p, 5)}
                for (s, e, _), p in zip(win_tuples, scores)
            ]
        results.append(rec)

    payload: dict = {"n_words": n_words, "n_windows": len(win_tuples), "paper_rule": args.paper_rule, "predictions": results}
    if len(results) >= 2:
        ens_win = [sum(ws[i] for ws in all_win_scores) / len(all_win_scores) for i in range(len(win_tuples))]
        ens_thr = args.threshold if args.threshold is not None else (0.90 if args.operating_point == "fpr_0.0001" else 0.5)
        payload["ensemble_mean"] = aggregate_windows(ens_win, ens_thr, args.paper_rule)

    if args.json:
        print(json.dumps(payload, indent=2))
        return

    win_note = f" ({len(win_tuples)} windows, rule={args.paper_rule})" if len(win_tuples) > 1 else ""
    print(f"Words: {n_words}{win_note}")
    if n_words < 50:
        print("Warning: detector was trained on passages of 50+ words; short texts have higher variance.")
    for r in results:
        extra = f"  [flagged {r['flagged_windows']}/{r['n_windows']}, max={r['p_max']:.4f}, mean={r['p_mean']:.4f}]" if r["n_windows"] > 1 else ""
        print(f"  [{r['model']}] P(AI) = {r['p_ai']:.4f}  -> {r['verdict']:5s}  (thr={r['threshold']:.4f}){extra}")
        if args.show_windows and r.get("windows"):
            for idx, w in enumerate(r["windows"], 1):
                mark = " *" if w["p_ai"] >= r["threshold"] else ""
                print(f"      win {idx:2d} (words {w['start_word']:4d}-{w['end_word']:4d}): P(AI) = {w['p_ai']:.4f}{mark}")
    if "ensemble_mean" in payload:
        e = payload["ensemble_mean"]
        print(f"  [mean ensemble] P(AI) = {e['p_ai']:.4f}  -> {e['verdict']:5s}  (thr={e['threshold']:.4f})")


if __name__ == "__main__":
    main()
