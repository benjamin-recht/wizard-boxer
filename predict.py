"""Step 7: CLI inference for any detector trained with this tutorial repo.

Works with any saved checkpoint produced by `03_train_bow.py` (`bow`) or
`04_train_neural.py` (`neural-frozen`, `neural-finetune`).

Usage:
  .venv/bin/python predict.py --model models/r1_ft --file essay.txt
  .venv/bin/python predict.py --model models/r1_bow models/r1_ft --text "Paste text here..."
  pbpaste | .venv/bin/python predict.py --model models/r1_ft
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from data_utils import normalize_text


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Score text with one or more trained detectors.")
    ap.add_argument("--model", type=Path, nargs="+", required=True, help="Saved model directory (e.g. models/r1_ft)")
    ap.add_argument("--file", type=Path, default=None, help="Path to a UTF-8 text file to score")
    ap.add_argument("--text", type=str, default=None, help="Inline text string to score")
    ap.add_argument("--operating-point", choices=["fpr_0.001", "fpr_0.01", "thr_0.5"], default="fpr_0.001")
    ap.add_argument("--threshold", type=float, default=None, help="Manual probability threshold override")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    raw = read_input_text(args.file, args.text)
    text = normalize_text(raw)
    n_words = len(text.split())
    if n_words == 0:
        raise SystemExit("Input text is empty.")

    eval_mod = _load_eval_module()
    results = []
    for mdir in args.model:
        meta = json.loads((mdir / "meta.json").read_text())
        thr = args.threshold if args.threshold is not None else float(meta["thresholds"][args.operating_point])
        p_ai = float(eval_mod.score_texts(mdir, [text], batch_size=1, device_arg=args.device)[0])
        results.append({
            "model": str(mdir),
            "model_type": meta["model_type"],
            "p_ai": round(p_ai, 5),
            "threshold": round(thr, 5),
            "verdict": "AI" if p_ai >= thr else "HUMAN",
        })

    payload: dict = {"n_words": n_words, "predictions": results}
    if len(results) >= 2:
        avg_p = sum(r["p_ai"] for r in results) / len(results)
        ens_thr = args.threshold if args.threshold is not None else 0.5
        payload["ensemble_mean"] = {
            "p_ai": round(avg_p, 5),
            "threshold": round(ens_thr, 5),
            "verdict": "AI" if avg_p >= ens_thr else "HUMAN",
        }

    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(f"Words: {n_words}")
    if n_words < 50:
        print("Warning: detector was trained on passages of 50+ words; short texts have higher variance.")
    for r in results:
        print(f"  [{r['model']}] P(AI) = {r['p_ai']:.4f}  -> {r['verdict']:5s}  (threshold={r['threshold']:.4f})")
    if "ensemble_mean" in payload:
        e = payload["ensemble_mean"]
        print(f"  [mean ensemble] P(AI) = {e['p_ai']:.4f}  -> {e['verdict']:5s}  (threshold={e['threshold']:.4f})")


if __name__ == "__main__":
    main()
