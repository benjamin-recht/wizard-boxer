"""Step 9: NBER/PDF Artifact Stress Test for AI Text Detectors.

Verifies that a detector does not collapse when clean AI-generated passages
contain realistic PDF-extracted academic artifacts:
  - Inline author-year citations (`(Acemoglu and Restrepo, 2020; Autor et al., 2019)`)
  - Table, Figure, and Section references (`Table 2, Column 3`, `Figure 1, Panel A`)
  - Trailing footnote digits stuck onto punctuation (`.12 `)
  - Broken PDF hyphens (`inter- temporal` and `deregu-\nlation`)
  - Inline math / regression notation (`Y_it = alpha_i + gamma_t + beta * X_it + eps_it`)
  - Hard 12-word PyMuPDF single-newline wrapping (`\n`)

Usage:
  .venv/bin/python 09_stress_test_pdf.py \
      --models models/v2_r2_ft models/v3_r0_ft models/v3_r0_bow \
      --ai-sources data/mirrors/frontier_eval.jsonl data/mirrors_v2/r0_dev_fresh.jsonl \
      --out results/stress_test_pdf_v3.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_mod", Path(__file__).parent / "06_evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wrap_pdf(text: str, width_words: int = 12) -> str:
    words = text.split()
    return "\n".join(" ".join(words[i : i + width_words]) for i in range(0, len(words), width_words))


def inject_nber_artifacts(text: str, wrapped: bool = False) -> str:
    """Inject realistic NBER PDF citations, tables, footnotes, hyphens, and inline math."""
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    cites = [
        " (Acemoglu and Restrepo, 2020)",
        " (see Table 2, Column 3)",
        " (Autor, Dorn, and Hanson, 2013; Bloom et al., 2019)",
        " (Figure 1, Panel A)",
        " (Chetty et al., 2014; Hendren and Sprung-Keyser, 2020)",
        " (Section 3.2 and Appendix Table A.4)",
    ]
    out: list[str] = []
    for i, st in enumerate(sents):
        if i % 2 == 0 and st.endswith("."):
            st = st[:-1] + cites[(i // 2) % len(cites)] + "."
        if i % 3 == 1 and st.endswith("."):
            st = st + str(i + 2)
        out.append(st)
    words = " ".join(out).split()
    for i in range(20, len(words), 40):
        if len(words[i]) > 9 and words[i].isalpha():
            words[i] = words[i][:5] + ("-\n" if wrapped else "- ") + words[i][5:]
    if len(words) > 60:
        words.insert(60, "Specifically, Y_it = alpha_i + gamma_t + beta * Treat_it + eps_it (beta = -0.042, SE = 0.011).")
    joined = " ".join(words)
    return wrap_pdf(joined, 12) if wrapped else joined


def load_ai_texts(paths: list[Path], limit: int) -> list[str]:
    texts: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("mode", "fresh") == "edit":
                    continue
                t = (rec.get("text") or "").strip()
                if len(t.split()) >= 100:
                    texts.append(t)
                if limit > 0 and len(texts) >= limit:
                    return texts
    return texts


def main() -> None:
    ap = argparse.ArgumentParser(description="Stress-test detectors against NBER/PDF surface artifacts.")
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--ai-sources", type=Path, nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ev = _load_eval_module()
    texts = load_ai_texts(args.ai_sources, limit=args.limit)
    if not texts:
        raise SystemExit("No AI texts found in --ai-sources.")
    print(f"Loaded {len(texts)} clean AI passages for NBER/PDF stress test.")

    variants = {
        "clean_raw": texts,
        "pdf_wrapped_12w": [wrap_pdf(t, 12) for t in texts],
        "nber_artifacts_flat": [inject_nber_artifacts(t, wrapped=False) for t in texts],
        "nber_artifacts_wrapped": [inject_nber_artifacts(t, wrapped=True) for t in texts],
    }

    report: dict[str, dict] = {"n_passages": len(texts), "models": {}}
    for mdir in args.models:
        meta = json.loads((mdir / "meta.json").read_text())
        thrs = meta["thresholds"]
        mres: dict[str, dict] = {}
        print(f"\n=== {mdir.name} ({meta['model_type']}) ===")
        for vname, vtexts in variants.items():
            scores = ev.score_texts(mdir, vtexts, batch_size=args.batch_size, device_arg=args.device)
            row = {
                "median": round(float(np.median(scores)), 5),
                "mean": round(float(np.mean(scores)), 5),
                "p10": round(float(np.percentile(scores, 10)), 5),
                "recall_0.5": round(float((scores >= 0.5).mean()), 5),
                "recall_0.001": round(float((scores >= float(thrs["fpr_0.001"])).mean()), 5),
                "recall_0.0001": round(float((scores >= float(thrs.get("fpr_0.0001", 0.99))).mean()), 5),
            }
            mres[vname] = row
            print(
                f"  {vname:24s} | med={row['median']:.4f}  p10={row['p10']:.4f}  "
                f"rec@0.5={100*row['recall_0.5']:5.1f}%  rec@0.01%={100*row['recall_0.0001']:5.1f}%"
            )
        report["models"][mdir.name] = mres

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved PDF stress test report to {args.out}")


if __name__ == "__main__":
    main()
