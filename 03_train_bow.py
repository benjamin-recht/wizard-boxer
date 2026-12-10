"""Step 3a: Bag-of-Words AI text detector (Word 1-2g + Char 3-5g TF-IDF + Logistic Regression).

An old-school linear baseline for AI text detection. LLMs leave distinct
lexical and punctuation fingerprints even when writing on the exact same topic
as a human. Combining two complementary TF-IDF views:
  1. Word 1-2 grams    - captures vocabulary preferences and phrasal habits
                         (e.g., "delve", "it's worth noting", "not only ... but").
  2. Char_wb 3-5 grams - captures punctuation adjacency, morphology, contractions,
                         em-dashes, and capitalization rhythm that word tokens miss.

Trains an L2-regularized Logistic Regression classifier with a two-round
coarse-to-fine `C` sweep on `dev` (selecting by recall at 0.1% FPR, tie-broken
by 1% FPR recall and ROC-AUC) and calibrates dev-set FPR thresholds (1%, 0.1%,
0.01%). Supports `--mask-digits`, `--collapse-whitespace` (PDF hyphen/footnote
cleanup), and `--min-soft-label` (default 0.55 to drop very light edits).
Runs in seconds on small pilots and ~1 hour on full ~69k-pair CPU sweeps
(faster when narrowing `--C-min`/`--C-max`/`--coarse-points`/`--fine-points`).

Usage:
  .venv/bin/python 03_train_bow.py --mask-digits --collapse-whitespace \
      --train-human data/splits_v2/train.jsonl \
      --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl \
      --dev-human data/splits_v2/dev.jsonl \
      --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
      --out models/v3_r1_bow
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

from data_utils import calibrate_thresholds, load_jsonl, load_paired_dataset


# Default log-spaced regularization sweep range and grid pitch (points per round).
DEFAULT_C_MIN = 0.01
DEFAULT_C_MAX = 1000.0
DEFAULT_COARSE_POINTS = 9   # Round 1 points across [C_min, C_max]
DEFAULT_FINE_POINTS = 9     # Round 2 interior points strictly inside (lo, hi)
MAX_BRACKET_EXPANSIONS = 2  # Max 10x outward steps if an endpoint wins Round 1


@dataclass
class EvalResult:
    """Result of fitting LogisticRegression at one regularization value C."""
    C: float
    clf: LogisticRegression
    n_iter: int
    dev_auc: float
    thresholds: dict[str, float]
    dev_metrics: dict[str, dict]

    @property
    def score_key(self) -> tuple[float, float, float]:
        """Selection criterion: recall at 0.1% FPR, tie-broken by 1% FPR recall, then AUC."""
        return (
            self.dev_metrics["fpr_0.001"]["dev_recall"],
            self.dev_metrics["fpr_0.01"]["dev_recall"],
            self.dev_auc,
        )

    @property
    def summary_row(self) -> dict:
        return {
            "C": round(float(self.C), 6),
            "n_iter": self.n_iter,
            "dev_auc": round(self.dev_auc, 5),
            "recall_at_0.01_fpr": self.dev_metrics["fpr_0.01"]["dev_recall"],
            "recall_at_0.001_fpr": self.dev_metrics["fpr_0.001"]["dev_recall"],
        }


def build_features(
    min_df_word: int = 3,
    min_df_char: int = 5,
    max_word_features: int | None = None,
    max_char_features: int | None = None,
) -> FeatureUnion:
    """Construct the combined [Word + Char TF-IDF] feature extractor.

    Key design choices:
      - `lowercase=False` for char n-grams: capitalization & sentence-start rhythm may
        carry real stylistic signal (e.g., casual lowercase human reviews vs. polished AI).
      - `sublinear_tf=True`: replaces raw count `tf` with `1 + log(tf)` so repeating
        one topic word 10 times does not drown out subtle stylistic cues.
      - `analyzer="char_wb"`: character n-grams inside word boundaries (plus spaces
        around punctuation) keeps the vocabulary compact while capturing morphology.
      - `max_*_features=None` by default: let `min_df` and L2 regularization (`C`)
        control model capacity rather than truncating features at an arbitrary cutoff.
    """
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=min_df_word,
            max_features=max_word_features,
            sublinear_tf=True,
            strip_accents=None,
            token_pattern=r"(?u)\b\w+\b",
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=min_df_char,
            max_features=max_char_features,
            lowercase=False,
            sublinear_tf=True,
        )),
    ])


def evaluate_c(
    c_val: float,
    X_train,
    train_y: np.ndarray,
    X_dev_h,
    X_dev_a,
    dev_y_true: np.ndarray,
) -> EvalResult:
    """Fit L2 LogisticRegression at one C and score it on the fixed dev holdout."""
    clf = LogisticRegression(
        C=c_val, solver="lbfgs", tol=1e-6, max_iter=2000, random_state=1337
    )
    clf.fit(X_train, train_y)

    dev_h_scores = clf.predict_proba(X_dev_h)[:, 1]
    dev_a_scores = clf.predict_proba(X_dev_a)[:, 1]
    thresholds = calibrate_thresholds(dev_h_scores, target_fprs=(0.01, 0.001, 0.0001))
    dev_auc = float(roc_auc_score(dev_y_true, np.concatenate([dev_h_scores, dev_a_scores])))
    dev_metrics = {
        key: {
            "threshold": round(thr, 5),
            "dev_fpr": round(float((dev_h_scores >= thr).mean()), 5),
            "dev_recall": round(float((dev_a_scores >= thr).mean()), 5),
        }
        for key, thr in thresholds.items()
    }
    return EvalResult(
        C=c_val,
        clf=clf,
        n_iter=int(clf.n_iter_[0]),
        dev_auc=dev_auc,
        thresholds=thresholds,
        dev_metrics=dev_metrics,
    )


def run_grid(
    label: str,
    grid: list[float],
    X_train,
    train_y: np.ndarray,
    X_dev_h,
    X_dev_a,
    dev_y_true: np.ndarray,
    cache: dict[float, EvalResult],
) -> tuple[list[dict], float]:
    """Evaluate a list of C values (reusing cached fits) and return (rows, winner_C)."""
    print(f"{label} over {[round(c, 4) for c in grid]} on dev ({X_dev_h.shape[0]:,} human / {X_dev_a.shape[0]:,} AI):")
    rows: list[dict] = []
    best_res: EvalResult | None = None
    for c_val in grid:
        key_c = round(float(c_val), 6)
        if key_c not in cache:
            cache[key_c] = evaluate_c(c_val, X_train, train_y, X_dev_h, X_dev_a, dev_y_true)
        res = cache[key_c]
        row = res.summary_row
        rows.append(row)
        print(
            f"  C={c_val:9.4g}  iter={res.n_iter:4d}  dev_auc={row['dev_auc']:.4f}  "
            f"rec@1%FPR={row['recall_at_0.01_fpr']:.4f}  rec@0.1%FPR={row['recall_at_0.001_fpr']:.4f}"
        )
        if best_res is None or res.score_key > best_res.score_key:
            best_res = res
    assert best_res is not None
    return rows, best_res.C


def tune_C(
    coarse_grid: list[float],
    fine_points: int,
    X_train,
    train_y: np.ndarray,
    X_dev_h,
    X_dev_a,
    dev_y_true: np.ndarray,
) -> tuple[EvalResult, dict[str, list[dict]]]:
    """Two-round coarse-to-fine C sweep on the fixed dev holdout.

    Round 1 evaluates `coarse_grid`. If an endpoint wins, expands 10x outward up to
    MAX_BRACKET_EXPANSIONS times until the winner is interior. Round 2 evaluates
    `fine_points` log-spaced values strictly inside the winning bracket (lo, hi).
    """
    grid = sorted(set(coarse_grid))
    cache: dict[float, EvalResult] = {}

    coarse_rows, winner = run_grid("Round 1 (coarse C sweep)", grid, X_train, train_y, X_dev_h, X_dev_a, dev_y_true, cache)

    if len(grid) >= 2:
        winner_key = cache[round(float(winner), 6)].score_key
        for _ in range(MAX_BRACKET_EXPANSIONS):
            if winner == grid[0]:
                next_c = grid[0] / 10.0
                grid.insert(0, next_c)
            elif winner == grid[-1]:
                next_c = grid[-1] * 10.0
                grid.append(next_c)
            else:
                break
            extra_rows, _ = run_grid("Round 1 (bracket expansion)", [next_c], X_train, train_y, X_dev_h, X_dev_a, dev_y_true, cache)
            coarse_rows.extend(extra_rows)
            next_key = cache[round(float(next_c), 6)].score_key
            if next_key > winner_key:
                winner_key = next_key
                winner = next_c
            else:
                break
        if winner in (grid[0], grid[-1]):
            print(f"Note: winner stayed at boundary C={winner:g} after {MAX_BRACKET_EXPANSIONS} expansions; refining inward.")

    fine_rows: list[dict] = []
    if len(grid) >= 2 and fine_points > 0:
        idx = grid.index(winner)
        lo = grid[max(0, idx - 1)]
        hi = grid[min(len(grid) - 1, idx + 1)]
        fine_grid = [
            float(c) for c in np.geomspace(lo, hi, fine_points + 2)[1:-1]
            if round(float(c), 6) not in cache
        ]
        if fine_grid:
            fine_rows, _ = run_grid(
                f"Round 2 (fine C sweep, strictly inside {lo:g}..{hi:g})",
                fine_grid, X_train, train_y, X_dev_h, X_dev_a, dev_y_true, cache,
            )

    best = max(cache.values(), key=lambda res: res.score_key)
    return best, {"coarse": coarse_rows, "fine": fine_rows}


def top_weighted_features(pipe: Pipeline, k: int = 12) -> dict[str, list[tuple[str, float]]]:
    """Inspect the strongest positive (AI) and negative (Human) features.

    Always eyeball the top weights. If formatting artifacts or dataset-specific tokens
    appear, the detector is taking a shortcut instead of learning style.
    """
    union: FeatureUnion = pipe.named_steps["features"]
    weights = pipe.named_steps["clf"].coef_[0]

    names: list[str] = []
    for prefix, vec in union.transformer_list:
        names.extend(f"{prefix}:{tok}" for tok in vec.get_feature_names_out())

    top_ai_idx = np.argsort(weights)[-k:][::-1]
    top_hu_idx = np.argsort(weights)[:k]
    return {
        "top_ai": [(names[i], round(float(weights[i]), 3)) for i in top_ai_idx],
        "top_human": [(names[i], round(float(weights[i]), 3)) for i in top_hu_idx],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Bag-of-Words (Word + Char TF-IDF + LR) detector.")
    ap.add_argument("--train-human", type=Path, nargs="+", required=True)
    ap.add_argument("--train-mirrors", type=Path, nargs="+", required=True)
    ap.add_argument("--dev-human", type=Path, nargs="+", required=True)
    ap.add_argument("--dev-mirrors", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output model directory")
    ap.add_argument("--max-pairs", type=int, default=None, help="Optional cap on training pairs (for scaling curves)")
    ap.add_argument("--mask-digits", action="store_true", help="Replace digits with 0 to prevent year/vintage shortcuts")
    ap.add_argument("--collapse-whitespace", action="store_true", help="Normalize PDF hyphens/footnotes and collapse whitespace")
    ap.add_argument("--min-soft-label", type=float, default=0.55, help="Drop very light edit mirrors below this score")
    ap.add_argument("--C-min", type=float, default=DEFAULT_C_MIN, help="Lower bound of Round 1 log-spaced C grid")
    ap.add_argument("--C-max", type=float, default=DEFAULT_C_MAX, help="Upper bound of Round 1 log-spaced C grid")
    ap.add_argument("--coarse-points", type=int, default=DEFAULT_COARSE_POINTS, help="Number of points in Round 1 grid")
    ap.add_argument("--fine-points", type=int, default=DEFAULT_FINE_POINTS, help="Number of interior points in Round 2 grid")
    ap.add_argument("--C-grid", type=float, nargs="+", default=None, help="Explicit Round 1 C values (overrides --C-min/max/coarse-points)")
    ap.add_argument("--max-word-features", type=int, default=None, help="Optional cap on word TF-IDF vocab size")
    ap.add_argument("--max-char-features", type=int, default=None, help="Optional cap on char TF-IDF vocab size")
    args = ap.parse_args()

    t0 = time.time()
    train_texts, train_y, _ = load_paired_dataset(
        args.train_human, args.train_mirrors, max_pairs=args.max_pairs,
        mask_digits=args.mask_digits, soft_labels=False, min_soft_label=args.min_soft_label,
        collapse_whitespace=args.collapse_whitespace,
    )
    n_pairs = len(train_texts) // 2
    print(f"Training BoW detector on {len(train_texts):,} docs ({n_pairs:,} pairs, mask_digits={args.mask_digits}, collapse_ws={args.collapse_whitespace})...")

    # For tiny pilots (<1000 pairs), lower min_df slightly so features are not pruned away.
    min_df_word = 2 if n_pairs < 1000 else 3
    min_df_char = 3 if n_pairs < 1000 else 5
    features = build_features(
        min_df_word=min_df_word,
        min_df_char=min_df_char,
        max_word_features=args.max_word_features,
        max_char_features=args.max_char_features,
    )

    # Fit TF-IDF once on train, then reuse the sparse matrices across the C sweep.
    X_train = features.fit_transform(train_texts)
    dev_human_docs = [d for p in args.dev_human for d in load_jsonl(p, mask_digits=args.mask_digits, collapse_whitespace=args.collapse_whitespace)]
    dev_ai_docs = [d for p in args.dev_mirrors for d in load_jsonl(p, mask_digits=args.mask_digits, collapse_whitespace=args.collapse_whitespace)]
    X_dev_h = features.transform([d["text"] for d in dev_human_docs])
    X_dev_a = features.transform([d["text"] for d in dev_ai_docs])
    dev_y_true = np.concatenate([np.zeros(X_dev_h.shape[0]), np.ones(X_dev_a.shape[0])])

    coarse_grid = args.C_grid if args.C_grid is not None else [float(c) for c in np.geomspace(args.C_min, args.C_max, args.coarse_points)]
    best, c_sweep = tune_C(coarse_grid, args.fine_points, X_train, train_y, X_dev_h, X_dev_a, dev_y_true)
    pipe = Pipeline([("features", features), ("clf", best.clf)])

    top_feats = top_weighted_features(pipe, k=12)
    elapsed = round(time.time() - t0, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.out / "pipeline.joblib")
    meta = {
        "model_type": "bow",
        "mask_digits": args.mask_digits,
        "collapse_whitespace": args.collapse_whitespace,
        "min_soft_label": args.min_soft_label,
        "n_train_pairs": n_pairs,
        "n_features": int(best.clf.coef_.shape[1]),
        "C": round(float(best.C), 6),
        "c_sweep": c_sweep,
        "train_seconds": elapsed,
        "dev_auc": round(best.dev_auc, 5),
        "thresholds": best.thresholds,
        "dev_metrics": best.dev_metrics,
        "top_features": top_feats,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nSelected C={best.C:.4g} | Done in {elapsed}s | Features: {meta['n_features']:,} | Dev ROC-AUC: {best.dev_auc:.4f}")
    for key, m in best.dev_metrics.items():
        print(f"  {key:10s}  thr={m['threshold']:.4f}  dev_fpr={m['dev_fpr']:.5f}  dev_recall={m['dev_recall']:.4f}")
    print("\nTop AI-leaning features:   ", [f for f, _ in top_feats["top_ai"][:8]])
    print("Top Human-leaning features:", [f for f, _ in top_feats["top_human"][:8]])
    print(f"Saved model to {args.out}/")


if __name__ == "__main__":
    main()
