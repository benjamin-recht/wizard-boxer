"""Does adding frozen EmbeddingGemma 2 features help on matched HC3 answers?"""
import argparse
import importlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from data_utils import ELI5_BARE_URL_RE, ELI5_LINK_RE, calibrate_thresholds
from standalone import predict as wb


def normalize_v1(text):
    """Preserve the original HC3 split. The v2 cleanup changes 50-word eligibility."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = ELI5_LINK_RE.sub(r"\1", text)
    text = ELI5_BARE_URL_RE.sub("", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def first_passage(answers):
    for answer in answers:
        text = normalize_v1(answer)
        if len(text.split()) >= 50:
            return text


def load_hc3(path):
    """Deduplicate before splitting. Both answers to a question stay together."""
    seen, pairs = set(), []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            human = first_passage(row["human_answers"])
            ai = first_passage(row["chatgpt_answers"])
            if not human or not ai:
                continue
            keys = {" ".join(s.casefold().split()) for s in (row["question"], human, ai)}
            if len(keys) != 3 or seen.intersection(keys):
                continue
            seen.update(keys)
            pairs.append((row["source"], human, ai))

    domains, human, ai = zip(*pairs)
    domains = np.asarray(domains)
    pool = np.flatnonzero(domains != "finance")
    fit, rest = train_test_split(pool, test_size=0.60, random_state=42, stratify=domains[pool])
    tune, rest = train_test_split(rest, train_size=0.25, random_state=43, stratify=domains[rest])
    cal, test = train_test_split(rest, train_size=4 / 9, random_state=44, stratify=domains[rest])
    split = np.full(len(pairs), "finance", dtype=object)
    for name, indices in zip(("fit", "tune", "cal", "test"), (fit, tune, cal, test)):
        split[indices] = name

    # Re-score the same test pairs with a common HC3 formatting cue removed.
    texts = list(human + ai)
    labels = np.repeat([0, 1], len(pairs))
    split = np.tile(split, 2)
    rows = np.flatnonzero(split == "test")
    texts.extend(re.sub(r" +([.,!?])", r"\1", texts[i]) for i in rows)
    return texts, np.append(labels, labels[rows]), np.append(split, ["spacing"] * len(rows))


def wizard_scores(texts, device):
    windows, bounds = [], [0]
    for text in texts:
        windows.extend(chunk for _, _, chunk in wb.make_windows(wb.normalize_text(text)))
        bounds.append(len(windows))

    bow, _ = wb.score_bow(windows, "v2", wb.DEFAULT_CACHE_DIR)
    # Reduce padding, then restore the window order before combining scores.
    order = np.argsort([len(w) for w in windows], kind="stable")
    neural = np.empty(len(windows))
    neural[order], _ = wb.score_neural(
        [windows[i] for i in order], "v2", wb.DEFAULT_CACHE_DIR, str(device)
    )

    def k2(scores):
        # Keep full precision for fitting. The standalone CLI rounds for display.
        return np.array([scores[i] if j == i + 1 else sorted(scores[i:j])[-2]
                         for i, j in zip(bounds, bounds[1:])])

    return {"bow": k2(bow), "neural": k2(neural), "average": k2((bow + neural) / 2)}


def embed(texts, checkpoint, device, batch_size):
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = SentenceTransformer(
        checkpoint, device=str(device),
        config_kwargs={"vision_config": None, "audio_config": None},
        model_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float32},
    )
    model.max_seq_length = 8192
    # Limit padding for long answers and keep only one batch of outputs on device.
    order = np.argsort([len(text) for text in texts])[::-1]
    vectors = np.empty((len(texts), model.get_embedding_dimension()), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        batch = [texts[i] for i in rows]
        size = min(batch_size, 8) if len(batch[0]) > 2500 else batch_size
        if len(batch[0]) > 8000:
            size = 1
        values = model.encode(batch, prompt_name="Classification", batch_size=size,
                              convert_to_tensor=True, show_progress_bar=False)
        vectors[rows] = torch.nn.functional.normalize(values.float(), dim=1).cpu().numpy()
    return vectors.astype(float)


def evaluate(y, split, scores, vectors):
    fit, tune = split == "fit", split == "tune"
    # Bound saturated probabilities and scale log odds alongside unit-norm embeddings.
    probs = np.column_stack([scores["bow"], scores["neural"]])
    logits = logit(np.clip(probs, 1e-7, 1 - 1e-7)) / 10
    candidates = {}
    for name, x in [("stack", logits), ("gemma", vectors),
                    ("stack_gemma", np.column_stack([logits, vectors]))]:
        best = -np.inf
        for c in (0.1, 1, 10, 100, 1000):
            clf = LogisticRegression(C=c, max_iter=1000, tol=1e-6).fit(x[fit], y[fit])
            auc = roc_auc_score(y[tune], clf.decision_function(x[tune]), max_fpr=0.01)
            if auc > best:
                best, winner = auc, clf
        candidates[name] = best
        scores[name] = winner.predict_proba(x)[:, 1]
        print(f"{name}: C={winner.C}, tuning partial AUC={best:.5f}")
    print("Selected:", max(candidates, key=candidates.get))

    cal_human = (split == "cal") & (y == 0)
    for name, score in scores.items():
        threshold = calibrate_thresholds(score[cal_human])["fpr_0.001"]
        for group in ("test", "finance", "spacing"):
            human = score[(split == group) & (y == 0)]
            ai = score[(split == group) & (y == 1)]
            fp, tp = (human >= threshold).sum(), (ai >= threshold).sum()
            # Retrospective ROC comparison at the same human error budget.
            budget = int(0.001 * len(human))
            cutoff = np.sort(human)[::-1][budget]
            print(f"{name:12} {group:8} threshold={threshold:.6f}  "
                  f"FP={fp}/{len(human)} ({fp / len(human):.3%})  "
                  f"recall={tp}/{len(ai)} ({tp / len(ai):.2%})  "
                  f"ROC: {(ai > cutoff).sum()} TP at {(human > cutoff).sum()} FP")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hc3", type=Path, help="English HC3 all.jsonl")
    parser.add_argument("--gemma", default="google/embeddinggemma-2")
    parser.add_argument("--batch-size", type=int, default=16, help="Maximum Gemma batch size")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = importlib.import_module("04_train_neural").pick_device()
    print(f"Scoring on {device}")
    texts, y, split = load_hc3(args.hc3)
    scores = wizard_scores(texts, device)
    vectors = embed(texts, args.gemma, device, args.batch_size)
    evaluate(y, split, scores, vectors)
