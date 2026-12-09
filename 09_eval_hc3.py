"""Does adding frozen EmbeddingGemma 2 features help on matched HC3 answers?"""
import argparse
import importlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from scipy.special import logit
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from data_utils import ELI5_BARE_URL_RE, ELI5_LINK_RE, calibrate_thresholds
from standalone.predict import DEFAULT_CACHE_DIR, resolve_asset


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


def wizard_scores(texts, device, batch_size):
    bow = joblib.load(resolve_asset("v1", "bow", "weights", DEFAULT_CACHE_DIR))
    lexical = np.concatenate([
        bow.predict_proba(texts[i:i + 512])[:, 1] for i in range(0, len(texts), 512)
    ])
    neural = importlib.import_module("04_train_neural")
    meta = json.loads(resolve_asset("v1", "neural", "meta", DEFAULT_CACHE_DIR).read_text())
    tokenizer = AutoTokenizer.from_pretrained(meta["backbone"])
    model = neural.BinaryTextDetector(meta["backbone"])
    delta = load_file(resolve_asset("v1", "neural", "weights", DEFAULT_CACHE_DIR))
    missing, unexpected = model.load_state_dict(delta, strict=False)
    if unexpected or any(key.startswith("head.") for key in missing):
        raise ValueError("Incompatible ModernBERT delta")
    scores = neural.predict_finetuned(
        model.to(device), tokenizer, texts, device, meta["max_length"], batch_size
    )
    return lexical, scores.astype(float)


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
    return vectors


def evaluate(y, split, bow, neural, vectors):
    fit, tune = split == "fit", split == "tune"
    # Bound saturated probabilities and scale log odds alongside unit-norm embeddings.
    logits = logit(np.clip(np.column_stack([bow, neural]), 1e-7, 1 - 1e-7)) / 10
    scores = {"bow": bow, "neural": neural, "average": (bow + neural) / 2}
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
            print(f"{name:12} {group:8} threshold={threshold:.6f}  "
                  f"FP={fp}/{len(human)} ({fp / len(human):.3%})  "
                  f"recall={tp}/{len(ai)} ({tp / len(ai):.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hc3", type=Path, help="English HC3 all.jsonl")
    parser.add_argument("--gemma", default="google/embeddinggemma-2")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = importlib.import_module("04_train_neural").pick_device()
    print(f"Scoring on {device}")
    texts, y, split = load_hc3(args.hc3)
    bow, neural = wizard_scores(texts, device, args.batch_size)
    vectors = embed(texts, args.gemma, device, args.batch_size)
    evaluate(y, split, bow, neural, vectors)
