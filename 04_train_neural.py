"""Step 3b: Local Neural Feature Embedding & Fine-Tuned Transformer Classifier.

Take a simple BERT model and fine tune it for 0-1 AI classification. I think we 
call this "Jev!" now. I can't keep up.

This script implements two minimal neural detectors (default backbone:
`answerdotai/ModernBERT-base`, 149M params, Apache-2.0):
  1. `--mode frozen`:
       Extract and disk-cache (`data/cache/embeddings`) L2-normalized mean-pooled
       embeddings from the frozen encoder, then fit L2 Logistic Regression using
       the two-round coarse-to-fine `C` sweep from `03_train_bow.py`.
  2. `--mode finetune` (Pangram / Wizard Boxer style):
       Fine-tune the encoder + a binary scalar head (`nn.Linear(H, 1)`) with
       `BCEWithLogitsLoss`, outputting probabilities P(AI | text).
       Supports `--unfreeze-last-k` (default 4 for fast laptop MPS/GPU runs;
       `0` unfreezes all 22 layers), `--mask-digits`, `--collapse-whitespace`,
       `--soft-labels` or `--min-soft-label` (e.g., 0.55 for pure binary
       filtering), and `--pdf-aug` (symmetric scholarly/PDF artifact augmentation
       applied equally to human and AI training batches).

Both modes calibrate dev-set FPR thresholds (1%, 0.1%, 0.01%) and write
`meta.json` alongside `probe.joblib` (frozen) or `weights.pt` (finetune).

Usage:
  # Mode 1: Frozen neural embeddings + linear probe
  .venv/bin/python 04_train_neural.py --mode frozen \
      --train-human data/splits_v2/train.jsonl --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl \
      --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
      --out models/v3_frozen

  # Mode 2: Full 22-layer fine-tuning with v3 PDF hygiene & binary filtering
  .venv/bin/python 04_train_neural.py --mode finetune --epochs 2 --unfreeze-last-k 0 \
      --mask-digits --collapse-whitespace --min-soft-label 0.55 --pdf-aug 0.35 \
      --train-human data/splits_v2/train.jsonl --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl \
      --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
      --out models/v3_r1_ft
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from data_utils import calibrate_thresholds, load_jsonl, load_paired_dataset

# Default backbone: ModernBERT-base (149M params, native long context, Apache-2.0).
# Also works with `microsoft/deberta-v3-base` or `distilroberta-base`.
DEFAULT_BACKBONE = "answerdotai/ModernBERT-base"
DEFAULT_CACHE_DIR = Path("data/cache/embeddings")
DEFAULT_C_MIN = 0.01
DEFAULT_C_MAX = 1000.0
DEFAULT_COARSE_POINTS = 9
DEFAULT_FINE_POINTS = 9


def _load_tune_c():
    """Reuse the two-round bracketing C sweep defined in 03_train_bow.py."""
    spec = importlib.util.spec_from_file_location("train_bow", Path(__file__).parent / "03_train_bow.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_bow"] = mod
    spec.loader.exec_module(mod)
    return mod.tune_C


def pick_device(requested: str = "auto") -> torch.device:
    """Pick the best working accelerator: CUDA (verified) -> Apple MPS -> CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        try:
            # Verify this PyTorch build actually has kernels for the installed GPU arch.
            _ = (torch.zeros(1, device="cuda") + 1).item()
            return torch.device("cuda")
        except Exception:
            print("Note: CUDA GPU detected but unsupported by this PyTorch build — falling back to CPU.")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token embeddings over non-padding tokens."""
    mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


class BinaryTextDetector(nn.Module):
    """Minimal binary text detector: Encoder -> MeanPool -> Dropout -> Linear(H, 1)."""

    def __init__(self, backbone_name: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool(out.last_hidden_state, attention_mask)
        return self.head(self.dropout(pooled)).squeeze(-1)


@torch.no_grad()
def extract_embeddings(
    encoder: nn.Module,
    tokenizer,
    texts: list[str],
    device: torch.device,
    max_length: int = 512,
    batch_size: int = 32,
) -> np.ndarray:
    """Run a loaded frozen encoder and return L2-normalized dense embeddings [N, H].

    Sorts by text length before batching (then restores original order) so short
    reviews/abstracts aren't padded to 512 tokens — a 2–3x free speedup.
    """
    encoder.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    chunks: list[np.ndarray] = []
    for i in tqdm(range(0, len(sorted_texts), batch_size), desc="embed", unit="batch"):
        batch = sorted_texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
        chunks.append(emb.cpu().numpy())

    packed = np.vstack(chunks)
    restored = np.empty_like(packed)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = packed[pos]
    return restored


@torch.no_grad()
def predict_finetuned(
    model: BinaryTextDetector,
    tokenizer,
    texts: list[str],
    device: torch.device,
    max_length: int = 512,
    batch_size: int = 32,
) -> np.ndarray:
    """Return calibrated P(AI | text) probabilities for a fine-tuned detector."""
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    probs: list[np.ndarray] = []
    for i in tqdm(range(0, len(sorted_texts), batch_size), desc="score", unit="batch", leave=False):
        batch = sorted_texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())

    packed = np.concatenate(probs)
    restored = np.empty_like(packed)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = packed[pos]
    return restored


def freeze_except_last_k(encoder: nn.Module, k: int) -> None:
    """Optionally freeze all encoder layers except the last `k` transformer blocks."""
    if k <= 0:
        return  # k <= 0 means full fine-tuning (all layers unfrozen)
    for p in encoder.parameters():
        p.requires_grad = False
    # Works across ModernBERT (`layers`), RoBERTa/DeBERTa (`encoder.layer`), DistilBERT (`transformer.layer`).
    blocks = (
        getattr(encoder, "layers", None)
        or getattr(getattr(encoder, "encoder", None), "layer", None)
        or getattr(getattr(encoder, "transformer", None), "layer", None)
    )
    if blocks is None:
        raise RuntimeError("Could not locate transformer blocks for --unfreeze-last-k; use 0 for full fine-tune.")
    for block in blocks[-k:]:
        for p in block.parameters():
            p.requires_grad = True
    # Also unfreeze any final LayerNorm on top of the blocks.
    for name, p in encoder.named_parameters():
        if "final_norm" in name or "LayerNorm" in name.split(".")[-2:]:
            p.requires_grad = True


def _embedding_cache_path(cache_dir: Path, tag: str, backbone: str, max_length: int, texts: list[str]) -> Path:
    """Build a deterministic cache path hashed over backbone, max_length, and exact texts."""
    h = hashlib.sha256()
    h.update(f"{backbone}|{max_length}|{len(texts)}".encode("utf-8"))
    for t in texts:
        h.update(f"{len(t)}:{t[:80]}|{t[-40:]}\n".encode("utf-8", errors="ignore"))
    safe_name = backbone.replace("/", "__")
    return cache_dir / f"{tag}_{safe_name}_L{max_length}_n{len(texts)}_{h.hexdigest()[:12]}.npy"


def train_frozen(args, device: torch.device, train_texts, train_y, dev_h_texts, dev_a_texts) -> dict:
    """Mode 1: Cached frozen neural embeddings + two-round bracketing C sweep on dev."""
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Lazily load the encoder only if at least one split misses the cache.
    loaded: dict = {}

    def get_embeddings(tag: str, texts: list[str]) -> np.ndarray:
        if cache_dir is not None:
            cpath = _embedding_cache_path(cache_dir, tag, args.backbone, args.max_length, texts)
            if cpath.exists():
                print(f"Loaded cached {tag} embeddings from {cpath}")
                return np.load(cpath)
        if "encoder" not in loaded:
            print(f"Loading {args.backbone} on {device} to extract embeddings...")
            loaded["tokenizer"] = AutoTokenizer.from_pretrained(args.backbone)
            loaded["encoder"] = AutoModel.from_pretrained(args.backbone).to(device)
        emb = extract_embeddings(
            loaded["encoder"], loaded["tokenizer"], texts, device, args.max_length, args.batch_size
        )
        if cache_dir is not None:
            np.save(cpath, emb)
            print(f"Saved {tag} embeddings cache to {cpath}")
        return emb

    X_train = get_embeddings("train", train_texts)
    X_dev_h = get_embeddings("dev_h", dev_h_texts)
    X_dev_a = get_embeddings("dev_a", dev_a_texts)

    tune_C = _load_tune_c()
    dev_y_true = np.concatenate([np.zeros(X_dev_h.shape[0]), np.ones(X_dev_a.shape[0])])
    coarse_grid = (
        args.C_grid
        if args.C_grid is not None
        else [float(c) for c in np.geomspace(args.C_min, args.C_max, args.coarse_points)]
    )
    best, c_sweep = tune_C(coarse_grid, args.fine_points, X_train, train_y, X_dev_h, X_dev_a, dev_y_true)

    dev_h_scores = best.clf.predict_proba(X_dev_h)[:, 1]
    dev_a_scores = best.clf.predict_proba(X_dev_a)[:, 1]

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.clf, args.out / "probe.joblib")
    return {
        "dev_h_scores": dev_h_scores,
        "dev_a_scores": dev_a_scores,
        "hidden_dim": int(X_train.shape[1]),
        "C": round(float(best.C), 6),
        "c_sweep": c_sweep,
    }


_AUG_SURNAMES = (
    "Acemoglu", "Autor", "Banerjee", "Bertrand", "Bloom", "Card", "Chetty", "Currie",
    "DellaVigna", "Duflo", "Finkelstein", "Glaeser", "Goldin", "Greenstone", "Hendren",
    "Imbens", "Kaplan", "Katz", "Kleven", "Krueger", "List", "Mankiw", "Miguel", "Moll",
    "Moretti", "Nakamura", "Neumark", "Olken", "Oster", "Piketty", "Rajan", "Restrepo",
    "Romer", "Saez", "Steinsson", "Violante", "Wooldridge", "Chen", "Zhang", "Miller",
)
_AUG_TABLES = (
    " (see Table 0, Column 0)",
    " (Table 0, Panel A)",
    " (Figure 0, Panel B)",
    " (see Section 0.0 and Appendix Table A.0)",
    " (Table 0, Columns 0-0)",
    " (Figure 0)",
    " (Appendix Figure A.0)",
)
_AUG_MATH = (
    " (beta = -0.0, SE = 0.0, p < 0.0)",
    " (R^0 = 0.0, N = 0)",
    " using Y_it = alpha_i + gamma_t + beta * X_it + eps_it",
    " (t = 0.0, p < 0.0)",
    " where y_i = beta_0 + beta_0 * D_i + u_i",
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def augment_scholarly_pdf(text: str, py_rng: random.Random) -> str:
    """Symmetrically inject scholarly/PDF surface cues so ModernBERT cannot use them as human shortcuts."""
    sents = _SENT_SPLIT_RE.split(text)
    n_sents = len(sents)
    if n_sents < 2:
        return text

    kinds = py_rng.sample(["cite", "table", "math", "hyphen_crop"], k=py_rng.randint(1, 3))

    if "cite" in kinds:
        k = min(py_rng.randint(2, 4), n_sents)
        for idx in py_rng.sample(range(n_sents), k):
            if sents[idx].endswith("."):
                s1, s2 = py_rng.sample(_AUG_SURNAMES, 2)
                style = py_rng.randint(0, 3)
                if style == 0:
                    c = f" ({s1} and {s2}, 0)"
                elif style == 1:
                    c = f" ({s1} et al., 0; {s2}, 0)"
                elif style == 2:
                    c = f" ({s1} et al., 0)"
                else:
                    c = " [0, 0]" if py_rng.random() < 0.5 else " [0]"
                sents[idx] = sents[idx][:-1] + c + "."

    if "table" in kinds:
        k = min(py_rng.randint(1, 2), n_sents)
        for idx in py_rng.sample(range(n_sents), k):
            if sents[idx].endswith("."):
                sents[idx] = sents[idx][:-1] + py_rng.choice(_AUG_TABLES) + "."

    if "math" in kinds:
        idx = py_rng.randrange(n_sents)
        if sents[idx].endswith("."):
            sents[idx] = sents[idx][:-1] + py_rng.choice(_AUG_MATH) + "."

    out = " ".join(sents)
    if "hyphen_crop" in kinds:
        words = out.split()
        if len(words) > 120 and py_rng.random() < 0.6:
            cut_l = py_rng.randint(5, 18)
            cut_r = py_rng.randint(5, 18)
            words = words[cut_l:-cut_r]
        long_idxs = [i for i, w in enumerate(words) if len(w) > 9 and w.isalpha()]
        for i in py_rng.sample(long_idxs, min(2, len(long_idxs))):
            words[i] = words[i][:5] + "- " + words[i][5:]
        out = " ".join(words)
    return out


def train_finetune(args, device: torch.device, train_texts, train_y, dev_h_texts, dev_a_texts) -> dict:
    """Mode 2 (Option B): Lightweight encoder fine-tuning with BCEWithLogitsLoss."""
    print(f"Fine-tuning {args.backbone} on {device} (epochs={args.epochs}, unfreeze_last_k={args.unfreeze_last_k})...")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = BinaryTextDetector(args.backbone).to(device)
    freeze_except_last_k(model.encoder, args.unfreeze_last_k)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()

    rng = np.random.default_rng(1337)
    py_rng = random.Random(1337)
    pdf_aug_p = float(getattr(args, "pdf_aug", 0.0))
    n = len(train_texts)
    steps_per_epoch = math.ceil(n / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))

    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n)
        running_loss = 0.0
        pbar = tqdm(range(0, n, args.batch_size), desc=f"epoch {epoch}/{args.epochs}", unit="batch")
        for start in pbar:
            idx = order[start : start + args.batch_size]
            if pdf_aug_p > 0.0:
                batch_texts = [
                    augment_scholarly_pdf(train_texts[i], py_rng) if py_rng.random() < pdf_aug_p else train_texts[i]
                    for i in idx
                ]
            else:
                batch_texts = [train_texts[i] for i in idx]
            batch_y = torch.tensor(train_y[idx], dtype=torch.float32, device=device)

            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                loss = loss_fn(logits, batch_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        print(f"  epoch {epoch} mean loss: {running_loss / max(1, steps_per_epoch):.4f}")

    dev_h_scores = predict_finetuned(model, tokenizer, dev_h_texts, device, args.max_length, args.batch_size * 2)
    dev_a_scores = predict_finetuned(model, tokenizer, dev_a_texts, device, args.max_length, args.batch_size * 2)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "weights.pt")
    return {"dev_h_scores": dev_h_scores, "dev_a_scores": dev_a_scores, "trainable_params": trainable}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Neural Embedding or Fine-Tuned Transformer AI detector.")
    ap.add_argument("--mode", choices=["frozen", "finetune"], default="frozen")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--train-human", type=Path, nargs="+", required=True)
    ap.add_argument("--train-mirrors", type=Path, nargs="+", required=True)
    ap.add_argument("--dev-human", type=Path, nargs="+", required=True)
    ap.add_argument("--dev-mirrors", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=None, help="Optional cap on training pairs")
    ap.add_argument("--mask-digits", action="store_true", help="Replace digits with 0 to prevent year/vintage shortcuts")
    ap.add_argument("--collapse-whitespace", action="store_true", help="Normalize PDF hyphens/footnotes and collapse whitespace")
    ap.add_argument("--soft-labels", action="store_true", help="Use continuous [0,1] soft labels for AI-edited mirrors (finetune mode)")
    ap.add_argument("--min-soft-label", type=float, default=0.0, help="Drop very light edit mirrors below this score (e.g. 0.55 for Option 1 binary)")
    ap.add_argument("--pdf-aug", type=float, default=0.0, help="Symmetric scholarly/PDF artifact augmentation probability per sample (finetune mode)")
    ap.add_argument("--dev-human-limit", type=int, default=0, help="Dev human docs for threshold calibration (0 = all)")
    ap.add_argument("--max-length", type=int, default=512, help="Tokenizer max sequence length")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Embedding cache dir for frozen mode (empty to disable)")
    ap.add_argument("--C-min", type=float, default=DEFAULT_C_MIN, help="Lower bound of Round 1 log-spaced C grid (frozen mode)")
    ap.add_argument("--C-max", type=float, default=DEFAULT_C_MAX, help="Upper bound of Round 1 log-spaced C grid (frozen mode)")
    ap.add_argument("--coarse-points", type=int, default=DEFAULT_COARSE_POINTS, help="Number of points in Round 1 grid (frozen mode)")
    ap.add_argument("--fine-points", type=int, default=DEFAULT_FINE_POINTS, help="Number of interior points in Round 2 grid (frozen mode)")
    ap.add_argument("--C-grid", type=float, nargs="+", default=None, help="Explicit Round 1 C values (frozen mode)")
    ap.add_argument("--epochs", type=int, default=2, help="Training epochs (finetune mode)")
    ap.add_argument("--lr", type=float, default=3e-5, help="Learning rate (finetune mode)")
    ap.add_argument("--unfreeze-last-k", type=int, default=4, help="Unfreeze last K encoder blocks (0 = all)")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = pick_device(args.device)
    use_soft = bool(args.soft_labels and args.mode == "finetune")
    train_texts, train_y, _ = load_paired_dataset(
        args.train_human, args.train_mirrors, max_pairs=args.max_pairs,
        mask_digits=args.mask_digits, soft_labels=use_soft,
        min_soft_label=args.min_soft_label, collapse_whitespace=args.collapse_whitespace,
    )
    n_pairs = len(train_texts) // 2

    dev_limit = None if args.dev_human_limit <= 0 else args.dev_human_limit
    dev_h_texts = [d["text"] for p in args.dev_human for d in load_jsonl(p, limit=dev_limit, mask_digits=args.mask_digits, collapse_whitespace=args.collapse_whitespace)]
    dev_a_texts = [d["text"] for p in args.dev_mirrors for d in load_jsonl(p, mask_digits=args.mask_digits, collapse_whitespace=args.collapse_whitespace)]

    print(f"Mode: neural-{args.mode} | Backbone: {args.backbone} | Device: {device} | mask_digits={args.mask_digits} | collapse_ws={args.collapse_whitespace} | soft_labels={use_soft} | min_sl={args.min_soft_label} | pdf_aug={args.pdf_aug}")
    print(f"Train: {len(train_texts):,} docs ({n_pairs:,} pairs) | Dev: {len(dev_h_texts):,} human / {len(dev_a_texts):,} AI")

    if args.mode == "frozen":
        info = train_frozen(args, device, train_texts, train_y, dev_h_texts, dev_a_texts)
    else:
        info = train_finetune(args, device, train_texts, train_y, dev_h_texts, dev_a_texts)

    dev_h_scores = info.pop("dev_h_scores")
    dev_a_scores = info.pop("dev_a_scores")
    thresholds = calibrate_thresholds(dev_h_scores, target_fprs=(0.01, 0.001, 0.0001))
    dev_auc = float(roc_auc_score(
        np.concatenate([np.zeros(len(dev_h_scores)), np.ones(len(dev_a_scores))]),
        np.concatenate([dev_h_scores, dev_a_scores]),
    ))
    dev_metrics = {
        key: {
            "threshold": round(thr, 5),
            "dev_fpr": round(float((dev_h_scores >= thr).mean()), 5),
            "dev_recall": round(float((dev_a_scores >= thr).mean()), 5),
        }
        for key, thr in thresholds.items()
    }

    elapsed = round(time.time() - t0, 1)
    meta = {
        "model_type": f"neural-{args.mode}",
        "backbone": args.backbone,
        "max_length": args.max_length,
        "mask_digits": args.mask_digits,
        "collapse_whitespace": args.collapse_whitespace,
        "soft_labels": use_soft,
        "min_soft_label": args.min_soft_label,
        "pdf_aug": args.pdf_aug if args.mode == "finetune" else 0.0,
        "unfreeze_last_k": args.unfreeze_last_k if args.mode == "finetune" else None,
        "device": str(device),
        "n_train_pairs": n_pairs,
        "train_seconds": elapsed,
        "dev_auc": round(dev_auc, 5),
        "thresholds": thresholds,
        "dev_metrics": dev_metrics,
        **info,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nDone in {elapsed}s | Dev ROC-AUC: {dev_auc:.4f}")
    for key, m in dev_metrics.items():
        print(f"  {key:10s}  thr={m['threshold']:.4f}  dev_fpr={m['dev_fpr']:.5f}  dev_recall={m['dev_recall']:.4f}")
    print(f"Saved model to {args.out}/")


if __name__ == "__main__":
    main()
