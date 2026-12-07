#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26",
#     "scikit-learn>=1.4",
#     "joblib>=1.3",
#     "torch>=2.3",
#     "transformers>=4.46",
#     "safetensors>=0.4",
# ]
# ///
"""Standalone Open-Pangram AI text detector CLI.

Self-contained single-file script with bundled trained weights in `./model/`:
  - Default (`--model neural`): ModernBERT-base fine-tuned on 47,254 open-weights
    synthetic-mirror + hard-negative pairs (stored as a 40 MB fp16 safetensors
    delta over public `answerdotai/ModernBERT-base`).
  - Optional (`--model bow`): Word (1-2g) + char (3-5g) TF-IDF + L2 Logistic
    Regression (28 MB compressed joblib, instant CPU inference, 100% offline).
  - Optional (`--model both`): Run both models and print their 50/50 average.

Quickstart (zero manual setup with uv):
  uv run predict.py --file essay.txt
  uv run predict.py --model bow --file essay.txt
  pbpaste | uv run predict.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "model"

# Neutral formatting cleanup matching training-time preprocessing.
_ELI5_LINK_RE = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)")
_ELI5_BARE_URL_RE = re.compile(r"_URL_\d+_")


def normalize_text(text: str) -> str:
    """Normalize line endings, curly quotes, and placeholder links identically to training."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ELI5_LINK_RE.sub(r"\1", text)
    text = _ELI5_BARE_URL_RE.sub("", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def score_bow(text: str) -> tuple[float, dict]:
    """Score text with the bundled compressed TF-IDF + L2 Logistic Regression pipeline."""
    import joblib

    meta = json.loads((MODEL_DIR / "r1_bow_meta.json").read_text(encoding="utf-8"))
    pipe = joblib.load(MODEL_DIR / "r1_bow.joblib")
    p_ai = float(pipe.predict_proba([text])[0, 1])
    return p_ai, meta


def score_neural(text: str, device_arg: str = "auto") -> tuple[float, dict]:
    """Score text with ModernBERT-base + bundled 40 MB fp16 fine-tuned delta weights."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    meta = json.loads((MODEL_DIR / "r1_ft_meta.json").read_text(encoding="utf-8"))
    backbone = meta["backbone"]
    max_len = int(meta.get("max_length", 512))

    # Pick best working accelerator: CUDA (verified) -> Apple MPS -> CPU.
    if device_arg != "auto":
        device = torch.device(device_arg)
    elif torch.cuda.is_available():
        try:
            _ = (torch.zeros(1, device="cuda") + 1).item()
            device = torch.device("cuda")
        except Exception:
            device = torch.device("cpu")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    class BinaryTextDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(backbone)
            self.dropout = nn.Dropout(0.1)
            self.head = nn.Linear(self.encoder.config.hidden_size, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).type_as(out.last_hidden_state)
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            return self.head(self.dropout(pooled)).squeeze(-1)

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = BinaryTextDetector()
    delta = load_file(str(MODEL_DIR / "r1_ft_delta.safetensors"))
    # Cast fp16 delta tensors to match model fp32 weights before loading.
    delta = {k: v.float() for k, v in delta.items()}
    _, unexpected = model.load_state_dict(delta, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected tensors in delta checkpoint: {unexpected}")
    model = model.to(device).eval()

    enc = tokenizer([text], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logit = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    p_ai = float(torch.sigmoid(logit.float()).item())
    return p_ai, meta


def read_input_text(file_path: Path | None, inline_text: str | None) -> str:
    if inline_text is not None:
        return inline_text
    if file_path is not None:
        return file_path.read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide input via --file PATH, --text '...', or stdin.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Open-Pangram AI text detector.")
    ap.add_argument("--model", choices=["neural", "bow", "both"], default="neural", help="Detector to run (default: neural)")
    ap.add_argument("--file", type=Path, default=None, help="Path to a UTF-8 text file to score")
    ap.add_argument("--text", type=str, default=None, help="Inline text string to score")
    ap.add_argument("--operating-point", choices=["fpr_0.001", "fpr_0.01", "thr_0.5"], default="fpr_0.001")
    ap.add_argument("--threshold", type=float, default=None, help="Manual probability threshold override")
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    raw = read_input_text(args.file, args.text)
    text = normalize_text(raw)
    n_words = len(text.split())
    if n_words == 0:
        raise SystemExit("Input text is empty.")

    preds: dict[str, dict] = {}
    if args.model in ("neural", "both"):
        p_ai, meta = score_neural(text, device_arg=args.device)
        thr = args.threshold if args.threshold is not None else float(meta["thresholds"][args.operating_point])
        preds["neural"] = {"p_ai": round(p_ai, 5), "threshold": round(thr, 5), "verdict": "AI" if p_ai >= thr else "HUMAN"}

    if args.model in ("bow", "both"):
        p_ai, meta = score_bow(text)
        thr = args.threshold if args.threshold is not None else float(meta["thresholds"][args.operating_point])
        preds["bow"] = {"p_ai": round(p_ai, 5), "threshold": round(thr, 5), "verdict": "AI" if p_ai >= thr else "HUMAN"}

    if args.model == "both":
        avg_p = 0.5 * (preds["neural"]["p_ai"] + preds["bow"]["p_ai"])
        ens_thr = args.threshold if args.threshold is not None else 0.5
        preds["ensemble"] = {"p_ai": round(avg_p, 5), "threshold": round(ens_thr, 5), "verdict": "AI" if avg_p >= ens_thr else "HUMAN"}

    if args.json:
        print(json.dumps({"n_words": n_words, "predictions": preds}, indent=2))
        return

    print(f"Words: {n_words}")
    if n_words < 50:
        print("Warning: trained on passages of 50+ words; short snippets have higher variance.")
    for name, r in preds.items():
        print(f"  [{name:8s}] P(AI) = {r['p_ai']:.4f}  -> {r['verdict']:5s}  (threshold={r['threshold']:.4f})")


if __name__ == "__main__":
    main()
