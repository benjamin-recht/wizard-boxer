"""Shared data loading, neutral text normalization, and threshold calibration helpers.

Neutral normalization lives here, and runs identically on human + AI text.

Small corpus-specific formatting tokens my slip through earlier checks
    (e.g. ELI5's `[link](_URL_4_)` placeholders or old arXiv LaTeX quotes
  ``like this''). Applying the exact same lightweight normalization to EVERY text
  at train and inference time guarantees neither classifier can cheat on them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

# ELI5 replaces URLs with markdown links like `[the milky way](_URL_4_)`.
ELI5_LINK_RE = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)")
ELI5_BARE_URL_RE = re.compile(r"_URL_\d+_")


def normalize_text(text: str) -> str:
    """Apply neutral formatting cleanup identically to human and AI text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = ELI5_LINK_RE.sub(r"\1", text)
    text = ELI5_BARE_URL_RE.sub("", text)
    # Normalize LaTeX double-backtick quotes and typographic curly quotes/apostrophes.
    # Word processors (e.g., Google Docs, MS Word, Pages) auto-convert straight quotes
    # to curly quotes; without this, a detector cheats on `’` and falsely flags real
    # human Word/Docs essays.
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    """Read a JSONL file into memory, applying neutral normalization to `text`."""
    records: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["text"] = normalize_text(rec["text"])
            records.append(rec)
            if limit is not None and len(records) >= limit:
                break
    return records


def load_paired_dataset(
    human_paths: list[Path],
    mirror_paths: list[Path],
    max_pairs: int | None = None,
) -> tuple[list[str], np.ndarray, list[dict]]:
    """Build a balanced (human=0, AI=1) dataset matched strictly by `source_id`.

    A Pangram design principle balances the training data set by pairing every AI mirror 
    with its human twin.
    """
    human_by_id: dict[str, dict] = {}
    for hp in human_paths:
        for rec in load_jsonl(hp):
            human_by_id[rec["id"]] = rec

    mirrors: list[dict] = []
    seen_ids: set[str] = set()
    for mp in mirror_paths:
        for rec in load_jsonl(mp):
            sid = rec["source_id"]
            if sid in human_by_id and sid not in seen_ids:
                seen_ids.add(sid)
                mirrors.append(rec)

    if max_pairs is not None and max_pairs < len(mirrors):
        mirrors = mirrors[:max_pairs]

    texts, labels, meta = [], [], []
    for m in mirrors:
        h = human_by_id[m["source_id"]]
        texts.append(h["text"])
        labels.append(0)
        meta.append({"id": h["id"], "domain": h["domain"], "model": "human"})

        texts.append(m["text"])
        labels.append(1)
        meta.append({"id": m["id"], "domain": m["domain"], "model": m["model"]})

    return texts, np.array(labels, dtype=np.int64), meta


def calibrate_thresholds(
    human_scores: np.ndarray,
    target_fprs: tuple[float, ...] = (0.01, 0.001),
) -> dict[str, float]:
    """Choose score thresholds on a held-out human dev set to hit target FPRs.

    Why quantile calibration?
      A raw 0.5 threshold often gives a 1-3% false-positive rate. False accusations 
      are worse than missed detections. Therefore, Pangram calibrates operating points 
      at <=1% and <=0.1% FPR.
    """
    thresholds = {"thr_0.5": 0.5}
    for fpr in target_fprs:
        key = f"fpr_{fpr}"
        if len(human_scores) == 0:
            thresholds[key] = 0.5
        else:
            q = float(np.quantile(human_scores, 1.0 - fpr))
            thresholds[key] = max(q, 0.5)
    return thresholds
