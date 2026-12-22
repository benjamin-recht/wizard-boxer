"""Shared data loading, neutral text normalization, windowing, and calibration helpers.

Helpers provided:
  - `normalize_text`: runs identically on human and AI text at train and eval time:
      * NFKC normalization (fixes PDF ligatures like `fi`/`fl` and non-standard spaces)
      * Straightens typographic curly quotes and LaTeX ``...'' quotes
      * Strips ELI5 `[link](_URL_4_)` / `_URL_4_` artifacts and fixes PDF run-on periods
      * Optional digit masking (`mask_digits=True`, replacing digits with `0`) so
        classifiers cannot key on post-2022 years/vintage (`2024`, `2025`, `2026`)
      * Optional PDF/whitespace normalization (`collapse_whitespace=True`): rejoins
        line-break hyphens (`-\n`), strips trailing footnote digits attached to
        punctuation (preserving decimals), and collapses all whitespace runs to `" "`
  - `load_jsonl` & `load_paired_dataset`: build balanced `(human, AI)` training sets
    matched by `source_id` across all four mirror modes (`fresh`, `continuation`,
    `edit`, `scholarly`), with optional `soft_labels` and `min_soft_label` filtering.
  - `make_windows`: split long documents into overlapping word windows (default
    300w window, 250w stride, 80w min tail) so multi-page papers are not truncated.
  - `calibrate_thresholds`: compute dev-set human FPR quantile thresholds (default
    1%, 0.1%, 0.01% FPR, floored at 0.5) alongside the fixed `thr_0.5` cutoff.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

ELI5_LINK_RE = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)")
ELI5_BARE_URL_RE = re.compile(r"_URL_\d+_")
DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)*")
PDF_RUNON_RE = re.compile(r"([a-z])\.([A-Z][a-z])")
PDF_HYPHEN_NL_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
PDF_FOOTNOTE_RE = re.compile(r"(?<=[A-Za-z\)\"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)")


def normalize_text(text: str, mask_digits: bool = False, collapse_whitespace: bool = False) -> str:
    """Apply neutral formatting cleanup identically to human and AI text."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if collapse_whitespace:
        text = PDF_HYPHEN_NL_RE.sub(r"\1\2", text)
        text = PDF_FOOTNOTE_RE.sub(r"\1", text)
    text = ELI5_LINK_RE.sub(r"\1", text)
    text = ELI5_BARE_URL_RE.sub("", text)
    text = PDF_RUNON_RE.sub(r"\1. \2", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    if mask_digits:
        text = DIGITS_RE.sub("0", text)
    if collapse_whitespace:
        return re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_jsonl(
    path: Path,
    limit: int | None = None,
    mask_digits: bool = False,
    collapse_whitespace: bool = False,
) -> list[dict]:
    """Read a JSONL file into memory, applying neutral normalization to `text`."""
    records: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["text"] = normalize_text(rec["text"], mask_digits=mask_digits, collapse_whitespace=collapse_whitespace)
            if "human_text" in rec and rec["human_text"]:
                rec["human_text"] = normalize_text(
                    rec["human_text"], mask_digits=mask_digits, collapse_whitespace=collapse_whitespace
                )
            records.append(rec)
            if limit is not None and len(records) >= limit:
                break
    return records


def load_paired_dataset(
    human_paths: list[Path],
    mirror_paths: list[Path],
    max_pairs: int | None = None,
    mask_digits: bool = False,
    soft_labels: bool = False,
    min_soft_label: float = 0.0,
    collapse_whitespace: bool = False,
) -> tuple[list[str], np.ndarray, list[dict]]:
    """Build a balanced (human=0, AI=1 or soft_label) dataset matched by `source_id`.

    Supports all mirror modes (`fresh`, `continuation`, `edit`, `scholarly`):
      - `fresh` / `edit` / `scholarly`: pairs `human_by_id[source_id]["text"]` with `m["text"]`.
      - `continuation`: pairs `m["human_text"]` (the exact human continuation
        after the shared prefix) with `m["text"]` (the AI continuation).
    """
    human_by_id: dict[str, dict] = {}
    for hp in human_paths:
        for rec in load_jsonl(hp, mask_digits=mask_digits, collapse_whitespace=collapse_whitespace):
            human_by_id[rec["id"]] = rec

    mirrors: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for mp in mirror_paths:
        for rec in load_jsonl(mp, mask_digits=mask_digits, collapse_whitespace=collapse_whitespace):
            sid = rec["source_id"]
            mode = rec.get("mode", "fresh")
            sl = float(rec.get("soft_label", 1.0))
            if sl < min_soft_label:
                continue
            has_human = bool(rec.get("human_text")) or (sid in human_by_id)
            key = (sid, mode)
            if has_human and key not in seen_keys:
                seen_keys.add(key)
                mirrors.append(rec)

    if max_pairs is not None and max_pairs < len(mirrors):
        # Shuffle before truncating: mirrors are appended file by file,
        # so a plain prefix is all from the first file (fresh only at
        # 20k pairs) and silently excludes later modes like edit.
        import random

        random.Random(1337).shuffle(mirrors)
        mirrors = mirrors[:max_pairs]

    texts: list[str] = []
    labels: list[float] = []
    meta: list[dict] = []
    for m in mirrors:
        h_rec = human_by_id.get(m["source_id"])
        h_text = m["human_text"] if m.get("human_text") else h_rec["text"]
        dom = m.get("domain") or (h_rec["domain"] if h_rec else "unknown")
        mode = m.get("mode", "fresh")

        texts.append(h_text)
        labels.append(0.0)
        meta.append({"id": m["source_id"], "domain": dom, "model": "human", "mode": mode})

        y_ai = float(m.get("soft_label", 1.0)) if soft_labels else 1.0
        texts.append(m["text"])
        labels.append(y_ai)
        meta.append({"id": m["id"], "domain": dom, "model": m["model"], "mode": mode, "soft_label": y_ai})

    dtype = np.float32 if soft_labels else np.int64
    return texts, np.array(labels, dtype=dtype), meta


def make_windows(
    text: str,
    window_words: int = 300,
    stride_words: int = 250,
    min_tail_words: int = 80,
) -> list[tuple[int, int, str]]:
    """Split a long document into overlapping word windows so nothing is truncated at 512 tokens.

    Returns a list of `(start_word, end_word, window_text)` tuples. Short documents
    (`<= window_words + min_tail_words`) are returned untouched as a single window.
    """
    words = text.split()
    n = len(words)
    if n <= window_words + min_tail_words:
        return [(0, n, text)]
    windows: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        end = min(n, start + window_words)
        if windows and (end - start) < min_tail_words:
            s = windows[-1][0]  # stretch the last window over the short tail instead of dropping it
            windows[-1] = (s, n, " ".join(words[s:n]))
            break
        if end == n and (end - start) < window_words:
            start = max(0, n - window_words)  # right-align final window so it has full context
        windows.append((start, end, " ".join(words[start:end])))
        if end == n:
            break
        start += stride_words
    return windows


def calibrate_thresholds(
    human_scores: np.ndarray,
    target_fprs: tuple[float, ...] = (0.01, 0.001, 0.0001),
) -> dict[str, float]:
    """Choose score thresholds on a held-out human dev set to hit target FPRs."""
    thresholds = {"thr_0.5": 0.5}
    for fpr in target_fprs:
        key = f"fpr_{fpr:.4f}".rstrip("0").rstrip(".")
        if len(human_scores) == 0:
            thresholds[key] = 0.5
        else:
            q = float(np.quantile(human_scores, 1.0 - fpr))
            thresholds[key] = max(q, 0.5)
    return thresholds
