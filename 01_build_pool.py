"""Step 1: Build a strictly verified pre-2022 human text pool and clean data splits.

Why this step matters (Pangram paper Sec. 4.1):
  An AI detector is only as trustworthy as its "human" ground truth. If modern
  LLM text leaks into the human pool, or if human texts carry mechanical
  formatting quirks (like arXiv's 80-column line wraps or Yelp's literal "\\n"),
  a classifier will either learn noisy labels or cheat on formatting artifacts.

What this script does:
  1. Streams 9 pre-2022 English domains from Hugging Face (8 in-domain
     + 1 held-out OOD domain: Enron emails).
  2. Applies minimal, neutral hygiene (unwrapping arXiv hard wraps, unescaping
     Yelp's literal "\\n", stripping Project Gutenberg license headers) WITHOUT
     destroying real punctuation or capitalization.
  3. Filters to 50-1,500 words (Pangram's operational scope) and exact-deduplicates.
  4. Writes 5 disjoint JSONL files under data/splits/:
       - train.jsonl   : human sources we will mirror for Round 0 training
       - dev.jsonl     : held-out human docs for threshold calibration
       - mining.jsonl  : large untouched pool for Round 1+ hard-negative mining
       - golden.jsonl  : NEVER trained on, NEVER mined for true FPR measurement
       - ood.jsonl     : held-out domain (Enron email) for OOD FPR measurement

Usage:
  # Quick local smoke test on a laptop (200 docs/domain, ~20 seconds):
  .venv/bin/python 01_build_pool.py --max-per-domain 200

  # Build full pool on remote server (~100k docs/domain where available):
  .venv/bin/python 01_build_pool.py --max-per-domain 100000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Iterator

from datasets import load_dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MIN_WORDS = 50
MAX_WORDS = 1500
BOOK_CHUNK_WORDS = 450
MAX_CHUNKS_PER_BOOK = 40  # prevents a few massive novels from dominating `books`
SEED = 42

OUT_DIR = Path("data/splits")


# ---------------------------------------------------------------------------
# Neutral text hygiene (fixes corpus quirks without erasing writing style)
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize line endings and excessive blank lines; preserve punctuation/style."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detokenize_ptb(text: str) -> str:
    """Fix Penn Treebank pre-tokenization quirks in WritingPrompts (e.g. `was n't`, `` `` ``)."""
    text = text.replace("`` ", '"').replace("``", '"')
    text = text.replace(" ''", '"').replace("''", '"')
    text = re.sub(r"\s+(n't|'s|'ve|'ll|'re|'m|'d)\b", r"\1", text, flags=re.I)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text


def word_count(text: str) -> int:
    return len(text.split())


def dedup_hash(text: str) -> str:
    """Exact-content fingerprint ignoring trivial whitespace/case differences."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg header/footer license text."""
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if start:
        text = text[start.end():]
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if end:
        text = text[:end.start()]
    return text.strip()


def chunk_paragraphs(text: str, target_words: int = BOOK_CHUNK_WORDS) -> list[str]:
    """Group paragraphs into ~target_words excerpts so book chunks look like normal prose."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf, n = [], [], 0
    for para in paragraphs:
        # Unwrap hard line breaks inside Project Gutenberg paragraphs.
        para = re.sub(r"\s*\n\s*", " ", para)
        w = word_count(para)
        if w < 10:
            continue
        buf.append(para)
        n += w
        if n >= target_words:
            chunks.append("\n\n".join(buf))
            buf, n = [], 0
    return chunks


# ---------------------------------------------------------------------------
# Per-domain pre-2022 loaders
# Each yields (text, metadata_dict). Metadata is stored so Step 2 can write
# accurate, non-leaky synthetic mirrors (e.g., matching title, prompt, or rating).
# ---------------------------------------------------------------------------

def iter_reviews() -> Iterator[tuple[str, dict]]:
    """Yelp Dataset Challenge (2015 snapshot). Rating is 1–5 stars."""
    ds = load_dataset("Yelp/yelp_review_full", split="train", streaming=True)
    for row in ds:
        # Yelp's HF dump stores literal two-char `\n` sequences and `\"`.
        text = (row.get("text") or "").replace("\\n", "\n").replace('\\"', '"')
        rating = int(row.get("label", 2)) + 1
        yield text, {"rating": rating}


def iter_news() -> Iterator[tuple[str, dict]]:
    """CC-News (2017–2019 full news articles with titles)."""
    ds = load_dataset("vblagoje/cc_news", split="train", streaming=True)
    for row in ds:
        date = str(row.get("date") or "")
        if date and date[:4].isdigit() and int(date[:4]) >= 2022:
            continue
        yield (row.get("text") or ""), {"title": (row.get("title") or "").strip()}


def iter_wikipedia() -> Iterator[tuple[str, dict]]:
    """March 1, 2022 English Wikipedia dump (8 months pre-ChatGPT, clean prose)."""
    ds = load_dataset("rumbleFTW/wikipedia-20220301-en-raw", split="train", streaming=True)
    for row in ds:
        raw = (row.get("text") or "").strip()
        # Take the opening paragraphs (~300–450 words) so lengths match other domains.
        paras = [p.strip() for p in raw.split("\n") if p.strip()]
        buf, n = [], 0
        for p in paras:
            if p.startswith("==") or p.lower() in ("references", "see also", "external links"):
                break
            if word_count(p) < 8:  # skip section subheadings like "History" or "Etymology"
                continue
            buf.append(p)
            n += word_count(p)
            if n >= 300:
                break
        yield "\n\n".join(buf), {}


def iter_qa() -> Iterator[tuple[str, dict]]:
    """Reddit r/explainlikeimfive (2017–2019): question title + highest-scored human answer."""
    ds = load_dataset("Pavithree/eli5", split="train", streaming=True)
    for row in ds:
        question = (row.get("title") or "").strip()
        answers = row.get("answers") or {}
        texts = answers.get("text") or []
        scores = answers.get("score") or [0] * len(texts)
        if not texts or not question:
            continue
        best_idx = max(range(len(texts)), key=lambda i: scores[i])
        answer = (texts[best_idx] or "").strip()
        if answer.lower() in ("[deleted]", "[removed]"):
            continue
        yield answer, {"question": question}


def iter_creative() -> Iterator[tuple[str, dict]]:
    """Reddit r/WritingPrompts (Fan et al., 2018): prompt + detokenized human short story."""
    ds = load_dataset("euclaise/writingprompts", split="train", streaming=True)
    for row in ds:
        prompt = re.sub(r"^\s*\[[^\]]+\]\s*", "", (row.get("prompt") or "")).strip()
        prompt = detokenize_ptb(prompt)
        story = detokenize_ptb((row.get("story") or "").replace("<newline>", "\n"))
        yield story, {"prompt": prompt}


def iter_books() -> Iterator[tuple[str, dict]]:
    """Project Gutenberg (pre-1928 public-domain books), chunked into ~450-word excerpts."""
    ds = load_dataset("manu/project_gutenberg", split="en", streaming=True)
    for row in ds:
        body = strip_gutenberg_boilerplate(row.get("text") or "")
        # Strip Gutenberg's ASCII underscore italics (`_word_` -> `word`).
        body = re.sub(r"_([^_\n]{1,80})_", r"\1", body)
        chunks = chunk_paragraphs(body)
        # Skip the first 2 chunks (often title page / table of contents) and cap per book.
        for chunk in chunks[2 : 2 + MAX_CHUNKS_PER_BOOK]:
            yield chunk, {"book_id": str(row.get("id") or "")}


def iter_scientific() -> Iterator[tuple[str, dict]]:
    """arXiv abstracts strictly filtered to update_date < 2022-01-01."""
    ds = load_dataset("open-index/open-arxiv", split="train", streaming=True)
    for row in ds:
        date = str(row.get("update_date") or "")
        if not date or date >= "2022-01-01":
            continue
        # Anti-shortcut fix: raw arXiv abstracts hard-wrap every ~80 chars. Unwrap them
        # so the detector cannot cheat by spotting fixed-width line breaks!
        abstract = re.sub(r"\s*\n\s*", " ", (row.get("abstract") or "")).strip()
        title = re.sub(r"\s+", " ", (row.get("title") or "")).strip()
        yield abstract, {"title": title, "categories": (row.get("categories") or "").strip()}


def iter_student() -> Iterator[tuple[str, dict]]:
    """PERSUADE 2.0 student essays (grades 6–12, collected 2019–2020)."""
    ds = load_dataset("nlpatunt/D_persuade_2", split="train", streaming=True)
    for row in ds:
        yield (row.get("full_text") or ""), {
            "prompt": (row.get("prompt_name") or "").strip(),
            "assignment": (row.get("assignment") or "").strip()[:300],
            "ell_status": str(row.get("ell_status") or ""),
        }


def iter_esl() -> Iterator[tuple[str, dict]]:
    """Feedback Prize ELL essays (grades 8–12, collected pre-2022 for Kaggle Aug–Nov 2022)."""
    ds = load_dataset("tcapelle/feedback-prize-english-language-learning-fluency", split="train", streaming=True)
    for row in ds:
        yield (row.get("full_text") or ""), {}


def iter_email() -> Iterator[tuple[str, dict]]:
    """Enron emails (ends 2002) — strictly HELD OUT as our out-of-distribution (OOD) test."""
    ds = load_dataset("snoop2head/enron_aeslc_emails", split="train", streaming=True)
    for row in ds:
        raw = (row.get("text") or "").replace("\r\n", "\n")
        # Strip leading SMTP header fields (`Date: ... Body:` and optional `Cc:` / `Bcc:`).
        m = re.search(r"\bBody:\s*", raw)
        if m:
            raw = raw[m.end():]
        raw = re.sub(r"^(?:(?:Cc|Bcc|Subject|From|To):[^\n]*\n|\s)+", "", raw, flags=re.I)
        paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", raw)]
        yield "\n\n".join(p for p in paras if p), {}


IN_DOMAINS = [
    ("reviews", iter_reviews),
    ("news", iter_news),
    ("wikipedia", iter_wikipedia),
    ("qa", iter_qa),
    ("creative", iter_creative),
    ("books", iter_books),
    ("scientific", iter_scientific),
    ("student", iter_student),
    ("esl", iter_esl),
]

OOD_DOMAINS = [
    ("email", iter_email),
]


# ---------------------------------------------------------------------------
# Collection & Splitting
# ---------------------------------------------------------------------------

def collect_domain(domain: str, loader_fn, max_docs: int) -> list[dict]:
    """Stream, clean, length-filter, and exact-deduplicate up to max_docs for one domain."""
    records: list[dict] = []
    seen_hashes: set[str] = set()

    pbar = tqdm(total=max_docs, desc=f"{domain:11s}", unit="doc", leave=True)
    for raw_text, meta in loader_fn():
        text = clean_text(raw_text)
        n = word_count(text)
        if n < MIN_WORDS or n > MAX_WORDS:
            continue
        h = dedup_hash(text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        records.append({
            "id": f"{domain}_{len(records):06d}",
            "domain": domain,
            "text": text,
            "n_words": n,
            "meta": meta,
        })
        pbar.update(1)
        if len(records) >= max_docs:
            break
    pbar.close()
    return records


def split_domain(records: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """Partition one domain into strictly disjoint golden / dev / train / mining splits.

    Proportions (capped so giant domains don't drown out smaller ones):
      - golden : 15% (cap 15,000) — untouched true-FPR holdout
      - dev    :  3% (cap  2,500) — threshold calibration & model selection
      - train  : 20% (cap 15,000) — source pool for Round 0 synthetic mirrors
      - mining : everything left  — large pool for Round 1+ hard-negative mining
    """
    shuffled = list(records)
    rng.shuffle(shuffled)
    n = len(shuffled)

    n_golden = min(15_000, max(1, int(n * 0.15)))
    n_dev = min(2_500, max(1, int(n * 0.03)))
    n_train = min(15_000, max(1, int(n * 0.20)))

    i1 = n_golden
    i2 = i1 + n_dev
    i3 = i2 + n_train
    return {
        "golden": shuffled[:i1],
        "dev": shuffled[i1:i2],
        "train": shuffled[i2:i3],
        "mining": shuffled[i3:],
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified pre-2022 human pool and splits.")
    ap.add_argument("--max-per-domain", type=int, default=100_000,
                    help="Max cleaned docs to collect per domain (default: 100000)")
    ap.add_argument("--ood-max", type=int, default=15_000,
                    help="Max OOD (Enron email) docs to collect (default: 15000)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "mining": [], "golden": [], "ood": []}
    summary: dict[str, dict] = {}
    samples: dict[str, dict] = {}

    for domain, loader_fn in IN_DOMAINS:
        docs = collect_domain(domain, loader_fn, max_docs=args.max_per_domain)
        parts = split_domain(docs, rng)
        for split_name, part_docs in parts.items():
            splits[split_name].extend(part_docs)
        summary[domain] = {
            "total": len(docs),
            "avg_words": round(sum(d["n_words"] for d in docs) / max(1, len(docs)), 1),
            **{k: len(v) for k, v in parts.items()},
        }
        if docs:
            samples[domain] = docs[0]

    for domain, loader_fn in OOD_DOMAINS:
        docs = collect_domain(domain, loader_fn, max_docs=args.ood_max)
        rng.shuffle(docs)
        splits["ood"].extend(docs)
        summary[domain] = {
            "total": len(docs),
            "avg_words": round(sum(d["n_words"] for d in docs) / max(1, len(docs)), 1),
            "ood": len(docs),
        }
        if docs:
            samples[domain] = docs[0]

    # Shuffle combined splits so domains are interleaved cleanly.
    for split_name, recs in splits.items():
        rng.shuffle(recs)
        write_jsonl(OUT_DIR / f"{split_name}.jsonl", recs)

    manifest = {
        "seed": SEED,
        "min_words": MIN_WORDS,
        "max_words": MAX_WORDS,
        "split_totals": {k: len(v) for k, v in splits.items()},
        "by_domain": summary,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/pool_manifest.json").write_text(json.dumps(manifest, indent=2))
    Path("results/pool_samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False))

    print("\n=== Human Pool Summary ===")
    print(f"{'domain':12s} {'total':>8s} {'avg_w':>6s} {'train':>7s} {'dev':>6s} {'golden':>7s} {'mining':>8s}")
    for dom, s in summary.items():
        print(
            f"{dom:12s} {s['total']:8d} {s['avg_words']:6.1f} "
            f"{s.get('train', 0):7d} {s.get('dev', 0):6d} "
            f"{s.get('golden', 0):7d} {s.get('mining', 0):8d}"
        )
    print("\nTotals:", manifest["split_totals"])
    print("Saved splits to data/splits/ and manifest+samples to results/")

    # Flush and exit cleanly (datasets streaming occasionally keeps background threads alive).
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
