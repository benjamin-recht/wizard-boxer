"""Step 1: Build a verified pre-ChatGPT (< 2022-11-01) human text pool and splits.

This script streams 12 in-domain English sources plus 1 out-of-distribution
(OOD) domain from Hugging Face, applies neutral formatting hygiene and exact
deduplication, and partitions the corpus into disjoint splits for training,
calibration, hard-negative mining, and holdout evaluation.

Current Pool (v2, seed=42, 736,917 total docs in results/pool_v2_manifest.json)
------------------------------------------------------------------------------
Every document satisfies 50 <= n_words <= 1500, passes normalized-text exact
deduplication (16-hex SHA-256 prefix), and has strictly verified pre-Nov-2022
provenance (PRE_CHATGPT_CUTOFF = "2022-11-01").

In-domain sources (12 domains, 721,917 docs):
  1. scientific (cap 100k; 99,976 docs, avg 143.6w)
     Source: `open-index/open-arxiv` (monthly Parquet shards, 2000-01 to 2022-10).
     50% from 2000-2017 and 50% from 2018-Oct 2022; per-year subject caps limit
     physics subfields to 25% (2018-2022) or 40% (2000-2017) and any other
     primary subject (cs, stat, econ, q-bio, math, etc.) to 30%.
  2. academic_body (cap 80k; 80,000 docs, avg 498.9w)
     Source: `common-pile/peS2o_filtered` (2000 <= year <= 2022, created < cutoff).
     Strips title, abstract, and References/Bibliography tail; chunks paper bodies
     into 280-460w windows (150-700w kept, max 4/paper, filtered by `is_clean_prose`),
     capped at 12% per primary field (prioritizing Economics, Computer Science,
     Mathematics, Political Science, Sociology, Psychology, Physics). Grouped
     by `paper_id` so splits are paper-disjoint.
  3. web_prose (cap 80k; 79,837 docs, avg 434.1w)
     Source: `HuggingFaceFW/fineweb` (`CC-MAIN-2022-40`, `CC-MAIN-2021-43`,
     `CC-MAIN-2020-45`, evenly split). English only (language_score >= 0.90),
     date < cutoff, 100-1200w, filtered by `is_clean_prose`.
  4. wikipedia (cap 80k; 80,000 docs, avg 193.7w)
     Source: `rumbleFTW/wikipedia-20220301-en-raw` (March 1, 2022 snapshot).
     Collects multi-paragraph article prose up to ~320w (minimum 150w), skipping
     section headings and stopping before References/See Also/External Links.
  5. tech_qa (cap 60k; 60,000 docs, avg 421.4w)
     Source: `common-pile/stackexchange_filtered` (created < cutoff, non-meta
     sites). Drops code-heavy posts (`>=2` fenced blocks or `>12` indented lines),
     keeps 80-1000w prose filtered by `is_clean_prose`.
  6. news (cap 60k; 60,000 docs, avg 392.2w)
     Source: `vblagoje/cc_news` (2017-2019 CommonCrawl news; year < 2022 guard).
  7. reviews (cap 60k; 60,000 docs, avg 161.1w)
     Source: `Yelp/yelp_review_full` (2015 Yelp dataset, 1-5 star ratings).
  8. qa (cap 60k; 60,000 docs, avg 214.3w)
     Source: `Pavithree/eli5` (2011-2019 Reddit ELI5; highest-scored answer kept).
  9. creative (cap 60k; 60,000 docs, avg 507.7w)
     Source: `euclaise/writingprompts` (2011-2018 Reddit WritingPrompts; Penn
     Treebank pre-tokenization artifacts repaired via `detokenize_ptb`).
 10. books (cap 60k; 60,000 docs, avg 493.8w)
     Source: `manu/project_gutenberg` (pre-1928 public-domain English books).
     Strips Gutenberg headers/footers and underscore italics; chunks into varied
     260-580w windows (up to 25 chunks/book, skipping first 2). Grouped by
     `book_id` so splits are book-disjoint.
 11. student (cap 20k; 18,195 docs, avg 411.2w)
     Source: `nlpatunt/D_persuade_2` (2021 PERSUADE 2.0 student essays).
 12. esl (cap 5k; 3,909 docs, avg 430.7w)
     Source: `tcapelle/feedback-prize-english-language-learning-fluency` (2022
     Kaggle ELL fluency essays; used to audit non-native false positive rates).

Out-of-distribution (OOD) source (1 domain, 15,000 docs):
 13. email (cap 15k; 15,000 docs, avg 261.1w)
     Source: `snoop2head/enron_aeslc_emails` (2000-2002 Enron corpus; email
     headers stripped and hard-wrapped lines unwrapped). Held out entirely in
     `ood.jsonl` and never used for training, dev calibration, or mining.

Splits & Outputs (`data/splits_v2/`):
  Each in-domain source is partitioned via group-aware shuffling (`group_id`
  for `academic_body` and `books`, document `id` otherwise) into 4 disjoint sets:
    - golden.jsonl : 15% per domain (capped at 12,000) -> 105,322 docs (untouched holdout)
    - dev.jsonl    :  3% per domain (capped at  2,000) ->  19,477 docs (tuning & calibration)
    - train.jsonl  : 20% per domain (capped at 15,000) -> 136,437 docs (Round 0 training pool)
    - mining.jsonl : remaining docs                    -> 460,681 docs (hard-negative mining)
    - ood.jsonl    : all Enron emails                  ->  15,000 docs (OOD human holdout)
  Also writes `results/pool_v2_manifest.json` and `results/pool_v2_samples.json`.

Changelog (v1 -> v2)
--------------------
v1 (`v0.1.0`, 737,104 total docs across 9 in-domain sources + Enron OOD) had
several narrow-scoping issues exposed by testing on modern academic papers and
external holdout libraries. v2 keeps the same total scale (~737k docs) while
fixing every diagnosed gap:
  1. Added 3 new domains (`academic_body`, `web_prose`, `tech_qa`) and rebalanced
     per-domain caps from a flat 100k across 7 large domains to 100k/80k/60k
     across 10 large domains (lowering per-domain `golden` cap from 15k to 12k
     and `dev` cap from 2.5k to 2k to keep overall split sizes comparable).
  2. Fixed `scientific` (`open-arxiv`): v1 streamed chronologically from 1991,
     accidentally collecting 100% 1991-2002 theoretical physics (45% raw LaTeX,
     zero cs/stat/econ, avg 116.4w). v2 stratifies 50/50 across 2000-2017 and
     2018-Oct 2022 with per-subject caps (avg 143.6w).
  3. Fixed `wikipedia`: v1 kept short ~100w lead stubs (avg 102.6w) that caused
     roughly half of v1's golden false positives. v2 requires >=150w across
     multiple paragraphs (avg 193.7w) and cuts trailing reference sections.
  4. Added group-aware splitting (`split_domain` by `group_id`) for `books` and
     `academic_body`, eliminating chunk-level book leakage present in v1 `books`,
     and randomized `books` chunk lengths (260-580w) instead of a fixed target.
  5. Added `is_clean_prose()` filtering to reject tables, navigation boilerplate,
     code blocks, and heavy symbol/numeric debris in web, StackExchange, and
     academic body prose.

Usage:
  # Fast smoke test (200 docs/domain, ~30s):
  .venv/bin/python 01_build_pool.py --max-per-domain 200 --out-dir data/splits_v2_smoke

  # Full v2 pool on remote server:
  .venv/bin/python 01_build_pool.py --out-dir data/splits_v2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from datasets import load_dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MIN_WORDS = 50
MAX_WORDS = 1500
SEED = 42
PRE_CHATGPT_CUTOFF = "2022-11-01"

# Default per-domain caps (broad high-value domains get 100k; legacy single-site 60k).
DEFAULT_DOMAIN_CAPS: dict[str, int] = {
    "scientific": 100_000,
    "academic_body": 80_000,
    "web_prose": 80_000,
    "wikipedia": 80_000,
    "tech_qa": 60_000,
    "news": 60_000,
    "reviews": 60_000,
    "qa": 60_000,
    "creative": 60_000,
    "books": 60_000,
    "student": 20_000,
    "esl": 5_000,
}

# ---------------------------------------------------------------------------
# Neutral text hygiene
# ---------------------------------------------------------------------------

_REFS_RE = re.compile(r"\n\s*(?:references|bibliography|acknowledgements?)\s*\n", re.I)
_WIKI_STOP_RE = re.compile(r"^(?:==+\s*)?(?:references|see also|external links|notes|further reading|bibliography)\b", re.I)


def clean_text(text: str) -> str:
    """Normalize line endings and excessive blank lines; preserve style."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detokenize_ptb(text: str) -> str:
    """Fix Penn Treebank pre-tokenization quirks in WritingPrompts."""
    text = text.replace("`` ", '"').replace("``", '"')
    text = text.replace(" ''", '"').replace("''", '"')
    text = re.sub(r"\s+(n't|'s|'ve|'ll|'re|'m|'d)\b", r"\1", text, flags=re.I)
    text = re.sub(r"\s+’\s+(t|s|ve|ll|re|m|d)\b", r"’\1", text)  # curly form: "wasn ’ t", "I ’ d"
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text


def word_count(text: str) -> int:
    return len(text.split())


def dedup_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def is_clean_prose(text: str, min_avg_line: float = 30.0) -> bool:
    """Reject table dumps, code blocks, or heavy symbol/number debris."""
    words = text.split()
    if not words:
        return False
    # Reject if >28% of tokens contain no alphabetic letters (tables / raw equations).
    alpha_ratio = sum(1 for w in words if any(c.isalpha() for c in w)) / len(words)
    if alpha_ratio < 0.72:
        return False
    # Reject menu/nav/code lists with very short average line length.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 6 and (sum(len(ln) for ln in lines) / len(lines)) < min_avg_line:
        return False
    return True


def strip_gutenberg_boilerplate(text: str) -> str:
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if start:
        text = text[start.end():]
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if end:
        text = text[:end.start()]
    return text.strip()


def chunk_paragraphs(text: str, target_words: int = 380, unwrap_lines: bool = True) -> list[str]:
    """Group paragraphs into ~target_words prose windows."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf, n = [], [], 0
    for para in paragraphs:
        if unwrap_lines:
            para = re.sub(r"\s*\n\s*", " ", para)
        w = word_count(para)
        if w < 15:
            continue
        buf.append(para)
        n += w
        if n >= target_words:
            chunks.append("\n\n".join(buf))
            buf, n = [], 0
    return chunks


# ---------------------------------------------------------------------------
# Per-domain strictly pre-Nov-2022 loaders
# ---------------------------------------------------------------------------

def iter_scientific(target_docs: int) -> Iterator[tuple[str, dict]]:
    """arXiv abstracts from 2000-01 through 2022-10, stratified by era & subject.

    Allocates 50% to 2000-2017 (18 years) and 50% to 2018-2022 (5 years) and
    caps physics subfields at 25% (2018-2022) or 40% (2000-2017) and any other
    primary subject at 30% per year so cs/stat/econ/q-bio/math are well
    represented alongside physics.
    """
    early_years = list(range(2000, 2018))
    recent_years = list(range(2018, 2023))
    early_quota = max(1, (target_docs // 2) // len(early_years))
    recent_quota = max(1, (target_docs - early_quota * len(early_years)) // len(recent_years))
    # Process recent years first (or interleaved) so every era is sampled evenly.
    schedule = [(y, recent_quota, "2018-2022") for y in recent_years] + [
        (y, early_quota, "2000-2017") for y in early_years
    ]
    rng = random.Random(SEED)

    for yr, quota, era in schedule:
        max_month = 10 if yr == 2022 else 12
        months = [f"data/{yr}/{yr}-{m:02d}.parquet" for m in range(1, max_month + 1)]
        rng.shuffle(months)
        phys_cap = max(1, int(quota * (0.25 if yr >= 2018 else 0.40)))
        other_cap = max(1, int(quota * 0.30))
        cat_counts: Counter[str] = Counter()
        got = 0

        try:
            ds = load_dataset("open-index/open-arxiv", data_files=months, split="train", streaming=True)
        except Exception:
            continue

        for row in ds:
            if got >= quota:
                break
            abstract = re.sub(r"\s*\n\s*", " ", (row.get("abstract") or "")).strip()
            if word_count(abstract) < MIN_WORDS:
                continue
            cats = (row.get("categories") or "").strip()
            primary = cats.split()[0].split(".")[0] if cats else "other"
            fam = "physics" if primary in ("hep-ph", "hep-th", "hep-ex", "hep-lat", "cond-mat", "astro-ph", "gr-qc", "nucl-th", "nucl-ex", "quant-ph") else primary
            cap = phys_cap if fam == "physics" else other_cap
            if cat_counts[fam] >= cap:
                continue
            cat_counts[fam] += 1
            got += 1
            title = re.sub(r"\s+", " ", (row.get("title") or "")).strip()
            yield abstract, {"title": title, "categories": cats, "field": primary, "year": yr, "era": era}


def iter_academic_body(target_docs: int) -> Iterator[tuple[str, dict]]:
    """Pre-Nov-2022 full-text academic paper body windows from common-pile/peS2o_filtered."""
    ds = load_dataset("common-pile/peS2o_filtered", split="train", streaming=True)
    field_cap = max(20, int(target_docs * 0.12))
    field_counts: Counter[str] = Counter()
    rng = random.Random(SEED + 1)

    for row in ds:
        meta = row.get("metadata") or {}
        yr = meta.get("year")
        created = str(row.get("created") or "")
        if not isinstance(yr, int) or yr < 2000 or yr > 2022:
            continue
        if created and created >= PRE_CHATGPT_CUTOFF:
            continue

        fos = meta.get("s2fieldsofstudy") or meta.get("extfieldsofstudy") or ["Other"]
        # Prefer Economics / CS / Social Science / Math if listed among multiple fields.
        priority = ("Economics", "Computer Science", "Mathematics", "Political Science", "Sociology", "Psychology", "Physics")
        primary = next((f for f in priority if f in fos), fos[0])
        if field_counts[primary] >= field_cap:
            continue

        raw = (row.get("text") or "").strip()
        if word_count(raw) < 400:
            continue
        # Cut References/Bibliography tail.
        cut = [m.start() for m in _REFS_RE.finditer(raw) if m.start() > 0.35 * len(raw)]
        if cut:
            raw = raw[: cut[-1]]

        # Skip title + abstract (first 2 paragraphs) and chunk body into 280-460w windows.
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        if len(paras) < 4:
            continue
        body_text = "\n\n".join(paras[2:])
        chunks = chunk_paragraphs(body_text, target_words=rng.randint(280, 460), unwrap_lines=True)
        emitted = 0
        for ch in chunks:
            if emitted >= 4 or field_counts[primary] >= field_cap:
                break
            if word_count(ch) < 150 or word_count(ch) > 700 or not is_clean_prose(ch):
                continue
            field_counts[primary] += 1
            emitted += 1
            yield ch, {
                "group_id": f"pes2o_{row.get('id')}",
                "year": yr,
                "field": primary,
                "title": paras[0][:180],
            }


def iter_web_prose(target_docs: int) -> Iterator[tuple[str, dict]]:
    """Strictly pre-Nov-2022 English web prose from FineWeb CommonCrawl dumps."""
    dumps = ("CC-MAIN-2022-40", "CC-MAIN-2021-43", "CC-MAIN-2020-45")
    per_dump = max(1, target_docs // len(dumps) + 10)
    for dump in dumps:
        ds = load_dataset("HuggingFaceFW/fineweb", name=dump, split="train", streaming=True)
        got = 0
        for row in ds:
            if got >= per_dump:
                break
            if row.get("language") != "en" or float(row.get("language_score") or 0) < 0.90:
                continue
            date = str(row.get("date") or "")
            if date and date >= PRE_CHATGPT_CUTOFF:
                continue
            text = (row.get("text") or "").strip()
            w = word_count(text)
            if w < 100 or w > 1200 or not is_clean_prose(text):
                continue
            got += 1
            yield text, {"dump": dump, "date": date[:10]}


def iter_tech_qa(target_docs: int) -> Iterator[tuple[str, dict]]:
    """Pre-Nov-2022 technical & academic StackExchange Q&A prose."""
    ds = load_dataset("common-pile/stackexchange_filtered", split="train", streaming=True)
    for row in ds:
        created = str(row.get("created") or "")
        if not created or created >= PRE_CHATGPT_CUTOFF:
            continue
        raw = (row.get("text") or "").strip()
        # Drop code-heavy posts; keep readable explanatory prose.
        if raw.count("```") >= 2 or raw.count("    ") > 12:
            continue
        w = word_count(raw)
        if w < 80 or w > 1000 or not is_clean_prose(raw, min_avg_line=28.0):
            continue
        meta = row.get("metadata") or {}
        site = str(meta.get("site") or "")
        if ".meta." in site:
            continue
        yield raw, {"site": site, "year": created[:4]}


def iter_wikipedia(target_docs: int) -> Iterator[tuple[str, dict]]:
    """March 1, 2022 English Wikipedia multi-paragraph articles (>=150w, up to ~320w, no stubs)."""
    ds = load_dataset("rumbleFTW/wikipedia-20220301-en-raw", split="train", streaming=True)
    for row in ds:
        raw = (row.get("text") or "").strip()
        paras = [p.strip() for p in raw.split("\n") if p.strip()]
        buf, n = [], 0
        for p in paras:
            if _WIKI_STOP_RE.match(p):
                break
            if p.startswith("==") or word_count(p) < 12:
                continue
            buf.append(p)
            n += word_count(p)
            if n >= 320:
                break
        if n < 150:
            continue  # drop short 1-paragraph stubs that dominated v0.1.0 FPs
        yield "\n\n".join(buf), {}


def iter_reviews(target_docs: int) -> Iterator[tuple[str, dict]]:
    ds = load_dataset("Yelp/yelp_review_full", split="train", streaming=True)
    for row in ds:
        text = (row.get("text") or "").replace("\\n", "\n").replace('\\"', '"')
        yield text, {"rating": int(row.get("label", 2)) + 1}


def iter_news(target_docs: int) -> Iterator[tuple[str, dict]]:
    ds = load_dataset("vblagoje/cc_news", split="train", streaming=True)
    for row in ds:
        date = str(row.get("date") or "")
        if date and date[:4].isdigit() and int(date[:4]) >= 2022:
            continue
        yield (row.get("text") or ""), {"title": (row.get("title") or "").strip()}


def iter_qa(target_docs: int) -> Iterator[tuple[str, dict]]:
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


def iter_creative(target_docs: int) -> Iterator[tuple[str, dict]]:
    ds = load_dataset("euclaise/writingprompts", split="train", streaming=True)
    for row in ds:
        prompt = re.sub(r"^\s*\[[^\]]+\]\s*", "", (row.get("prompt") or "")).strip()
        prompt = detokenize_ptb(prompt)
        story = detokenize_ptb((row.get("story") or "").replace("<newline>", "\n"))
        yield story, {"prompt": prompt}


def iter_books(target_docs: int) -> Iterator[tuple[str, dict]]:
    """Project Gutenberg (pre-1928 books), varied chunk lengths, grouped by book_id."""
    ds = load_dataset("manu/project_gutenberg", split="en", streaming=True)
    rng = random.Random(SEED + 2)
    for row in ds:
        body = strip_gutenberg_boilerplate(row.get("text") or "")
        body = re.sub(r"_([^_\n]{1,80})_", r"\1", body)
        bid = str(row.get("id") or "")
        chunks = chunk_paragraphs(body, target_words=rng.randint(260, 580), unwrap_lines=True)
        for chunk in chunks[2 : 2 + 25]:
            yield chunk, {"book_id": bid, "group_id": f"book_{bid}"}


def iter_student(target_docs: int) -> Iterator[tuple[str, dict]]:
    ds = load_dataset("nlpatunt/D_persuade_2", split="train", streaming=True)
    for row in ds:
        yield (row.get("full_text") or ""), {
            "prompt": (row.get("prompt_name") or "").strip(),
            "assignment": (row.get("assignment") or "").strip()[:300],
            "ell_status": str(row.get("ell_status") or ""),
        }


def iter_esl(target_docs: int) -> Iterator[tuple[str, dict]]:
    ds = load_dataset("tcapelle/feedback-prize-english-language-learning-fluency", split="train", streaming=True)
    for row in ds:
        yield (row.get("full_text") or ""), {}


def iter_email(target_docs: int) -> Iterator[tuple[str, dict]]:
    ds = load_dataset("snoop2head/enron_aeslc_emails", split="train", streaming=True)
    for row in ds:
        raw = (row.get("text") or "").replace("\r\n", "\n")
        m = re.search(r"\bBody:\s*", raw)
        if m:
            raw = raw[m.end():]
        # Long Cc/Bcc lists wrap onto tab-indented lines ("\n\taddr@enron.com"); strip those too.
        raw = re.sub(r"^(?:(?:Cc|Bcc|Subject|From|To):[^\n]*(?:\n\t[^\n]*@[^\n]*)*\n|\s)+", "", raw, flags=re.I)
        paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", raw)]
        yield "\n\n".join(p for p in paras if p), {}


IN_DOMAINS = [
    ("scientific", iter_scientific),
    ("academic_body", iter_academic_body),
    ("web_prose", iter_web_prose),
    ("wikipedia", iter_wikipedia),
    ("tech_qa", iter_tech_qa),
    ("news", iter_news),
    ("reviews", iter_reviews),
    ("qa", iter_qa),
    ("creative", iter_creative),
    ("books", iter_books),
    ("student", iter_student),
    ("esl", iter_esl),
]

OOD_DOMAINS = [("email", iter_email)]


# ---------------------------------------------------------------------------
# Collection & Group-Aware Splitting
# ---------------------------------------------------------------------------

def collect_domain(domain: str, loader_fn, max_docs: int) -> list[dict]:
    records: list[dict] = []
    seen_hashes: set[str] = set()
    pbar = tqdm(total=max_docs, desc=f"{domain:13s}", unit="doc", leave=True)
    for raw_text, meta in loader_fn(max_docs):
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
    """Partition one domain into disjoint golden / dev / train / mining splits.

    Groups by `meta['group_id']` when present (e.g. paper_id, book_id) so chunks
    from the same book or paper never leak across train and holdout splits.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        gid = (r.get("meta") or {}).get("group_id") or r["id"]
        groups[gid].append(r)

    group_lists = list(groups.values())
    rng.shuffle(group_lists)
    ordered = [r for grp in group_lists for r in grp]
    n = len(ordered)

    t_golden = min(12_000, max(1, int(n * 0.15)))
    t_dev = min(2_000, max(1, int(n * 0.03)))
    t_train = min(15_000, max(1, int(n * 0.20)))

    # Assign whole groups sequentially to respect group boundaries cleanly.
    out: dict[str, list[dict]] = {"golden": [], "dev": [], "train": [], "mining": []}
    for grp in group_lists:
        if len(out["golden"]) < t_golden:
            out["golden"].extend(grp)
        elif len(out["dev"]) < t_dev:
            out["dev"].extend(grp)
        elif len(out["train"]) < t_train:
            out["train"].extend(grp)
        else:
            out["mining"].extend(grp)
    return out


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v2 broad pre-Nov-2022 human pool and splits.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/splits_v2"))
    ap.add_argument("--max-per-domain", type=int, default=0,
                    help="Override cap for every domain (0 = use DEFAULT_DOMAIN_CAPS)")
    ap.add_argument("--ood-max", type=int, default=15_000)
    ap.add_argument("--manifest", type=Path, default=Path("results/pool_v2_manifest.json"))
    ap.add_argument("--samples", type=Path, default=Path("results/pool_v2_samples.json"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "mining": [], "golden": [], "ood": []}
    summary: dict[str, dict] = {}
    samples: dict[str, dict] = {}

    for domain, loader_fn in IN_DOMAINS:
        cap = args.max_per_domain if args.max_per_domain > 0 else DEFAULT_DOMAIN_CAPS[domain]
        docs = collect_domain(domain, loader_fn, max_docs=cap)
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
        cap = min(args.max_per_domain, args.ood_max) if args.max_per_domain > 0 else args.ood_max
        docs = collect_domain(domain, loader_fn, max_docs=cap)
        rng.shuffle(docs)
        splits["ood"].extend(docs)
        summary[domain] = {
            "total": len(docs),
            "avg_words": round(sum(d["n_words"] for d in docs) / max(1, len(docs)), 1),
            "ood": len(docs),
        }
        if docs:
            samples[domain] = docs[0]

    for split_name, recs in splits.items():
        rng.shuffle(recs)
        write_jsonl(args.out_dir / f"{split_name}.jsonl", recs)

    manifest = {
        "seed": SEED,
        "pre_chatgpt_cutoff": PRE_CHATGPT_CUTOFF,
        "min_words": MIN_WORDS,
        "max_words": MAX_WORDS,
        "split_totals": {k: len(v) for k, v in splits.items()},
        "by_domain": summary,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2))
    args.samples.write_text(json.dumps(samples, indent=2, ensure_ascii=False))

    print("\n=== v2 Human Pool Summary ===")
    print(f"{'domain':14s} {'total':>8s} {'avg_w':>6s} {'train':>7s} {'dev':>6s} {'golden':>7s} {'mining':>8s}")
    for dom, s in summary.items():
        print(
            f"{dom:14s} {s['total']:8d} {s['avg_words']:6.1f} "
            f"{s.get('train', 0):7d} {s.get('dev', 0):6d} "
            f"{s.get('golden', 0):7d} {s.get('mining', 0):8d}"
        )
    print("\nTotals:", manifest["split_totals"])
    print(f"Saved splits to {args.out_dir}/")

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
