"""Step 2: Generate non-leaky AI "synthetic mirrors" via Together AI.

This generates the AI writing for the classifier (see Pangram paper Sec 4.2).
For each human document we generate an AI twin matched on topic, domain, and
length across 7 open-weight training model families (plus 4 held-out open-weight
families reserved for unseen-generator evaluation). Supports four `--mode`
options and optional `--domains` filtering:

  - `fresh` (default): prevents leaking verbatim human phrasing into the mirror:
      * 1-step metadata-direct domains (news, qa, creative, scientific, student):
        prompt the LLM directly from the dataset's title/question/prompt.
      * 2-step brief-then-write domains (academic_body, web_prose, wikipedia,
        tech_qa, reviews, books, esl): extract a 1-2 sentence neutral topic brief
        with a fast model, then ask the target model to write fresh from the brief.
  - `continuation`: splits `>=220w` documents at a sentence boundary near 90-130w
    and asks the LLM to continue seamlessly (storing the exact human continuation).
  - `edit`: asks the LLM to copy-edit/polish `80-750w` documents, rejecting outputs
    below 45% original length or above 0.78 word-trigram overlap, and assigning a
    continuous `soft_label = clip(1 - trigram_overlap, 0.35, 0.95)`.
  - `scholarly`: 2-step brief-then-write mode producing citation-, Table/Figure-,
    and quantitative-rich academic paper excerpts (up to 700w).

Cost & safety guarantees:
  - Models are configured to suppress reasoning tokens (flags tested in Step 0).
  - Every API call logs exact tokens & USD cost to logs/usage.jsonl.
  - Enforces both a per-run `--budget` guard and a hard $1,000 global project cap.
  - Resumable (skips already-completed source_ids) and lock-protected.

Usage:
  .venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
      --out data/mirrors_v2/r0_train_fresh.jsonl --mode fresh --n 40000 \
      --roster train --budget 25 --tag v2_r0_fresh

  .venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
      --out data/mirrors_v3/r0_train_scholarly.jsonl --mode scholarly \
      --domains academic_body --n 5000 --roster train --budget 8 --tag v3_scholarly
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Model roster: pricing ($/1M tokens) & verified zero-reasoning flags (Step 0)
# ---------------------------------------------------------------------------

API_BASE = "https://api.together.xyz/v1"
USAGE_LOG = Path("logs/usage.jsonl")
GLOBAL_BUDGET_CAP_USD = 1000.0
MIN_WORDS = 50

# Cheap, fast zero-reasoning model used only for Step-A topic briefs.
BRIEF_MODEL = "Qwen/Qwen3.8-Flash"

MODELS: dict[str, dict] = {
    # --- 7 training families (zero-reasoning verified, avg ~$0.19/M in, $0.68/M out) ---
    "Qwen/Qwen3.8-Flash": {
        "group": "train", "in": 0.15, "out": 0.47, "stream": True,
        "extra": {"reasoning_effort": "none"},
    },
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL": {
        "group": "train", "in": 0.15, "out": 0.50, "stream": False,
        "extra": {"reasoning_effort": "none"},
    },
    "zai-org/GLM-5.3-Flash": {
        "group": "train", "in": 0.15, "out": 0.50, "stream": False,
        "extra": {"reasoning_effort": "low"},
    },
    "MiniMaxAI/MiniMax-M3.1-Flash": {
        "group": "train", "in": 0.15, "out": 0.60, "stream": False,
        "extra": {"reasoning_effort": "none"},
    },
    "openai/gpt-oss-120b": {
        "group": "train", "in": 0.15, "out": 0.60, "stream": False,
        "extra": {"reasoning_effort": "minimal"},
    },
    "thinkingmachines/Inkling-2-Small": {
        "group": "train", "in": 0.30, "out": 1.00, "stream": False,
        "extra": {"reasoning_effort": "none"},
    },
    "deepseek-ai/DeepSeek-V4.1-Flash": {
        "group": "train", "in": 0.30, "out": 1.20, "stream": False,
        "extra": {"reasoning_effort": "none"},
    },
    # --- 4 held-out unseen generator families (eval-only, NEVER trained on) ---
    "moonshotai/Kimi-K3.1-Pro": {
        "group": "heldout", "in": 2.00, "out": 10.00, "stream": False,
        "extra": {"reasoning_effort": "none"},
    },
    "tencent/Hy4": {
        "group": "heldout", "in": 0.83, "out": 2.50, "stream": False,
        "extra": {"chat_template_kwargs": {"thinking": False}},
    },
    "stepfun-ai/Step-5": {
        "group": "heldout", "in": 1.00, "out": 2.70, "stream": False,
        "extra": {"reasoning_effort": "low"},
    },
    "elorian-labs/glimpse-1.0": {
        "group": "heldout", "in": 0.60, "out": 3.00, "stream": False,
        "extra": {"chat_template_kwargs": {"thinking": False}},
    },
}


# ---------------------------------------------------------------------------
# Minimal, thread-safe Together API client + hard spend tracker
# ---------------------------------------------------------------------------

class BudgetExceeded(RuntimeError):
    pass


class SpendTracker:
    """Logs every API call to logs/usage.jsonl and enforces per-run + global caps."""

    def __init__(self, run_budget: float, tag: str) -> None:
        self.lock = threading.Lock()
        self.run_budget = run_budget
        self.tag = tag
        self.run_spend = 0.0
        self.global_spend = self._load_existing_spend()
        USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_existing_spend() -> float:
        if not USAGE_LOG.exists():
            return 0.0
        total = 0.0
        with USAGE_LOG.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total += float(json.loads(line).get("cost_usd", 0.0))
        return total

    def check(self) -> None:
        with self.lock:
            if self.global_spend >= GLOBAL_BUDGET_CAP_USD:
                raise BudgetExceeded(f"Global cap ${GLOBAL_BUDGET_CAP_USD:.2f} reached (${self.global_spend:.2f}).")
            if self.run_spend >= self.run_budget:
                raise BudgetExceeded(f"Run budget ${self.run_budget:.2f} reached (${self.run_spend:.2f}).")

    def record(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        spec = MODELS[model]
        cost = (prompt_tokens * spec["in"] + completion_tokens * spec["out"]) / 1e6
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tag": self.tag,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": round(cost, 7),
        }
        with self.lock:
            self.run_spend += cost
            self.global_spend += cost
            with USAGE_LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return cost


def call_together(
    client: httpx.Client,
    model: str,
    prompt: str,
    max_tokens: int,
    tracker: SpendTracker,
    temperature: float = 0.7,
    retries: int = 5,
) -> tuple[str, int, int]:
    """One Together chat completion (handles streaming-only models & transient 429/5xx)."""
    tracker.check()
    spec = MODELS[model]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        **spec["extra"],
    }

    for attempt in range(retries):
        try:
            if spec["stream"]:
                text, ptok, ctok = _call_stream(client, body)
            else:
                r = client.post("/chat/completions", json=body)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if r.status_code != 200:
                    raise RuntimeError(f"{model} HTTP {r.status_code}: {r.text[:160]}")
                data = r.json()
                text = (data["choices"][0]["message"].get("content") or "").strip()
                usage = data.get("usage") or {}
                ptok = int(usage.get("prompt_tokens", 0))
                ctok = int(usage.get("completion_tokens", 0))

            tracker.record(model, ptok, ctok)
            return text, ptok, ctok
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(f"{model}: failed after {retries} retries")


def _call_stream(client: httpx.Client, body: dict) -> tuple[str, int, int]:
    """Minimal SSE streaming helper for models that require stream=True."""
    stream_body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    parts, usage = [], {}
    with client.stream("POST", "/chat/completions", json=stream_body) as r:
        if r.status_code == 429 or r.status_code >= 500:
            raise httpx.TransportError(f"Transient stream HTTP {r.status_code}")
        if r.status_code != 200:
            raise RuntimeError(f"Stream HTTP {r.status_code}: {r.read().decode()[:160]}")
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            obj = json.loads(chunk)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
    return "".join(parts).strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


# ---------------------------------------------------------------------------
# Non-leaky mirror prompt builders (fresh, continuation, edit) + cleaning
# ---------------------------------------------------------------------------

NO_META = (
    "Do not include a title, section headings, word count, or any introductory "
    "or concluding commentary - output ONLY the text itself."
)

PREAMBLE_RE = re.compile(
    r"^(?:sure|certainly|here(?:'s| is)|of course|okay)[^\n]{0,120}:\s*\n+",
    flags=re.I,
)

EDIT_PROMPTS = [
    (
        "Edit and polish the following passage for clarity, flow, and readability while "
        "preserving all facts, arguments, and technical details. Keep roughly the same length. "
        f"{NO_META}\n\n"
    ),
    (
        "Revise the following draft so it reads smoothly and professionally, tightening "
        "awkward phrasing and improving sentence structure without changing the meaning or length. "
        f"{NO_META}\n\n"
    ),
    (
        "Rewrite this passage in clearer, more polished prose while keeping every core point "
        f"and roughly the same word count. {NO_META}\n\n"
    ),
    (
        "Copy-edit the text below for publication quality, smoothing transitions and refining "
        f"word choice while keeping the original substance intact. {NO_META}\n\n"
    ),
    (
        "Improve the style, cohesion, and conciseness of this passage while preserving all "
        f"technical claims and keeping a similar length. {NO_META}\n\n"
    ),
]


def _pick_variant(doc_id: str, options: list[str]) -> str:
    return options[sum(ord(c) for c in doc_id) % len(options)]


def trigram_overlap(human_text: str, ai_text: str) -> float:
    """Fraction of AI word 3-grams that appear verbatim in the human text."""
    hw = re.findall(r"[a-z0-9']+", human_text.lower())
    aw = re.findall(r"[a-z0-9']+", ai_text.lower())
    if len(hw) < 3 or len(aw) < 3:
        return 1.0
    h3 = set(zip(hw, hw[1:], hw[2:]))
    a3 = list(zip(aw, aw[1:], aw[2:]))
    return sum(1 for g in a3 if g in h3) / len(a3)


def split_for_continuation(text: str) -> tuple[str, str] | None:
    """Split a long passage at a clean sentence boundary near 90-130 words."""
    words = text.split()
    if len(words) < 220:
        return None
    # Search for a sentence-ending token between word 80 and word 140.
    split_idx = None
    for idx in range(85, min(145, len(words) - 100)):
        if words[idx].endswith((".", "?", "!")) and not re.match(r"^(?:Dr|Mr|Mrs|Ms|Prof|Fig|Eq|Sec|Ref|No|St|vs|al|e\.g|i\.e)\.$", words[idx], re.I):
            split_idx = idx + 1
            break
    if split_idx is None:
        split_idx = 110
    prefix = " ".join(words[:split_idx]).strip()
    cont = " ".join(words[split_idx:]).strip()
    if len(cont.split()) < 100:
        return None
    return prefix, cont


def summarize_topic(client: httpx.Client, doc: dict, tracker: SpendTracker) -> str:
    """Step A (text-only domains): distill a 1-2 sentence neutral brief without copying phrasing."""
    excerpt = " ".join(doc["text"].split()[:400])
    prompt = (
        f"In 1 to 2 plain sentences, describe the specific subject, setting, and tone "
        f"of this {doc['domain']} text so another writer could write a brand-new piece "
        f"on the same topic. Do NOT copy phrases or quote sentences. Output ONLY the brief.\n\n"
        f"{excerpt}"
    )
    brief, _, _ = call_together(client, BRIEF_MODEL, prompt, max_tokens=160, tracker=tracker, temperature=0.3)
    return " ".join(brief.split())


def build_mirror_prompt(client: httpx.Client, doc: dict, tracker: SpendTracker) -> tuple[str, str]:
    """Return (mirror_prompt, brief_or_metadata_label) for fresh-mode generation."""
    domain = doc["domain"]
    n_words = min(int(doc["n_words"]), 1200)
    meta = doc.get("meta") or {}
    did = doc["id"]

    # --- 1-step metadata-direct domains (LLM never sees the human wording) ---
    if domain == "news" and meta.get("title"):
        tmpl = _pick_variant(did, [
            'Write a news article for the headline: "{title}". Aim for about {n} words. {no_meta}',
            'Draft a journalistic report matching the headline "{title}" in roughly {n} words. {no_meta}',
            'Compose a realistic news story under the headline "{title}" (~{n} words). {no_meta}',
        ])
        return tmpl.format(title=meta["title"], n=n_words, no_meta=NO_META), f"headline: {meta['title']}"

    if domain == "qa" and meta.get("question"):
        tmpl = _pick_variant(did, [
            'Write a clear, conversational Reddit r/explainlikeimfive answer to: "{q}". Around {n} words. {no_meta}',
            'Answer this everyday question in accessible, plain language: "{q}" (~{n} words). {no_meta}',
        ])
        return tmpl.format(q=meta["question"], n=n_words, no_meta=NO_META), f"question: {meta['question']}"

    if domain == "creative" and meta.get("prompt"):
        tmpl = _pick_variant(did, [
            'Write a short story based on this prompt: "{p}". Around {n} words. {no_meta}',
            'Compose a piece of fiction inspired by: "{p}" (roughly {n} words). {no_meta}',
        ])
        return tmpl.format(p=meta["prompt"], n=n_words, no_meta=NO_META), f"prompt: {meta['prompt']}"

    if domain == "scientific" and meta.get("title"):
        cat = meta.get("categories") or meta.get("field") or "science"
        tmpl = _pick_variant(did, [
            'Write a scholarly abstract for a paper titled "{title}" (field: {cat}). Around {n} words. {no_meta}',
            'Draft an arXiv-style academic abstract for "{title}" in {cat} (~{n} words). {no_meta}',
            'Compose a concise research paper abstract titled "{title}" ({cat}), about {n} words long. {no_meta}',
        ])
        return tmpl.format(title=meta["title"], cat=cat, n=n_words, no_meta=NO_META), f"paper ({cat}): {meta['title']}"

    if domain == "student" and (meta.get("assignment") or meta.get("prompt")):
        task = meta.get("assignment") or meta.get("prompt")
        label = f"essay prompt: {meta.get('prompt') or task[:80]}"
        prompt = f'Write a student essay responding to this assignment: "{task}". Around {n_words} words. {NO_META}'
        return prompt, label

    # --- 2-step brief-then-write domains ---
    brief = summarize_topic(client, doc, tracker)
    if domain == "reviews":
        rating = meta.get("rating", 4)
        prompt = f"Write a {rating}-star customer review matching this brief: {brief} Around {n_words} words. {NO_META}"
        return prompt, f"{rating}-star brief: {brief}"

    if domain == "academic_body":
        field = meta.get("field") or "academic research"
        title = meta.get("title") or ""
        t_part = f' from a paper titled "{title[:140]}"' if title else ""
        tmpl = _pick_variant(did, [
            "Write a body section{t} in {field} covering this brief: {b} Use standard scholarly prose (around {n} words). {no_meta}",
            "Draft a multi-paragraph {field} research paper excerpt{t} based on: {b} Aim for ~{n} words in formal academic style. {no_meta}",
        ])
        return tmpl.format(t=t_part, field=field, b=brief, n=n_words, no_meta=NO_META), f"{field} brief: {brief}"

    style_map = {
        "wikipedia": "a multi-paragraph neutral Wikipedia encyclopedia article excerpt",
        "books": "a literary book excerpt matching the setting, era, and narrative voice",
        "esl": "a straightforward student essay written in clear, everyday English",
        "email": "a realistic workplace email",
        "web_prose": "a natural web article or blog post matching the subject and tone",
        "tech_qa": "a clear technical Q&A explanation or forum answer",
    }
    kind = style_map.get(domain, f"a {domain} passage")
    prompt = f"Write {kind} based on this brief: {brief} Around {n_words} words. {NO_META}"
    return prompt, f"brief: {brief}"


def build_scholarly_prompt(client: httpx.Client, doc: dict, tracker: SpendTracker) -> tuple[str, str]:
    """Return (prompt, label) for citation- and quantitative-rich empirical paper mirrors."""
    brief = summarize_topic(client, doc, tracker)
    n_words = min(int(doc["n_words"]), 700)
    meta = doc.get("meta") or {}
    field = meta.get("field") or "economics and empirical social science"
    title = meta.get("title") or ""
    t_part = f' from a working paper titled "{title[:140]}"' if title else ""
    tmpl = _pick_variant(doc["id"], [
        (
            "Write a realistic empirical {field} working-paper body excerpt{t} covering this brief: {b} "
            "Write in dense journal prose (~{n} words) and naturally weave in realistic inline author-year "
            "citations such as (Author and Author, 2019; Author et al., 2021), pointers to tables or figures "
            "(e.g., Table 2, Column 3; Figure 1, Panel A; Section 3.2), and concrete quantitative findings "
            "(point estimates, standard errors, or p-values). {no_meta}"
        ),
        (
            "Draft an academic research paper body section{t} in {field} based on: {b} Aim for ~{n} words "
            "of realistic scholarly prose that includes parenthetical or bracketed literature citations, "
            "explicit references to empirical tables, appendix specifications, or equations, and specific "
            "numerical results or sample sizes. {no_meta}"
        ),
        (
            "Compose a multi-paragraph {field} paper excerpt (introduction or empirical results){t} matching "
            "this brief: {b} Target ~{n} words. Match the surface style of a published working paper, "
            "including inline citations (Author et al., 2018), Table/Figure/Section references, and brief "
            "statistical or notation expressions where natural. {no_meta}"
        ),
    ])
    return tmpl.format(t=t_part, field=field, b=brief, n=n_words, no_meta=NO_META), f"scholarly ({field}): {brief}"


def build_continuation_prompt(doc: dict) -> tuple[str, str, str] | None:
    """Return (prompt, label, human_continuation) for continuation mode."""
    parts = split_for_continuation(doc["text"])
    if parts is None:
        return None
    prefix, human_cont = parts
    target_w = min(900, len(human_cont.split()))
    domain = doc["domain"]
    field = (doc.get("meta") or {}).get("field") or domain
    prompt = (
        f"Continue the following {field} passage seamlessly in the exact same style, register, "
        f"and level of detail for about {target_w} words. Do NOT repeat the text given below - "
        f"start immediately where it leaves off. {NO_META}\n\n{prefix}"
    )
    return prompt, f"continuation ({field}, prefix {len(prefix.split())}w)", human_cont


def build_edit_prompt(doc: dict) -> tuple[str, str] | None:
    """Return (prompt, label) for AI-edit / polish mode."""
    if doc["n_words"] < 80 or doc["n_words"] > 750:
        return None
    tmpl = _pick_variant(doc["id"], EDIT_PROMPTS)
    return tmpl + doc["text"], f"edit ({doc['domain']}, {doc['n_words']}w)"


def clean_mirror(raw: str) -> str | None:
    """Strip common LLM boilerplate preambles/markdown titles and enforce MIN_WORDS."""
    text = raw.replace("\r\n", "\n").strip()
    text = PREAMBLE_RE.sub("", text).strip()
    # Strip a stray markdown "# Title" line if the model ignored NO_META.
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].lstrip().startswith("#"):
        text = "\n".join(lines[1:]).strip()
    if len(text.split()) < MIN_WORDS:
        return None
    return text


# ---------------------------------------------------------------------------
# Balanced sampling & parallel resumable generation
# ---------------------------------------------------------------------------

def select_balanced(docs: list[dict], n: int, seed: int) -> list[dict]:
    """Sample `n` documents evenly across domains (spilling over if small domains max out)."""
    if n <= 0 or n >= len(docs):
        return list(docs)
    rng = random.Random(seed)
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_dom[d["domain"]].append(d)
    for lst in by_dom.values():
        rng.shuffle(lst)

    selected: list[dict] = []
    domains = sorted(by_dom.keys())
    idx = {d: 0 for d in domains}
    while len(selected) < n:
        progressed = False
        for d in domains:
            if idx[d] < len(by_dom[d]) and len(selected) < n:
                selected.append(by_dom[d][idx[d]])
                idx[d] += 1
                progressed = True
        if not progressed:
            break
    return selected


def write_sample_pairs_md(path: Path, human_by_id: dict[str, dict], mirrors: list[dict], per_domain: int = 2) -> None:
    """Write a clean Markdown file of Human vs. AI pairs for manual inspection."""
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for m in mirrors:
        if len(by_dom[m["domain"]]) < per_domain:
            by_dom[m["domain"]].append(m)

    lines = ["# Pilot Human vs. AI Mirror Pairs (Manual Inspection)\n"]
    for dom in sorted(by_dom.keys()):
        lines.append(f"## Domain: `{dom}`\n")
        for i, m in enumerate(by_dom[dom], 1):
            h_text = m.get("human_text") or human_by_id[m["source_id"]]["text"]
            h_words = m.get("human_words", len(h_text.split()))
            mode = m.get("mode", "fresh")
            sl = m.get("soft_label", 1.0)
            lines.append(f"### {dom} #{i} [{mode}, y={sl}] - `{m['model']}` | Human {h_words}w vs. AI {m['n_words']}w")
            lines.append(f"**Conditioning ({m['prompt_label'][:180]})**\n")
            lines.append("**Human (pre-2022):**")
            lines.append(f"> {h_text[:900].replace(chr(10), chr(10) + '> ')}\n")
            lines.append("**AI Mirror:**")
            lines.append(f"> {m['text'][:900].replace(chr(10), chr(10) + '> ')}\n")
            lines.append("---\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic AI mirrors via Together AI.")
    ap.add_argument("--source", type=Path, required=True, help="Input human JSONL (e.g. data/splits_v2/train.jsonl)")
    ap.add_argument("--out", type=Path, required=True, help="Output mirror JSONL path")
    ap.add_argument("--mode", choices=["fresh", "continuation", "edit", "scholarly"], default="fresh")
    ap.add_argument("--domains", nargs="+", default=None, help="Optional domain filter (e.g. academic_body scientific)")
    ap.add_argument("--n", type=int, default=600, help="Number of docs to mirror (0 = all)")
    ap.add_argument("--roster", choices=["train", "heldout"], default="train")
    ap.add_argument("--workers", type=int, default=16, help="Concurrent API workers")
    ap.add_argument("--budget", type=float, default=5.0, help="Max USD spend for THIS run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="pilot", help="Run tag logged to logs/usage.jsonl")
    ap.add_argument("--sample-pairs", type=Path, default=None, help="Optional Markdown file of side-by-side pairs")
    args = ap.parse_args()

    load_dotenv(".env")
    api_key = os.environ.get("TOGETHER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("TOGETHER_API_KEY is not set in .env or environment.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock_file = (args.out.parent / f".{args.out.name}.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another process is already writing to {args.out}.")

    source_docs = [json.loads(line) for line in args.source.open(encoding="utf-8") if line.strip()]
    if args.domains:
        allow = set(args.domains)
        source_docs = [d for d in source_docs if d["domain"] in allow]
    if args.mode == "continuation":
        source_docs = [d for d in source_docs if d["n_words"] >= 220]
    elif args.mode == "edit":
        source_docs = [d for d in source_docs if 80 <= d["n_words"] <= 750]
    target_docs = select_balanced(source_docs, args.n, seed=args.seed)
    human_by_id = {d["id"]: d for d in target_docs}

    # Resume support: skip any source_id already written to --out or its .rejected sibling.
    rejected_path = args.out.with_suffix(".rejected.jsonl")
    done_ids: set[str] = set()
    existing_mirrors: list[dict] = []
    for p in (args.out, rejected_path):
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec["source_id"])
                    if p == args.out:
                        existing_mirrors.append(rec)

    roster = [m for m, spec in MODELS.items() if spec["group"] == args.roster]
    pending = [
        (doc, roster[i % len(roster)])
        for i, doc in enumerate(target_docs)
        if doc["id"] not in done_ids
    ]
    print(f"Target: {len(target_docs)} docs | Already done: {len(done_ids)} | Pending: {len(pending)}")
    print(f"Roster ({args.roster}): {len(roster)} models | Run budget: ${args.budget:.2f}")

    tracker = SpendTracker(run_budget=args.budget, tag=args.tag)
    client = httpx.Client(
        base_url=API_BASE,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "open-pangram/0.1"},
        timeout=90.0,
        limits=httpx.Limits(max_connections=args.workers + 8, max_keepalive_connections=args.workers),
    )

    write_lock = threading.Lock()
    ok_count, rej_count, err_count = 0, 0, 0
    new_mirrors: list[dict] = []
    per_model_stats = defaultdict(lambda: {"ok": 0, "rej": 0, "err": 0, "ptok": 0, "ctok": 0})

    def process_one(doc: dict, model: str) -> None:
        nonlocal ok_count, rej_count, err_count
        human_cont: str | None = None
        try:
            if args.mode == "fresh":
                prompt, label = build_mirror_prompt(client, doc, tracker)
                target_w = doc["n_words"]
            elif args.mode == "scholarly":
                prompt, label = build_scholarly_prompt(client, doc, tracker)
                target_w = min(int(doc["n_words"]), 700)
            elif args.mode == "continuation":
                built = build_continuation_prompt(doc)
                if built is None:
                    return
                prompt, label, human_cont = built
                target_w = len(human_cont.split())
            else:  # edit
                built = build_edit_prompt(doc)
                if built is None:
                    return
                prompt, label = built
                target_w = doc["n_words"]

            # Generous output cap (~3x target words, min 600); billing is usage-based.
            max_tok = max(600, min(3500, int(target_w * 3.0)))
            raw, ptok, ctok = call_together(client, model, prompt, max_tokens=max_tok, tracker=tracker)
            cleaned = clean_mirror(raw)
        except BudgetExceeded:
            raise
        except Exception as e:
            with write_lock:
                err_count += 1
                per_model_stats[model]["err"] += 1
                with rejected_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"source_id": doc["id"], "domain": doc["domain"], "model": model, "mode": args.mode, "error": str(e)[:200]}) + "\n")
            return

        # Mode-specific quality checks & soft-label computation.
        rej_reason: str | None = None
        soft_label = 1.0
        overlap: float | None = None
        if cleaned is None:
            rej_reason = "under_min_words"
        elif args.mode == "edit":
            if len(cleaned.split()) < int(0.45 * doc["n_words"]):
                rej_reason = "edit_too_short"
            else:
                overlap = round(trigram_overlap(doc["text"], cleaned), 4)
                if overlap > 0.78:
                    rej_reason = f"edit_too_verbatim({overlap:.2f})"
                else:
                    soft_label = round(min(0.95, max(0.35, 1.0 - overlap)), 4)

        with write_lock:
            per_model_stats[model]["ptok"] += ptok
            per_model_stats[model]["ctok"] += ctok
            if rej_reason is not None:
                rej_count += 1
                per_model_stats[model]["rej"] += 1
                with rejected_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"source_id": doc["id"], "domain": doc["domain"], "model": model, "mode": args.mode, "reason": rej_reason, "raw": raw[:300]}) + "\n")
            else:
                ok_count += 1
                per_model_stats[model]["ok"] += 1
                rec = {
                    "id": f"ai_{args.mode}_{doc['id']}",
                    "source_id": doc["id"],
                    "domain": doc["domain"],
                    "model": model,
                    "mode": args.mode,
                    "soft_label": soft_label,
                    "n_words": len(cleaned.split()),
                    "human_words": len(human_cont.split()) if human_cont else doc["n_words"],
                    "prompt_label": label,
                    "text": cleaned,
                }
                if human_cont is not None:
                    rec["human_text"] = human_cont
                if overlap is not None:
                    rec["edit_overlap"] = overlap
                new_mirrors.append(rec)
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_one, doc, model) for doc, model in pending]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=args.tag, unit="doc"):
                fut.result()
    except BudgetExceeded as e:
        print(f"\nSTOPPED EARLY: {e}")
    finally:
        client.close()

    all_mirrors = existing_mirrors + new_mirrors
    if args.sample_pairs and all_mirrors:
        write_sample_pairs_md(args.sample_pairs, human_by_id, all_mirrors, per_domain=2)
        print(f"Wrote readable Human vs. AI pairs to {args.sample_pairs}")

    cost_per_1k = (tracker.run_spend / max(1, ok_count)) * 1000
    print(f"\n=== Summary ({args.tag}) ===")
    print(f"OK: {ok_count} | Rejected (<50w): {rej_count} | Errors: {err_count}")
    print(f"Run spend: ${tracker.run_spend:.4f} (${cost_per_1k:.2f} / 1k mirrors) | Global spend: ${tracker.global_spend:.4f} / ${GLOBAL_BUDGET_CAP_USD:.2f}")
    for m in sorted(per_model_stats):
        s = per_model_stats[m]
        avg_c = s["ctok"] / max(1, s["ok"] + s["rej"])
        print(f"  {m:40s} ok={s['ok']:4d} rej={s['rej']:2d} err={s['err']:2d} avg_out_tok={avg_c:5.0f}")


if __name__ == "__main__":
    main()
