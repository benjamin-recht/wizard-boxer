# Wizard Boxer (A cheap, open AI text detector)

Wizard Boxer is an open-source and open-data reimplementation of the [Pangram](http://pangram.com) AI text detector. I used Google Neon to mimic the pipeline proposed in the original [Pangram paper](https://arxiv.org/abs/2402.14873). 
1. Gather human writing samples from before November 2022.
2. For each human example, generate an AI twin. ("Synthetic Mirrors") 
3. Build your favorite binary classifier on this paired training set.
4. Gather more human data and look for false positives. Add these to the training set. ("Hard Negative Mining")
5. GOTO 3

This repo provides a script that runs out of the box and also serves as a readable, end-to-end tutorial runnable on an Apple Silicon laptop or a remote GPU server.

This version (`v0.3.0`) used
1. A final training set of 68,786 binary paired examples, drawn and hard-negative mined from a 736,917-doc corpus of pre-Nov-2022 writing (plus 15,000 `peS2o` academic abstracts). (See `01_build_pool.py` for description.)
2. ~37 dollars (`$36.55` from scratch) of queries to open-weight models hosted on Together AI for AI text generation, including 5,000 citation- and table-rich scholarly mirrors. (See `02_generate_mirrors.py`.) No closed-weight models were used for training data.
3. A standard neural-network classifier fine-tuned from the ModernBERT-base model with PDF/whitespace normalization, binary edit filtering (`--min-soft-label 0.55`), and symmetric scholarly/PDF augmentation (`--pdf-aug 0.35`).

At its default operating point (`--operating-point fpr_0.001`), the neural model achieves a `0.060%` FPR (`63 / 105,322`, with `0.000%` on `academic_body`) with `98.52%` F1 on Pangram's public `editlens_iclr` benchmark (`99.18%` at the 50% threshold) and `95%–98%` recall on unseen 2026 closed-weight models (`96%–99%` at `@ 50%`). If you want an ultra-low false positive rate, you can set `--operating-point fpr_0.0001`. This yields a `0.0047%` FPR (`5 / 105,322`, ~1 in 21,000 — lower than Pangram 4.1's advertised `0.009%` FPR), with `94.7%` F1 on `editlens_iclr` (`0.000%` human FPR) and `78%–92%` recall on 2026 closed-weight models. Crucially, unlike `v0.2.0`, `v0.3.0` stays robust under NBER-style PDF extraction artifacts (`94.5%` `@ 50%` / `83.5%` `@ strict` on 182 frontier passages with injected citations, tables, footnotes, inline math, and hard `\n` wraps, up from `28.6%` / `8.2%`).

Also, for kicks, I included a simple detector fit by logistic regression on a Bag of Words representation (word bigrams and character n-grams). This yields a 39 MiB linear classifier running in under half a second on a CPU. It's surprisingly not bad. At its strict operating point (`--operating-point fpr_0.0001`), the Bag-of-Words model gets a `0.019%` False Positive Rate (`20 / 105,322`, ~1 in `5,266`) on the holdout set, `87.6%` F1 on Pangram's public `editlens_iclr` benchmark, and `69%–79%` recall on unseen 2026 frontier models (`80.8%` under NBER PDF artifacts). At the 50% threshold, its FPR is `0.329%`, `editlens_iclr` F1 is `96.6%`, and 2026 frontier recall is `89%–100%`.

| Model | Holdout FPR | `editlens_iclr` F1 (binary) | Frontier Recall | NBER/PDF Stress (`182` Frontier) |
| :--- | :---: | :---: | :---: | :---: |
| **Pangram 4.1 (advertised)\*** | `0.009%` | — | `99.6%`\* | — |
| **Neural (`@ 50%`)** | `0.174%` | `99.18%` | `96%–99%` | `94.5%` |
| **Neural (default `fpr_0.001`)** | `0.060%` | `98.52%` | `95%–98%` | `93.4%` |
| **Neural (strict `fpr_0.0001`)** | `0.0047%` | `94.71%` | `78%–92%` | `83.5%` |
| **BoW (`@ 50%`)** | `0.329%` | `96.61%` | `89%–100%` | `96.2%` |
| **BoW (strict `fpr_0.0001`)** | `0.019%` | `87.57%` | `69%–79%` | `80.8%` |

*\*Pangram 4.1 numbers are their figures and were not evaluated on our holdout or 2026 probe. They charge too much money for that.*

---

## Two Ways to Use This Repo

### 1. Just Run the Trained Detector (`standalone/`)

Everything needed to score text lives inside [`standalone/`](standalone/). Trained weights are hosted on [GitHub Releases](https://github.com/benjamin-recht/wizard-boxer/releases) and automatically downloaded, SHA-256 verified, and cached in `~/.cache/wizard-boxer/` on first run (no Git LFS or login required):

```sh
cd standalone

# Default: v3 full ModernBERT-base neural detector (auto-uses Apple MPS / CUDA / CPU)
uv run predict.py --file essay.txt

# Strict ~0.005% ("1 in 20,000") FPR operating point + per-window scores on long papers
uv run predict.py --file paper.txt --operating-point fpr_0.0001 --show-windows

# Pipe from clipboard or stdin
pbpaste | uv run predict.py

# Fast CPU Bag-of-Words detector (39 MiB cache, <0.5s, zero PyTorch required with pip)
uv run predict.py --model bow --file essay.txt

# Run both side-by-side + 50/50 average
uv run predict.py --model both --file essay.txt

# Compare directly against previous releases (v2 or the original $16.53 v1 prototype)
uv run predict.py --version v2 --file paper.txt
uv run predict.py --version v1 --file essay.txt
```

See [`standalone/README.md`](standalone/README.md) for `pip` instructions, sliding-window flags, and cache options.

### 2. Follow or Reproduce the Full Tutorial Pipeline (Repo Root)

Each step is one short, linear Python file:

| File | Role |
| :--- | :--- |
| `00_probe_together.py` | Probe live Together AI serverless models, pricing, and zero-reasoning flags. |
| `01_build_pool.py` | Stream 12 strictly verified pre-Nov-2022 English domains (736,917 docs, plus `peS2o` econ/social-science abstracts) with anti-shortcut hygiene into `train`, `dev`, `mining`, `golden`, and `ood` (Enron) splits. |
| `02_generate_mirrors.py` | Generate non-leaky topic/length-matched AI mirrors via Together AI across 3 modes (`fresh`, `continuation`, and soft-labeled `edit`) with strict spend caps. |
| `data_utils.py` | Neutral formatting normalization (NFKC, PDF run-on fix, optional digit masking), matched pairing, sliding windows, and dev-set FPR threshold calibration (`1%`, `0.1%`, `0.01%`). |
| `03_train_bow.py` | Word (1-2g) + character (`char_wb` 3-5g) TF-IDF + L2 Logistic Regression with two-round bracketing `C` sweep on `dev`. |
| `04_train_neural.py` | Local `ModernBERT-base` classifier: `--mode frozen` (cached embeddings + `C` sweep) and `--mode finetune` (all 22 layers or last-K blocks + calibrated scalar head + soft labels). |
| `05_mine_hard_negatives.py` | Stream the `mining.jsonl` human pool and harvest false positives for Pangram Algorithm 1 hard-negative mining (supports multi-round exclusion). |
| `06_evaluate.py` | Unified evaluator for `bow`, `neural-frozen`, and `neural-finetune` across holdout, per-domain/ESL fairness, unseen generators, and OOD Enron. |
| `07_eval_editlens.py` | Zero-shot benchmark on Pangram's public `pangram/editlens_iclr` dataset (binary + AI-edited co-written splits + OOD Enron). |
| `08_probe_frontier.py` | Zero-shot evaluation probe on live closed frontier models (`claude-sonnet-5-5`, `gpt-5.5`, `gemini-3.5-flash`). |
| `09_stress_test_pdf.py` | Automated NBER/PDF artifact stress test (inline citations, Table/Figure refs, footnotes, inline math, and hard `\n` line wrapping). |
| `predict.py` | CLI scorer with automatic sliding-window aggregation for any saved tutorial checkpoint in `models/`. |

---

## Headline Results (`v0.3.0`, Trained 100% on Open-Weights Mirrors)

Neither `v3_r0_bow` nor `v3_r0_ft` was trained on any Anthropic, OpenAI, Google, or EditLens data. All thresholds are calibrated strictly on `dev.jsonl`.

### Holdout & OOD (`results/eval_v3_r0_ft_full.json`, `results/eval_v3_r0_bow_full.json`)

| Detector | `v2` Golden `105k` FPR (`@0.5` / `@0.1%` / `@0.01%` cal) | Academic Body `12k` / Scientific `12k` (`@0.01%` cal) | ESL `586` / News `9k` / Reviews `9k` (`@0.01%` cal) | OOD Enron `15k` (`@0.01%` cal) | `peS2o` Econ/SocSci Abstracts `3k` (`@0.01%` FPR / Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v3_r0_bow`** (TF-IDF + L2 LR) | `0.329%` / `0.138%` / `0.019%` (`20/105k`) | `0.000%` / `0.058%` | `0.000%` / `0.011%` / `0.011%` | **`0.000%`** | — |
| **`v3_r0_ft`** (`ModernBERT-base`, all 22 layers) | `0.174%` / **`0.060%`** / **`0.0047%`** (`5/105k`) | **`0.000%`** / **`0.017%`** | **`0.000%`** / **`0.000%`** / **`0.000%`** | **`0.000%`** | **`0.000%`** (`0/3k`) / **`97.5%`** (AUC `0.9999`) |

### External, PDF Stress-Test, & Closed-Weight Benchmarks (Zero-Shot)

- **NBER/PDF Artifact Stress Test (`results/stress_test_pdf_frontier_v3.json`, `182` Frontier AI passages with citations, tables, footnotes, inline math, & 12w `\n` wraps):**
  - `v3_r0_ft`: median **`1.0000`**, p10 **`0.9995`**, recall **`94.5%`** (`@0.5`) / **`93.4%`** (`@0.1%` cal) / **`83.5%`** (`@0.01%` cal) — up from `28.6%` / `8.2%` in `v0.2.0` (`v2_r2_ft`).
  - `v3_r0_bow`: median **`0.9969`**, recall **`96.2%`** (`@0.5`) / **`92.3%`** (`@0.1%` cal) / **`80.8%`** (`@0.01%` cal) — up from `80.2%` / `47.3%` in `v0.2.0`.
- **Public `pangram/editlens_iclr` (`results/eval_editlens_v3_r0.json` — Claude Sonnet 4, GPT-4.1, Gemini 2.5 Flash, Llama-3.3-70B):**
  - `test` (6,041 docs): `v3_r0_ft` hits Binary **ROC-AUC `0.9994`**, **F1 `99.18%`** (`@0.5`, `98.6%` rec) / **`98.52%`** (`@0.1%` cal); at `@0.01%` cal: **`0.000%` human FPR (`0/2,010`)**, `90.0%` recall. `ai_edited` recall jumped to **`48.2%`** (`@0.5`) and **`24.0%`** (`@0.01%`, nearly 2× `v0.2.0`).
  - OOD `test_enron` (6,147 docs): `v3_r0_ft` hits Binary **ROC-AUC `0.9962`**, **`88.2%` recall** (`@0.5`) / **`30.9%` recall at `0.000%` FPR** (`@0.01%`); `ai_edited` recall jumped `27.6% -> 35.3%` (`@0.5`) and `2.9% -> 10.3%` (`@0.01%`).
- **2026 Closed-Model Probe (`results/eval_frontier_v3_r0.json`, vs. 20k holdout):**
  - `v3_r0_ft` (`@0.5` / `@0.1%` cal): `gpt-5.5` **`99.0%` / `98.0%`** (AUC `0.9999`), `claude-sonnet-5-5` **`97.0%` / `95.0%`** (AUC `0.9997`), `gemini-3.5-flash` **`95.8%` / `95.8%`** (AUC `0.9999`).

### Evolution: `v0.1.0` (`$16.53`) -> `v0.2.0` (`$32.50`) -> `v0.3.0` (`$36.55`)

Previous releases are preserved at Git tags [`v0.1.0`](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.1.0) and [`v0.2.0`](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.2.0) and remain runnable via `--version v1` and `--version v2`. After `v0.2.0`, real-world testing on PDF-extracted NBER economics working papers (issue [`#2`](https://github.com/benjamin-recht/wizard-boxer/issues/2)) revealed that `v2`'s 22-layer neural model had learned a "PDF/citations/tables = human" shortcut from `peS2o` and was suppressed on academic edits by `0.35` soft labels. `v0.3.0` fixed all three with PDF/whitespace normalization, Option 1 binary filtering (`--min-soft-label 0.55`), symmetric scholarly/PDF augmentation, and `5,000` citation-rich scholarly mirrors (`+$4.05`):

| Metric | `v0.1.0` (`r1_ft`, `$16.53`) | `v0.2.0` (`v2_r2_ft`, `$32.50`) | **`v0.3.0` (`v3_r0_ft`, `$36.55`)** |
| :--- | :---: | :---: | :---: |
| Strict Golden FPR (`fpr_0.0001`) | `0.095%` (`@0.1%`, `108k`) | `0.0104%` (`11/105k`) | **`0.0047%` (`5/105k`)** |
| `peS2o` Econ/SocSci Abstracts (`3k`, `@0.01%`) | — | `0.033%` FPR / `98.0%` rec | **`0.000%` FPR / `97.5%` rec** |
| NBER/PDF Stress Test (`182` Frontier, `@0.5` / `@0.01%`) | — | `28.6%` / `8.2%` | **`94.5%` / `83.5%`** |
| Zero-shot `editlens/test` F1 (`@0.5`) | `95.4%` | `99.63%` | **`99.18%`** (`ai_edited` `+4.7` pts) |
| Zero-shot `claude-5.5` / `gpt-5.5` (`@0.5`) | `90.0%` / `97.0%` | `97.0%` / `100.0%` | **`97.0%` / `99.0%`** |

---

## Reproducing the Pipeline

### Setup

```sh
# Local environment (macOS Apple Silicon or Linux)
uv sync --extra neural

# Copy .env.example -> .env and set TOGETHER_API_KEY (plus HF_TOKEN for EditLens)
cp .env.example .env
```

For editing locally and running on a remote GPU machine, set `REMOTE_HOST` and `REMOTE_PATH` in `.env` and use the helper targets in `Makefile` (`make sync`, `make remote CMD="..."`, `make remote-bg NAME=... CMD="..."`, `make pull-results`).

### End-to-End `v0.2.0` Commands

```sh
# 1. Build verified pre-Nov-2022 12-domain human splits ($0)
.venv/bin/python 01_build_pool.py --out-dir data/splits_v2

# 2. Generate Round 0 mirrors across fresh, continuation, and edit modes (~$29.23)
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v2/r0_train_fresh.jsonl --mode fresh --n 40000 --roster train --budget 25 --tag v2_r0_fresh
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v2/r0_train_cont.jsonl --mode continuation --n 10000 --roster train --budget 8 --tag v2_r0_cont
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v2/r0_train_edit.jsonl --mode edit --n 6000 --roster train --budget 6 --tag v2_r0_edit
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/dev.jsonl \
    --out data/mirrors_v2/r0_dev_fresh.jsonl --mode fresh --n 2500 --roster train --budget 3 --tag v2_r0_dev
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/dev.jsonl \
    --out data/mirrors_v2/r0_heldout_fresh.jsonl --mode fresh --n 1200 --roster heldout --budget 8 --tag v2_r0_heldout

# 3. Train Round 0 digit-masked BoW and full 22-layer ModernBERT-base detectors
.venv/bin/python 03_train_bow.py --mask-digits \
    --train-human data/splits_v2/train.jsonl \
    --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl data/mirrors_v2/r0_train_cont.jsonl data/mirrors_v2/r0_train_edit.jsonl \
    --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
    --out models/v2_r0_bow
.venv/bin/python 04_train_neural.py --mode finetune --epochs 2 --unfreeze-last-k 0 \
    --mask-digits --soft-labels --batch-size 16 \
    --train-human data/splits_v2/train.jsonl \
    --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl data/mirrors_v2/r0_train_cont.jsonl data/mirrors_v2/r0_train_edit.jsonl \
    --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
    --out models/v2_r0_ft

# 4. Round 1 & Round 2 hard-negative mining + mirroring (~$2.57 total)
.venv/bin/python 05_mine_hard_negatives.py \
    --models models/v2_r0_bow models/v2_r0_ft --mining data/splits_v2/mining.jsonl \
    --out data/mirrors_v2/r1_mined_human.jsonl --report results/mining_v2_r1.json
.venv/bin/python 02_generate_mirrors.py --source data/mirrors_v2/r1_mined_human.jsonl \
    --out data/mirrors_v2/r1_mined_mirrors.jsonl --mode fresh --n 0 --roster train --budget 10 --tag v2_r1_mined
# (Retrain v2_r1_*, mine remaining FPs with --exclude data/mirrors_v2/r1_mined_human.jsonl,
#  optionally mix in peS2o econ/social-science abstracts [+$0.71], and retrain v2_r2_*)

# 5. Evaluate on full 105k holdout + 15k OOD Enron + EditLens + Frontier probe
.venv/bin/python 06_evaluate.py --model models/v2_r2_ft \
    --golden data/splits_v2/golden.jsonl --golden-limit 0 \
    --ai-eval data/mirrors_v2/r0_dev_fresh.jsonl --ai-heldout data/mirrors_v2/r0_heldout_fresh.jsonl \
    --ood data/splits_v2/ood.jsonl --ood-limit 0 --out results/eval_v2_r2_ft_full.json
.venv/bin/python 07_eval_editlens.py --models models/v2_r2_bow models/v2_r2_ft \
    --out results/eval_editlens_v2_r2.json
.venv/bin/python 08_probe_frontier.py --eval-only --models models/v2_r2_bow models/v2_r2_ft \
    --golden data/splits_v2/golden.jsonl --out results/eval_frontier_v2_r2.json

# 6. Score any text or paper with your trained checkpoint
.venv/bin/python predict.py --model models/v2_r2_ft --file paper.txt --operating-point fpr_0.0001 --show-windows
```

---

## License

Code and Bag-of-Words weights are licensed under the [MIT License](LICENSE). The released `ModernBERT-base` fine-tuned weights (`v3_r0_ft.safetensors` in `v0.3.0`, `v2_r2_ft.safetensors` in `v0.2.0`, and `r1_ft_delta.safetensors` in `v0.1.0`) are derived from `answerdotai/ModernBERT-base` (Apache-2.0); see [NOTICE](NOTICE) for attribution details.
