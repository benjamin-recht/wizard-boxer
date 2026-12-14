# Wizard Boxer (An open AI text detector)

Wizard Boxer is an open-source and open-data reimplementation of the [Pangram](http://pangram.com) AI text detector. I used Google Neon to mimic the pipeline proposed in the original [Pangram paper](https://arxiv.org/abs/2402.14873). 
1. Gather human writing samples from before November 2022.
2. For each human example, generate an AI twin. ("Synthetic Mirrors") 
3. Build your favorite binary classifier on this paired training set.
4. Gather more human data and look for false positives. Add these to the training set. ("Hard Negative Mining")
5. GOTO 3

This repo provides a script that runs out of the box and also serves as a readable, end-to-end tutorial runnable on an Apple Silicon laptop or a remote GPU server.

This version (`v0.3.1`) used
1. A final training set of 69,265 binary paired examples, drawn and hard-negative mined from a 736,917-doc corpus of pre-Nov-2022 writing. (See `01_build_pool.py` for description.)
2. `$36.71` of queries to open-weight models hosted on Together AI for AI text generation. (See `02_generate_mirrors.py`.) No closed-weight models were used for training data.
3. A standard neural-network classifier fine-tuned from the ModernBERT-base model.

At the 50% probability threshold (`--operating-point thr_0.5`), the neural model achieves a `0.110%` Holdout FPR (`116 / 105,322`) with `99.30%` F1 on Pangram's public `editlens_iclr` benchmark and `96%–99%` recall on unseen 2026 closed-weight models. At its default operating point (`--operating-point fpr_0.001`), it achieves a `0.070%` FPR (`74 / 105,322`), `99.10%` F1 on `editlens_iclr`, and `96%–99%` recall on 2026 closed-weight models. If you want an ultra-low false positive rate, you can set `--operating-point fpr_0.0001` (strict). This yields a `0.0095%` FPR (`10 / 105,322`, ~1 in 10,532 — right alongside Pangram 4.1's advertised `0.009%` FPR), with `97.70%` F1 on `editlens_iclr` (`0.000%` human FPR) and `92%–96%` recall on 2026 closed-weight models.

Also, for kicks, I included a simple detector fit by logistic regression on a Bag of Words representation (word bigrams and character n-grams). This yields a 39 MiB linear classifier running in under half a second on a CPU. It's surprisingly not bad. At the 50% threshold (`--operating-point thr_0.5`), its Holdout FPR is `0.324%` (`341 / 105,322`), `editlens_iclr` F1 is `96.71%`, and 2026 frontier recall is `89%–96%`. At its strict operating point (`--operating-point fpr_0.0001`), the Bag-of-Words model gets a `0.016%` Holdout FPR (`17 / 105,322`, ~1 in `6,195`), `85.24%` F1 on `editlens_iclr`, and `67%–75%` recall on unseen 2026 frontier models.

| Model | Holdout FPR | `editlens_iclr` F1 (binary) | Frontier Recall |
| :--- | :---: | :---: | :---: |
| **Pangram 4.1 (advertised)\*** | `0.009%` | — | `99.6%` |
| **Neural (`@ 50%`)** | `0.110%` | `99.30%` | `96%–99%` |
| **Neural (default `fpr_0.001`)** | `0.070%` | `99.10%` | `96%–99%` |
| **Neural (strict `fpr_0.0001`)** | `0.0095%` | `97.70%` | `92%–96%` |
| **BoW (`@ 50%`)** | `0.324%` | `96.71%` | `89%–96%` |
| **BoW (strict `fpr_0.0001`)** | `0.016%` | `85.24%` | `67%–75%` |

*\*Pangram 4.1 numbers are their figures and were not evaluated on our holdout or 2026 probe. They charge too much money for that.*

---

## Two Ways to Use This Repo

### 1. Just Run the Trained Detector (`standalone/`)

Everything needed to score text lives inside [`standalone/`](standalone/). Trained weights are hosted on [GitHub Releases](https://github.com/benjamin-recht/wizard-boxer/releases) and automatically downloaded, SHA-256 verified, and cached in `~/.cache/wizard-boxer/` on first run (no Git LFS or login required):

```sh
cd standalone

# Default: v3 full ModernBERT-base neural detector (auto-uses Apple MPS / CUDA / CPU)
uv run predict.py --file essay.txt

# Strict ~0.01% ("1 in 10,000") FPR operating point + per-window scores on long papers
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
| `01_build_pool.py` | Stream 12 strictly verified pre-Nov-2022 English domains (721,917 docs) plus 15,000 OOD Enron emails (736,917 docs total) with anti-shortcut hygiene into `train`, `dev`, `mining`, `golden`, and `ood` splits. |
| `02_generate_mirrors.py` | Generate non-leaky topic/length-matched AI mirrors via Together AI across 4 modes (`fresh`, `continuation`, soft-labeled `edit`, and citation-rich `scholarly`) with optional `--domains` filtering and strict spend caps. |
| `data_utils.py` | Neutral formatting normalization (NFKC, PDF run-on fix, optional digit masking, and optional `collapse_whitespace` PDF/whitespace cleanup), matched pairing, sliding windows, and dev-set FPR threshold calibration (`1%`, `0.1%`, `0.01%`). |
| `03_train_bow.py` | Word (1-2g) + character (`char_wb` 3-5g) TF-IDF + L2 Logistic Regression with two-round bracketing `C` sweep on `dev`. |
| `04_train_neural.py` | Local neural detectors: `--mode frozen` (`ModernBERT-base` embeddings + `C` sweep), `--mode finetune` (all 22 layers or last-K blocks, binary or soft-label BCE, `--min-soft-label`, and symmetric `--pdf-aug` scholarly/PDF augmentation), and `--mode causal-lora` (pure-PyTorch `bf16` LoRA on a causal LLM such as `Qwen/Qwen3-1.7B-Base` with zero extra deps). |
| `05_mine_hard_negatives.py` | Stream the `mining.jsonl` human pool and harvest false positives for Pangram Algorithm 1 hard-negative mining (supports multi-round exclusion). |
| `06_evaluate.py` | Unified evaluator for `bow`, `neural-frozen`, `neural-finetune`, and `causal-lora` across holdout, per-domain/ESL fairness, unseen generators, and OOD Enron. |
| `07_eval_editlens.py` | Zero-shot benchmark on Pangram's public `pangram/editlens_iclr` dataset (binary + AI-edited co-written splits + OOD Enron). |
| `08_probe_frontier.py` | Zero-shot evaluation probe on live closed frontier models (`claude-sonnet-5-5`, `gpt-5.5`, `gemini-3.5-flash`). |
| `09_stress_test_pdf.py` | Automated NBER/PDF artifact stress test (inline citations, Table/Figure refs, footnotes, inline math, and hard `\n` line wrapping). |
| `predict.py` | CLI scorer with automatic sliding-window aggregation for any saved tutorial checkpoint in `models/`. |

---

## Headline Results (`v0.3.1`, Trained 100% on Open-Weights Mirrors)

Neither `v3_r1_bow` nor `v3_r1_ft` was trained on any Anthropic, OpenAI, Google, or EditLens data. All thresholds are calibrated strictly on `dev.jsonl`.

### Holdout & OOD (`results/eval_v3_r1_ft_full.json`, `results/eval_v3_r1_bow_full.json`)

| Detector | `v2` Golden `105k` FPR (`@0.5` / `@0.1%` / `@0.01%` cal) | Academic Body `12k` / Scientific `12k` (`@0.01%` cal) | ESL `586` / News `9k` / Reviews `9k` (`@0.01%` cal) | OOD Enron `15k` (`@0.01%` cal) | `peS2o` Econ/SocSci Abstracts `3k` (`@0.01%` FPR / Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v3_r1_bow`** (TF-IDF + L2 LR) | `0.324%` / `0.135%` / `0.016%` (`17/105k`) | `0.000%` / `0.050%` | `0.000%` / `0.011%` / `0.011%` | **`0.000%`** | — |
| **`v3_r1_ft`** (`ModernBERT-base`, all 22 layers) | **`0.110%`** / `0.070%` / **`0.0095%`** (`10/105k`) | **`0.000%`** / `0.033%` | **`0.000%`** / **`0.000%`** / **`0.000%`** | `0.013%` (`2/15k`) | `0.033%` (`1/3k`) / **`99.0%`** (AUC `0.9998`) |

### External, PDF Stress-Test, & Closed-Weight Benchmarks (Zero-Shot)

- **NBER/PDF Artifact Stress Test (`results/stress_test_pdf_frontier_v3_r1.json`, `182` Frontier AI passages with citations, tables, footnotes, inline math, & 12w `\n` wraps):**
  - `v3_r1_ft`: median **`1.0000`**, p10 **`0.9996`**, recall **`97.3%`** (`@0.5`) / **`96.7%`** (`@0.1%` cal) / **`92.3%`** (`@0.01%` cal) — up from `28.6%` / `8.2%` in `v0.2.0` (`v2_r2_ft`) and `94.5%` / `83.5%` in `v0.3.0`.
  - `v3_r1_bow`: median **`0.9810`**, recall **`97.3%`** (`@0.5`) / **`92.9%`** (`@0.1%` cal) / `76.4%` (`@0.01%` cal).
- **Public `pangram/editlens_iclr` (`results/eval_editlens_v3_r1.json` — Claude Sonnet 4, GPT-4.1, Gemini 2.5 Flash, Llama-3.3-70B):**
  - `test` (6,041 docs): `v3_r1_ft` hits Binary **ROC-AUC `0.9997`**, **F1 `99.30%`** (`@0.5`, `98.8%` rec) / **`99.10%`** (`@0.1%` cal); at `@0.01%` cal: **`0.000%` human FPR (`0/2,010`)**, **`95.5%` recall (`97.70%` F1)**. `ai_edited` recall reached **`47.7%`** (`@0.5`) and **`31.3%`** (`@0.01%`, 2.4× `v0.2.0`).
  - OOD `test_enron` (6,147 docs): `v3_r1_ft` hits Binary **ROC-AUC `0.9975`**, **`86.6%` recall** (`@0.5`), **`82.5%` recall (`90.42%` F1) at `0.000%` FPR** (`@0.1%` cal), and **`54.9%` recall at `0.000%` FPR** (`@0.01%` cal).
- **2026 Closed-Model Probe (`results/eval_frontier_v3_r1.json`, vs. 20k holdout):**
  - `v3_r1_ft` (`@0.5` & `@0.1%` cal / `@0.01%` cal): `gpt-5.5` **`99.0%` / `96.0%`** (AUC `0.99995`), `claude-sonnet-5-5` **`97.0%` / `92.0%`** (AUC `0.9997`), `gemini-3.5-flash` **`95.8%` / `95.8%`** (AUC `0.9998`).

### Evolution: `v0.1.0` (`$16.53`) -> `v0.2.0` (`$32.50`) -> `v0.3.0` (`$36.55`) -> `v0.3.1` (`$36.71`)

Previous releases are preserved at Git tags [`v0.1.0`](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.1.0), [`v0.2.0`](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.2.0), and [`v0.3.0`](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.3.0) (`--version v1` and `--version v2` remain runnable directly). After `v0.2.0`, real-world testing on PDF-extracted NBER economics working papers (issue [`#2`](https://github.com/benjamin-recht/wizard-boxer/issues/2)) revealed that `v2`'s 22-layer neural model had learned a "PDF/citations/tables = human" shortcut from `peS2o` and was suppressed on academic edits by `0.35` soft labels. `v0.3.0` fixed all three with PDF/whitespace normalization, binary-only filtering (`--min-soft-label 0.55`), symmetric scholarly/PDF augmentation, and `5,000` citation-rich scholarly mirrors (`+$4.05`). **`v0.3.1`** adds one round of hard-negative mining (`573` newly mined FPs mirrored for `+$0.16`), cutting `@0.5` Golden FPR by 37% (`0.174% -> 0.110%`). Note that `v0.3.0`'s dev-calibrated `fpr_0.0001` threshold landed conservatively stricter (`0.0047%` Golden FPR vs. `0.0095%` for `v0.3.1`), so roughly half of the raw strict-column jump below reflects that FPR difference; in an independent 102k-doc matched-FPR check (issue [`#5`](https://github.com/benjamin-recht/wizard-boxer/issues/5)), Round 1 mining still improves strict recall across every split (`+3.1` pts on `editlens/test`, `+11.0` pts on `test_enron`, `+2.5` pts on `test_llama`, and `+3.0` pts on `ai_edited`):

| Metric | `v0.1.0` (`$16.53`) | `v0.2.0` (`$32.50`) | `v0.3.0` (`$36.55`) | **`v0.3.1` (`$36.71`)** |
| :--- | :---: | :---: | :---: | :---: |
| Strict Golden FPR (`fpr_0.0001`) | `0.095%` (`@0.1%`, `108k`) | `0.0104%` (`11/105k`) | `0.0047%` (`5/105k`) | **`0.0095%` (`10/105k`)** |
| NBER/PDF Stress Test (`182` Frontier, `@0.5` / `@0.01%`) | — | `28.6%` / `8.2%` | `94.5%` / `83.5%` | **`97.3%` / `92.3%`** |
| Zero-shot `editlens/test` F1 (`@0.5` / `@0.01%`) | `95.4%` / — | `99.63%` / `95.99%` | `99.18%` / `94.71%` | **`99.30%` / `97.70%`** |
| Zero-shot `claude-5.5` / `gpt-5.5` (`@0.01%` strict) | `90%` / `97%` (`@0.5`) | `92%` / `98%` | `78%` / `90%` | **`92%` / `96%`** |
| `peS2o` Econ/SocSci Abstracts (`3k`, `@0.01%`) | — | `0.033%` FPR / `98.0%` rec | `0.000%` FPR / `97.5%` rec | `0.033%` FPR / **`99.0%` rec** |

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

### Pre-Built Dataset (`brecht18/wizard-boxer-data`)

The exact pre-Nov-2022 human splits (`splits_v2/`, 751,917 docs including `peS2o` econ/social-science abstracts) and open-weights AI mirrors (`mirrors_v2/`, zero closed-model data) used to train and evaluate `v0.3.1` are published in Parquet format on Hugging Face: **[`brecht18/wizard-boxer-data`](https://huggingface.co/datasets/brecht18/wizard-boxer-data)** (with `manifest.json` and a Parquet-to-JSONL unpack snippet in the Dataset Card).

> **Note:** For apples-to-apples reproduction or evaluation against `v0.3.1`, use the published `splits_v2` files from Hugging Face rather than rebuilding with `01_build_pool.py`. Post-release hygiene fixes in PR `#3` (curly-apostrophe detokenization in `creative` and wrapped Enron headers in `ood`) shift `creative` document IDs from `creative_000523` onward and change split assignments relative to the published `v0.3.1` splits.

The exact **`69,265`** training pairs of `v3_r1_ft` / `v3_r1_bow` (`68,786` for `v3_r0_*` without the `v3_r1_mined_*` files) are produced with `--mask-digits --collapse-whitespace --min-soft-label 0.55` from:
- **`--train-human` (5 files):** `splits_v2/train.jsonl`, `splits_v2/pes2o_abs_train.jsonl`, `mirrors_v2/round1_mined_human.jsonl`, `mirrors_v2/round2_mined_human.jsonl`, `mirrors_v2/v3_r1_mined_human.jsonl`
- **`--train-mirrors` (10 files):** `mirrors_v2/round0_fresh.jsonl`, `round0_cont.jsonl`, `round0_edit.jsonl`, `round1_mined_mirrors.jsonl`, `round2_mined_mirrors.jsonl`, `round2_pes2o_abs_fresh.jsonl`, `round2_pes2o_abs_edit.jsonl`, `v3_scholarly_train.jsonl`, `v3_r1_mined_acad_mirrors.jsonl`, `v3_r1_mined_other_mirrors.jsonl`
- **`--dev-human` / `--dev-mirrors`:** `splits_v2/{dev,pes2o_abs_dev}.jsonl` and `mirrors_v2/{dev_fresh,dev_cont,dev_edit,dev_pes2o_abs,v3_scholarly_dev}.jsonl`

### End-to-End `v0.3.1` Commands

```sh
# 1. Build verified pre-Nov-2022 12-domain human splits + OOD Enron ($0)
.venv/bin/python 01_build_pool.py --out-dir data/splits_v2

# 2. Generate Round 0 mirrors across fresh, continuation, edit, and scholarly modes (~$33.28)
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v2/r0_train_fresh.jsonl --mode fresh --n 40000 --roster train --budget 25 --tag v2_r0_fresh
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v2/r0_train_cont.jsonl --mode continuation --n 10000 --roster train --budget 8 --tag v2_r0_cont
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v2/r0_train_edit.jsonl --mode edit --n 6000 --roster train --budget 6 --tag v2_r0_edit
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/train.jsonl \
    --out data/mirrors_v3/r0_train_scholarly.jsonl --mode scholarly --domains academic_body \
    --n 5000 --roster train --budget 8 --tag v3_r0_scholarly
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/dev.jsonl \
    --out data/mirrors_v2/r0_dev_fresh.jsonl --mode fresh --n 2500 --roster train --budget 3 --tag v2_r0_dev
.venv/bin/python 02_generate_mirrors.py --source data/splits_v2/dev.jsonl \
    --out data/mirrors_v2/r0_heldout_fresh.jsonl --mode fresh --n 1200 --roster heldout --budget 8 --tag v2_r0_heldout

# 3. Train Round 0 BoW and full 22-layer ModernBERT-base detectors (PDF hygiene + binary filtering + --pdf-aug)
.venv/bin/python 03_train_bow.py --mask-digits --collapse-whitespace --min-soft-label 0.55 \
    --train-human data/splits_v2/train.jsonl \
    --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl data/mirrors_v2/r0_train_cont.jsonl \
                    data/mirrors_v2/r0_train_edit.jsonl data/mirrors_v3/r0_train_scholarly.jsonl \
    --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
    --out models/v3_r0_bow
.venv/bin/python 04_train_neural.py --mode finetune --epochs 2 --unfreeze-last-k 0 \
    --mask-digits --collapse-whitespace --min-soft-label 0.55 --pdf-aug 0.35 --batch-size 16 \
    --train-human data/splits_v2/train.jsonl \
    --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl data/mirrors_v2/r0_train_cont.jsonl \
                    data/mirrors_v2/r0_train_edit.jsonl data/mirrors_v3/r0_train_scholarly.jsonl \
    --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
    --out models/v3_r0_ft

# Optional: Pure-PyTorch bf16 LoRA on Qwen3-1.7B-Base (~5.2 GB VRAM, 1 epoch, ~67 MB adapter)
.venv/bin/python 04_train_neural.py --mode causal-lora \
    --mask-digits --collapse-whitespace --min-soft-label 0.55 --pdf-aug 0.35 \
    --train-human data/splits_v2/train.jsonl \
    --train-mirrors data/mirrors_v2/r0_train_fresh.jsonl data/mirrors_v2/r0_train_cont.jsonl \
                    data/mirrors_v2/r0_train_edit.jsonl data/mirrors_v3/r0_train_scholarly.jsonl \
    --dev-human data/splits_v2/dev.jsonl --dev-mirrors data/mirrors_v2/r0_dev_fresh.jsonl \
    --out models/v3_r0_causal_lora

# 4. Hard-negative mining + mirroring + retraining into v3_r1_*
.venv/bin/python 05_mine_hard_negatives.py \
    --models models/v3_r0_bow models/v3_r0_ft --mining data/splits_v2/mining.jsonl \
    --out data/mirrors_v3/r1_mined_human.jsonl --report results/mining_v3_round1.json
.venv/bin/python 02_generate_mirrors.py --source data/mirrors_v3/r1_mined_human.jsonl \
    --out data/mirrors_v3/r1_mined_mirrors.jsonl --mode fresh --n 0 --roster train --budget 10 --tag v3_r1_mined
# (For academic_body FPs, mirror with --mode scholarly; then add r1_mined_human.jsonl +
#  r1_mined_mirrors.jsonl to Step 3 to train models/v3_r1_bow and models/v3_r1_ft.)

# 5. Evaluate on full 105k holdout + 15k OOD Enron + EditLens + Frontier probe + PDF stress test
.venv/bin/python 06_evaluate.py --model models/v3_r1_ft \
    --golden data/splits_v2/golden.jsonl --golden-limit 0 \
    --ai-eval data/mirrors_v2/r0_dev_fresh.jsonl --ai-heldout data/mirrors_v2/r0_heldout_fresh.jsonl \
    --ood data/splits_v2/ood.jsonl --ood-limit 0 --out results/eval_v3_r1_ft_full.json
.venv/bin/python 07_eval_editlens.py --models models/v3_r1_bow models/v3_r1_ft \
    --out results/eval_editlens_v3_r1.json
.venv/bin/python 08_probe_frontier.py --eval-only --source data/splits_v2/dev.jsonl \
    --models models/v3_r1_bow models/v3_r1_ft \
    --golden data/splits_v2/golden.jsonl --out results/eval_frontier_v3_r1.json
.venv/bin/python 09_stress_test_pdf.py --models models/v3_r1_bow models/v3_r1_ft \
    --ai-sources data/mirrors/frontier_eval.jsonl --out results/stress_test_pdf_frontier_v3_r1.json

# 6. Score any text or paper with your trained checkpoint
.venv/bin/python predict.py --model models/v3_r1_ft --file paper.txt --operating-point fpr_0.0001 --show-windows
```

---

## License

Code and Bag-of-Words weights are licensed under the [MIT License](LICENSE). The released `ModernBERT-base` fine-tuned weights (`v3_r1_ft.safetensors` in `v0.3.1`, `v3_r0_ft.safetensors` in `v0.3.0`, `v2_r2_ft.safetensors` in `v0.2.0`, and `r1_ft_delta.safetensors` in `v0.1.0`) are derived from `answerdotai/ModernBERT-base` (Apache-2.0); see [NOTICE](NOTICE) for attribution details.
