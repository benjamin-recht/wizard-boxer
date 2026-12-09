# Wizard Boxer (A cheap, open AI text detector)

Wizard Boxer is an open-source and open-data reimplementation of the [Pangram](http://pangram.com) AI text detector. I used Google Neon to mimic the pipeline proposed in the original [Pangram paper](https://arxiv.org/abs/2402.14873). 
1. Gather human writing samples from before November 2022.
2. For each human example, generate an AI twin. ("Synthetic Mirrors") 
3. Build your favorite binary classifier on this paired training set.
4. Gather more human data and look for false positives. Add these to the training set. ("Hard Negative Mining")
5. GOTO 3

This repo provides a script that runs out of the box and also serves as a readable, end-to-end tutorial runnable on an Apple Silicon laptop or a remote GPU server.

This version used
1. A final training set of 69,256 paired examples, drawn and hard-negative mined from a 736,917-doc corpus of pre-Nov-2022 writing (plus 15,000 `peS2o` academic abstracts). (See `01_build_pool.py` for description.)
2. 33 dollars of queries to open-weight models hosted on Together AI for AI text generation. (See `02_generate_mirrors.py`.) No closed-weight models were used for training data.
3. A standard neural-network classifier fine-tuned from the ModernBERT-base model.

At its default operating point, where items are classified at the 50% probability threshold, the model achieves a `0.065%` FPR with `99.63%` F1 on Pangram's public `editlens_iclr` benchmark and `97%–100%` recall on unseen 2026 closed-weight models. If you want a lower false positive rate, you can set `--operating-point fpr_0.0001`. This yields a classifier matching Pangram 4.1's advertised FPR (`0.010%` vs. `0.009%`), but now with lower recall (`96.0%` F1 on `editlens_iclr` and `92%–98%` recall on 2026 closed-weight models).

Also, for kicks, I included a simple detector fit by logistic regression on a Bag of Words representation (word bigrams and character n-grams). This yields a 40 MB linear classifier running in under half a second on a CPU. It's surprisingly not bad. At its strict operating point (`--operating-point fpr_0.0001`), the Bag-of-Words model gets a `0.022%` False Positive Rate (`23 / 105,322`, ~1 in `4,580`) on the holdout set, `88.0%` F1 on Pangram's public `editlens_iclr` benchmark, and `71%–83%` recall on unseen 2026 frontier models. At the 50% threshold, its FPR is `0.337%`, `editlens_iclr` F1 is `96.5%`, and 2026 frontier recall is `89%–100%`.

| Model | Holdout FPR | `editlens_iclr` F1 (binary) | Frontier Recall |
| :--- | :---: | :---: | :---: |
| **Pangram 4.1 (advertised)\*** | `0.009%` | — | `99.6%`\* |
| **Neural (`@ 50%`)** | `0.065%` | `99.63%` | `97%–100%` |
| **Neural (strict)** | `0.010%` | `95.99%` | `92%–98%` |
| **BoW (`@ 50%`)** | `0.337%` | `96.50%` | `89%–100%` |
| **BoW (strict)** | `0.022%` | `88.00%` | `71%–83%` |

*\*Pangram 4.1 figures are from Pangram's own model card (`0.009%` FPR on ~782k human docs, `0.37%` FNR across 26 models on 520k AI docs), not evaluated on our holdout or 2026 probe. Wizard Boxer numbers are evaluated on our 105k pre-Nov-2022 holdout, zero-shot pure human vs. AI on `pangram/editlens_iclr`, and our 223-doc 2026 frontier probe (`claude-sonnet-5-5`, `gpt-5.5`, `gemini-3.5-flash`).*

---

## Two Ways to Use This Repo

### 1. Just Run the Trained Detector (`standalone/`)

Everything needed to score text lives inside [`standalone/`](standalone/). Trained weights are hosted on [GitHub Releases](https://github.com/benjamin-recht/wizard-boxer/releases) and automatically downloaded, SHA-256 verified, and cached in `~/.cache/wizard-boxer/` on first run (no Git LFS or login required):

```sh
cd standalone

# Default: v2 full ModernBERT-base neural detector (auto-uses Apple MPS / CUDA / CPU)
uv run predict.py --file essay.txt

# Strict ~0.01% ("1 in 10,000") FPR operating point + per-window scores on long papers
uv run predict.py --file paper.txt --operating-point fpr_0.0001 --show-windows

# Pipe from clipboard or stdin
pbpaste | uv run predict.py

# Fast CPU Bag-of-Words detector (40 MB cache, <0.5s, zero PyTorch required with pip)
uv run predict.py --model bow --file essay.txt

# Run both side-by-side + 50/50 average
uv run predict.py --model both --file essay.txt

# Compare directly against the original $16.53 v0.1.0 prototype (cached from Release v0.1.0)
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
| `predict.py` | CLI scorer with automatic sliding-window aggregation for any saved tutorial checkpoint in `models/`. |

---

## Headline Results (`v0.2.0`, Trained 100% on Open-Weights Mirrors)

Neither `v2_r2_bow` nor `v2_r2_ft` was trained on any Anthropic, OpenAI, Google, or EditLens data. All thresholds are calibrated strictly on `dev.jsonl`.

### Holdout & OOD (`results/eval_v2_r2_ft_full.json`, `results/eval_v2_r2_bow_full.json`)

| Detector | `v2` Golden `105k` FPR (`@0.5` / `@0.1%` / `@0.01%` cal) | Academic Body `12k` / Scientific `12k` (`@0.01%` cal) | ESL `586` / Student `2.7k` / Web `12k` (`@0.01%` cal) | OOD Enron `15k` (`@0.01%` cal) | `peS2o` Econ/SocSci Abstracts `3k` (`@0.01%` FPR / Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v2_r2_bow`** (TF-IDF + L2 LR) | `0.337%` / `0.134%` / `0.022%` | `0.000%` / `0.058%` | `0.000%` / `0.000%` / `0.025%` | **`0.000%`** | — |
| **`v2_r2_ft`** (`ModernBERT-base`, all 22 layers) | `0.065%` / `0.065%` / **`0.0104%`** (`11/105k`) | **`0.000%`** / **`0.008%`** | **`0.000%`** / **`0.000%`** / **`0.000%`** | **`0.000%`** | **`0.033%`** (`1/3k`) / **`98.0%`** (AUC `0.9998`) |

### External & Closed-Weight Benchmarks (Zero-Shot)

- **Public `pangram/editlens_iclr` (`results/eval_editlens_v2_r2.json` — Claude Sonnet 4, GPT-4.1, Gemini 2.5 Flash, Llama-3.3-70B):**
  - `test` (6,041 docs): `v2_r2_ft` hits Binary **ROC-AUC `0.99981`**, **F1 `99.63%`** (`0.20%` human FPR, `99.46%` AI recall `@0.5`; at `@0.01%` cal: `0.050%` FPR, `92.33%` recall). AI-edited AUC `0.9319`, Spearman **`0.8965`** vs. `soft_ngrams_score`.
  - OOD `test_enron` (6,147 docs): `v2_r2_ft` hits Binary **ROC-AUC `0.99969`**, **`91.23%` recall at `0.000%` human FPR** (`F1 95.41%`, up from `43.7%` recall in `v0.1.0`).
  - `test_llama`: Binary **ROC-AUC `0.99984`**, **F1 `99.50%`** (`99.20%` recall `@0.5`).
- **2026 Closed-Model Probe (`results/eval_frontier_v2_r2.json`, vs. 20k holdout):**
  - `v2_r2_ft` (`@0.1%` / `@0.01%` cal): `gpt-5.5` **`100.0%` / `98.0%`** (AUC `1.0000`), `gemini-3.5-flash` **`100.0%` / `95.8%`** (AUC `1.0000`), `claude-sonnet-5-5` **`97.0%` / `92.0%`** (AUC `0.9999`).
  - Simple 50/50 average of `v2_r2_bow + v2_r2_ft` (`@0.5`): `0.045%` 20k FPR (`9/20k`), `100.0%` GPT-5.5, `100.0%` Gemini 3.5, and **`98.0%`** Claude 5.5.

### Evolution: `v0.1.0` (`$16.53`) -> `v0.2.0` (`$32.50`)

The original `v0.1.0` prototype is preserved at Git tag [`v0.1.0`](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.1.0) and remains runnable via `uv run predict.py --version v1`. Real-world testing on economics papers and modern Zotero libraries exposed four gaps in `v0.1.0` (`open-arxiv` streaming 1991–2002 theoretical physics only, no academic body prose, no AI-edited/continuation mirrors, and digit/year vintage drift). Fixing those in `v0.2.0` moved every benchmark sharply:

| Metric | `v0.1.0` (`r1_ft`, `$16.53`) | `v0.2.0` (`v2_r2_ft`, `$32.50`) |
| :--- | :---: | :---: |
| Training pairs / backbone layers | `47,254` pairs / last 4 layers | `69,256` pairs (12 domains + `peS2o`) / all 22 layers |
| Strict Golden FPR | `0.095%` (`@0.1%` cal, `108k`) | **`0.0104%`** (`@0.01%` cal, `105k`) |
| Zero-shot `editlens/test` F1 (`@0.5`) | `95.4%` (`0.9988` AUC) | **`99.63%`** (`0.9998` AUC) |
| Zero-shot OOD `editlens/test_enron` Recall | `43.7%` | **`91.23%`** (`0.000%` FPR) |
| Zero-shot `claude-sonnet-5-5` / `gpt-5.5` (`@0.1%`) | `88.0%` / `96.0%` | **`97.0%`** / **`100.0%`** |
| Long-paper inference | Truncated at 512 tokens | Automatic 300-word sliding windows (`k2` rule) |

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

Code and Bag-of-Words weights are licensed under the [MIT License](LICENSE). The released `ModernBERT-base` fine-tuned weights (`v2_r2_ft.safetensors` in `v0.2.0` and `r1_ft_delta.safetensors` in `v0.1.0`) are derived from `answerdotai/ModernBERT-base` (Apache-2.0); see [NOTICE](NOTICE) for attribution details.
