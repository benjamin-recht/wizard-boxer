# Wizard Boxer (A cheap, open AI text detector)

Wizard Boxer is an open-source and open-data reimplementation of the [Pangram](http://pangram.com) AI text detector. I used Google Neon to mimic the pipeline proposed in the original [Pangram paper](arxiv.org/abs/2402.14873). The main components are "synthetic mirrors" to build a set of matched pairs of human and AI text for training and hard-negative mining, a reinforcement learning step where we retrain the classifier on human examples it labels incorrectly.

This repo provides a script that runs out of the box and also serves as a readable, end-to-end tutorial runnable on an Apple Silicon laptop or a remote GPU server.

Training our final Round 1 detectors on `47,254` paired pre-2022 human + open-weights AI mirrors cost **`$16.53`** in Together AI API calls.

Also, for kicks, I included a simple detector fit by logistic regression on a Bag of Words representation (word bigrams and character n-grams). It's surprisingly not bad!

---

## Two Ways to Use This Repo

### 1. Just Run the Trained Detector (`standalone/`)

Everything needed to score text lives inside [`standalone/`](standalone/) with bundled trained weights (`68 MB` total, no Git LFS required):

```sh
cd standalone

# Default: ModernBERT-base neural detector (auto-uses Apple MPS / CUDA / CPU)
uv run predict.py --file essay.txt

# Pipe from clipboard or stdin
pbpaste | uv run predict.py

# Fast offline CPU Bag-of-Words detector (<0.5s, zero PyTorch required with pip)
uv run predict.py --model bow --file essay.txt

# Run both side-by-side + 50/50 average
uv run predict.py --model both --file essay.txt
```

See [`standalone/README.md`](standalone/README.md) for `pip` instructions and CLI flags.

### 2. Follow or Reproduce the Full Tutorial Pipeline (Repo Root)

Each step is one short, linear Python file:

| File | Role |
| :--- | :--- |
| `00_probe_together.py` | Probe live Together AI serverless models, pricing, and zero-reasoning flags. |
| `01_build_pool.py` | Stream 10 strictly verified pre-2022 English domains (737,104 docs) with anti-shortcut hygiene into `train`, `dev`, `mining`, `golden`, and `ood` (Enron) splits. |
| `02_generate_mirrors.py` | Generate non-leaky topic/length-matched AI mirrors via Together AI (1-step metadata-direct or 2-step neutral brief -> fresh write) with strict spend caps. |
| `data_utils.py` | Neutral formatting normalization (identical on human + AI), matched pairing, and dev-set FPR threshold calibration. |
| `03_train_bow.py` | Word (1-2g) + character (`char_wb` 3-5g) TF-IDF + L2 Logistic Regression with two-round bracketing `C` sweep on `dev`. |
| `04_train_neural.py` | Local `ModernBERT-base` classifier: `--mode frozen` (cached embeddings + `C` sweep) and `--mode finetune` (last-K blocks + calibrated scalar head). |
| `05_mine_hard_negatives.py` | Stream all 486,207 `mining.jsonl` human docs and harvest false positives for Pangram Algorithm 1 hard-negative mining. |
| `06_evaluate.py` | Unified evaluator for `bow`, `neural-frozen`, and `neural-finetune` across holdout, per-domain/ESL fairness, unseen generators, and OOD Enron. |
| `07_eval_editlens.py` | Zero-shot benchmark on Pangram's public `pangram/editlens_iclr` dataset (binary + AI-edited co-written splits). |
| `08_probe_frontier.py` | Zero-shot evaluation probe on live closed frontier models (`claude-sonnet-5-5`, `gpt-5.5`, `gemini-3.5-flash`). |
| `predict.py` | CLI scorer for any saved tutorial checkpoint in `models/`. |

---

## Headline Results (Round 1, Trained 100% on Open-Weights Mirrors)

Neither `r1_bow` nor `r1_ft` was trained on any Anthropic, OpenAI, Google, or EditLens data. All thresholds are calibrated strictly on `dev.jsonl`.

### Holdout, OOD, and Unseen Open-Weights Models (`results/round1_summary.md`)

| Detector | FPR `108k` (`@0.5` / `@0.1%` cal) | OOD Enron `15k` FPR | ESL `586` / News `15k` FPR (`@0.1%` cal) | In-Roster AI Rec (`@0.1%` cal / AUC) | Unseen Open AI Rec (`@0.1%` cal / AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r1_bow`** (TF-IDF + L2 LR) | `0.236%` / `0.073%` | `0.007%` | `0.000%` / `0.013%` | `95.1%` / `0.9990` | `94.3%` / `0.9980` |
| **`r1_ft`** (`ModernBERT-base`, last 4 blocks) | `0.133%` / `0.095%` | **`0.000%`** | **`0.000%`** / **`0.000%`** | **`98.3%`** / **`0.9999`** | **`97.3%`** / **`0.9995`** |

### External & Closed-Weight Benchmarks

- **Public `pangram/editlens_iclr` (`test`, 6,041 docs — Claude Sonnet 4, GPT-4.1, Gemini 2.5 Flash):**
  - `r1_ft`: Binary **ROC-AUC `0.9988`**, **F1 `95.4%`** (`0.05%` human FPR, `91.2%` AI recall `@0.5`; exceeds the EditLens paper's `94.7%` binary baseline zero-shot). AI-edited AUC `0.9202`, Spearman `0.8446` vs. `soft_ngrams_score`.
  - `r1_bow`: Binary **ROC-AUC `0.9976`**, **F1 `95.9%`** (`0.30%` human FPR, `92.4%` AI recall `@0.5`).
- **2026 Closed-Model Probe (`results/eval_frontier_probe.json`, vs. 20k holdout):**
  - `r1_ft` (`@0.1%` cal): `gemini-3.5-flash` **`100.0%`** (AUC `1.0000`), `gpt-5.5` **`96.0%`** (AUC `0.9999`), `claude-sonnet-5-5` **`88.0%`** (AUC `0.9986`).
  - Simple 50/50 average of `r1_bow + r1_ft` (`@0.5`): cuts 20k FPR from `0.130%` to **`0.075%`** while lifting Claude 5.5 (`90%` -> `92%`) and GPT-5.5 (`97%` -> `98%`).

### Key Empirical Lessons

1. **Anti-shortcut hygiene matters more than model size.** Typographic curly apostrophes (`’`), ELI5 `_URL_` links, PTB spacing, and Gutenberg `_italics_` create massive spurious shortcuts unless normalized identically across human and AI text.
2. **Bag-of-Words beats ModernBERT below ~5k pairs; fine-tuning wins above ~7k.** On our 18-point scaling curve (`results/round0_scaling_summary.md`), fine-tuning the last 4 transformer blocks jumps from `69.4%` (tuned frozen probe) to `97.1%` recall `@0.1%` FPR at 38k pairs.
3. **One round of hard-negative mining (`$2.14`) cuts FPR by 5-7x.** Mining 9,631 false positives across 486k human docs dropped `r1_ft` FPR from `0.91%` to `0.13%` (`@0.5`) while lifting unseen `Kimi-K3.1-Pro` recall from `88.3%` to `93.5%`.

---

## Reproducing the Pipeline

### Setup

```sh
# Local environment (macOS Apple Silicon or Linux)
uv sync --extra neural

# Copy .env.example -> .env and set TOGETHER_API_KEY (plus HF_TOKEN for EditLens)
cp .env.example .env
```

For editing locally and running heavy jobs on a remote GPU machine, set `REMOTE_HOST` and `REMOTE_PATH` in `.env` and use the helper targets in `Makefile` (`make sync`, `make remote CMD="..."`, `make remote-bg NAME=... CMD="..."`, `make pull-results`).

### End-to-End Commands

```sh
# 1. Build verified pre-2022 human splits ($0)
.venv/bin/python 01_build_pool.py

# 2. Generate Round 0 mirrors (~$14.40 train + ~$0.73 dev + ~$2.25 unseen heldout)
.venv/bin/python 02_generate_mirrors.py --source data/splits/train.jsonl \
    --out data/mirrors/round0_train.jsonl --n 40000 --roster train --budget 25 --tag round0_train
.venv/bin/python 02_generate_mirrors.py --source data/splits/dev.jsonl \
    --out data/mirrors/round0_dev.jsonl --n 2000 --roster train --budget 5 --tag round0_dev
.venv/bin/python 02_generate_mirrors.py --source data/splits/dev.jsonl \
    --out data/mirrors/round0_heldout.jsonl --n 1000 --roster heldout --budget 10 --tag round0_heldout

# 3. Train Round 0 BoW and ModernBERT-base detectors
.venv/bin/python 03_train_bow.py \
    --train-human data/splits/train.jsonl --train-mirrors data/mirrors/round0_train.jsonl \
    --dev-human data/splits/dev.jsonl --dev-mirrors data/mirrors/round0_dev.jsonl \
    --out models/r0_bow
.venv/bin/python 04_train_neural.py --mode finetune --epochs 2 --unfreeze-last-k 4 \
    --train-human data/splits/train.jsonl --train-mirrors data/mirrors/round0_train.jsonl \
    --dev-human data/splits/dev.jsonl --dev-mirrors data/mirrors/round0_dev.jsonl \
    --out models/r0_ft

# 4. Mine hard negatives from 486k human docs and mirror them (~$2.14)
.venv/bin/python 05_mine_hard_negatives.py \
    --models models/r0_bow models/r0_ft --mining data/splits/mining.jsonl \
    --out data/mirrors/round1_mined_human.jsonl --summary results/mining_round1.json
.venv/bin/python 02_generate_mirrors.py --source data/mirrors/round1_mined_human.jsonl \
    --out data/mirrors/round1_mined_mirrors.jsonl --n 0 --roster train --budget 10 --tag round1_mined

# 5. Retrain Round 1 detectors on Round 0 + mined hard negatives (47,254 pairs)
.venv/bin/python 03_train_bow.py \
    --train-human data/splits/train.jsonl data/mirrors/round1_mined_human.jsonl \
    --train-mirrors data/mirrors/round0_train.jsonl data/mirrors/round1_mined_mirrors.jsonl \
    --dev-human data/splits/dev.jsonl --dev-mirrors data/mirrors/round0_dev.jsonl \
    --out models/r1_bow
.venv/bin/python 04_train_neural.py --mode finetune --epochs 2 --unfreeze-last-k 4 \
    --train-human data/splits/train.jsonl data/mirrors/round1_mined_human.jsonl \
    --train-mirrors data/mirrors/round0_train.jsonl data/mirrors/round1_mined_mirrors.jsonl \
    --dev-human data/splits/dev.jsonl --dev-mirrors data/mirrors/round0_dev.jsonl \
    --out models/r1_ft

# 6. Evaluate on full 108k holdout + 15k OOD Enron + EditLens + Frontier probe
.venv/bin/python 06_evaluate.py --model models/r1_ft \
    --golden data/splits/golden.jsonl --golden-limit 0 \
    --ai-eval data/mirrors/round0_dev.jsonl --ai-heldout data/mirrors/round0_heldout.jsonl \
    --ood data/splits/ood.jsonl --ood-limit 0 --out results/eval_r1_ft_full.json
.venv/bin/python 07_eval_editlens.py --models models/r1_bow models/r1_ft --out results/eval_editlens_r1.json
.venv/bin/python 08_probe_frontier.py --n-per-model 100 --budget 6.0 --out results/eval_frontier_probe.json

# 7. Score any text with your trained checkpoint
.venv/bin/python predict.py --model models/r1_ft --file essay.txt
```

---

## Spend Summary

| Item | Spend (USD) |
| :--- | ---: |
| Round 0 training mirrors (`38,413` pairs, Together AI) | `$14.39` |
| Round 1 hard-negative mirrors (`8,841` pairs, Together AI) | `$2.14` |
| **Total training data cost** | **`$16.53`** |
| Pilots, dev/heldout eval mirrors, and Step 6b frontier probe | `$6.26` |
| **Total project spend (vs. `$1,000` cap)** | **`$22.79`** |

---

## Limitations

- **False positives are ~10x higher than commercial production Pangram:** our `0.095%` FPR (`~1 in 1,050`, with `45%` of FPs in `wikipedia`) trails Pangram 4.1's advertised `0.009%` (`~1 in 11,000`), which uses multiple mining rounds over millions of documents and closed-model training data.
- **Zero-shot Claude gap:** `claude-sonnet-5-5` recall is `88.0%` `@0.1%` FPR (`AUC 0.9986`) because no Anthropic samples were used in training.
- **English prose (50+ words) & pure binary labels:** short snippets (<50 words), non-English text, and lightly AI-edited human drafts are outside the training distribution. Treat detector probabilities as a weak signal, never standalone proof of authorship.

---

## License

Code and Bag-of-Words weights are licensed under the [MIT License](LICENSE). The bundled `ModernBERT-base` fine-tuned delta (`standalone/model/r1_ft_delta.safetensors`) is derived from `answerdotai/ModernBERT-base` (Apache-2.0); see [NOTICE](NOTICE) for attribution details.
