# Wizard Boxer — Standalone AI Text Detector

A self-contained, single-file AI text detector CLI. Trained weights are hosted on GitHub Releases and automatically downloaded, SHA-256 verified, and cached in `~/.cache/wizard-boxer/` on first run (zero Git LFS, zero login required).

- **Default (`--version v3`, `v0.3.1`):** Trained on `69,265` binary pre-Nov-2022 human + open-weights mirror pairs (12 domains + `peS2o` abstracts + `5,000` citation-rich scholarly mirrors + Round 1 hard-negative mining, PDF/whitespace normalization, and symmetric scholarly/PDF artifact augmentation; `$36.71` from-scratch API spend, zero closed-model training data).
- **Previous versions (`--version v2` for `v0.2.0`, `--version v1` for `v0.1.0`):** Auto-cached from their GitHub Releases for side-by-side tutorial comparison.

## Quickstart

### Option 1: Zero setup with `uv` (recommended)

`uv run` and `uv sync` include neural dependencies by default. Pass `--no-group neural` to skip PyTorch, Transformers, and safetensors.

```sh
# Score a text file with the default v3 ModernBERT-base neural detector
uv run wizard-boxer --file essay.txt

# Strict ~0.01% ("1 in 10,000") FPR operating point + per-window scores on long papers
uv run wizard-boxer --file paper.txt --operating-point fpr_0.0001 --show-windows

# Pipe text from clipboard or stdin
pbpaste | uv run wizard-boxer

# Fast CPU Bag-of-Words detector (39 MiB cache, <0.5s, no GPU needed)
uv run --no-group neural wizard-boxer --model bow --file essay.txt

# Run both side-by-side + 50/50 average
uv run wizard-boxer --model both --file essay.txt

# Compare with v0.2.0 or the original $16.53 v0.1.0 prototype
uv run wizard-boxer --version v2 --file paper.txt
uv run wizard-boxer --version v1 --file paper.txt
```

On the first run of `--model neural` (`v3`), the CLI downloads the `284 MiB` fp16 `v3_r1_ft.safetensors` checkpoint from GitHub Releases plus the tiny `ModernBERT-base` tokenizer/config from Hugging Face (no base-model weight download required). Subsequent runs are fully local and automatically use Apple MPS, CUDA, or CPU.

To install the CLI as a `uv` tool, run `uv tool install './standalone[neural]'` from the repository root. For a Bag-of-Words-only install, use `uv tool install ./standalone`.

### Option 2: Plain `pip`

From the repository root, install the CLI with neural support:

```sh
pip install './standalone[neural]'
wizard-boxer --file essay.txt
```

For a Bag-of-Words-only installation instead:

```sh
pip install ./standalone
wizard-boxer --model bow --file essay.txt
```

To run `predict.py` directly, use `pip install -r requirements.txt` and `python predict.py --file essay.txt` from `standalone/`.

## CLI Options

- `--version`: Print the tool version and exit.
- `--version {v3,v2,v1}`: Model release (`v3` = `v0.3.1` default; `v2` = `v0.2.0`; `v1` = `v0.1.0`).
- `--model {neural,bow,both}`: Choose detector (default: `neural`). In a package install, `neural` and `both` require the `neural` extra.
- `--file PATH` / `--text "..."` / stdin: Input text source.
- `--operating-point {fpr_0.0001,fpr_0.001,fpr_0.01,thr_0.5}`: Saved dev-calibrated threshold (default: `fpr_0.001`; use `fpr_0.0001` for strict `~0.01%` FPR).
- `--threshold FLOAT`: Manual probability threshold override.
- `--window-words N` / `--window-stride N` / `--no-window`: Long documents (>380 words) are automatically scored with overlapping 300-word windows (stride 250) instead of truncating at 512 tokens.
- `--paper-rule {k2,max,mean}`: Multi-window document rule (`k2` = 2nd-highest window on 3+ windows / `max` on 2 windows, default; `max`; `mean`).
- `--show-windows`: Print per-window probabilities.
- `--cache-dir PATH`: Override weight cache directory (default: `$WIZARD_BOXER_CACHE` or `~/.cache/wizard-boxer`).
- `--device {auto,mps,cuda,cpu}`: Accelerator override for `neural`.
- `--json`: Emit machine-readable JSON.

## Benchmark Summary (`v0.3.1`, Untouched Holdout & Zero-Shot)

| Model | Golden FPR (`105k` docs, `@0.1%` / `@0.01%` cal) | Academic Body / OOD Enron (`@0.01%` cal) | NBER/PDF Stress Test (`182` Frontier, wrapped `@0.5` / `@0.01%`) | Zero-Shot `editlens/test` (`@0.5` F1 / AUC) |
| :--- | :---: | :---: | :---: | :---: |
| **`neural`** (`v3_r1_ft`) | `0.070%` / **`0.0095%`** (`10/105k`) | **`0.000%`** / `0.013%` | **`97.3%`** / **`92.3%`** | **`99.30%`** / **`0.9997`** |
| **`bow`** (`v3_r1_bow`) | `0.135%` / **`0.016%`** (`17/105k`) | **`0.000%`** / **`0.000%`** | **`97.3%`** / `76.4%` | `96.71%` / `0.9981` |

## Limitations

- Trained on English passages of 50+ words. Short snippets (<50 words) have higher variance.
- Trained as a binary Human vs. AI detector (dropping light copy-edits `< 0.55` changed); lightly AI-edited human text scores lower than fully AI-generated text.
- No AI detector has a zero false-positive rate; treat scores as probabilistic signals, never sole proof of authorship.
