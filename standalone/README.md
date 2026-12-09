# Wizard Boxer — Standalone AI Text Detector

A self-contained, single-file AI text detector CLI. Trained weights are hosted on GitHub Releases and automatically downloaded, SHA-256 verified, and cached in `~/.cache/wizard-boxer/` on first run (zero Git LFS, zero login required).

- **Default (`--version v2`, `v0.2.0`):** Trained on `69,256` pre-Nov-2022 human + open-weights mirror pairs across 12 domains + `peS2o` academic abstracts with 2 rounds of hard-negative mining (`$32.50` total API spend, zero closed-model training data).
- **Legacy (`--version v1`, `v0.1.0`):** Auto-caches the original `$16.53` prototype from the `v0.1.0` GitHub Release so you can compare `v1` vs. `v2` side-by-side on the same text.

## Quickstart

### Option 1: Zero setup with `uv` (recommended)

```sh
# Score a text file (defaults to v2 ModernBERT-base neural detector)
uv run predict.py --file essay.txt

# Strict "1 in 10,000" (~0.01% FPR) operating point + per-window scores on long papers
uv run predict.py --file paper.txt --operating-point fpr_0.0001 --show-windows

# Pipe text from clipboard or stdin
pbpaste | uv run predict.py

# Fast CPU Bag-of-Words detector (40 MB cache, <0.5s, no GPU needed)
uv run predict.py --model bow --file essay.txt

# Run both side-by-side + 50/50 average
uv run predict.py --model both --file essay.txt

# Compare with the original $16.53 v0.1.0 prototype
uv run predict.py --version v1 --file essay.txt
```

On the first run of `--model neural` (`v2`), `predict.py` downloads the `284 MiB` fp16 `v2_r2_ft.safetensors` checkpoint from GitHub Releases plus the tiny `ModernBERT-base` tokenizer/config from Hugging Face (no base-model weight download required). Subsequent runs are fully local and automatically use Apple MPS, CUDA, or CPU.

### Option 2: Plain `pip`

```sh
pip install -r requirements.txt
python predict.py --file essay.txt
```

If you only want the fast CPU `--model bow` detector without installing PyTorch:

```sh
pip install numpy scikit-learn joblib
python predict.py --model bow --file essay.txt
```

## CLI Options

- `--version {v2,v1}`: Model release (`v2` = `v0.2.0` default; `v1` = legacy `v0.1.0` tutorial checkpoint).
- `--model {neural,bow,both}`: Choose detector (default: `neural`).
- `--file PATH` / `--text "..."` / stdin: Input text source.
- `--operating-point {fpr_0.0001,fpr_0.001,fpr_0.01,thr_0.5}`: Saved dev-calibrated threshold (default: `fpr_0.001`; use `fpr_0.0001` for ~`0.01%` FPR).
- `--threshold FLOAT`: Manual probability threshold override.
- `--window-words N` / `--window-stride N` / `--no-window`: Long documents (>380 words) are automatically scored with overlapping 300-word windows (stride 250) instead of truncating at 512 tokens.
- `--paper-rule {k2,max,mean}`: Multi-window document rule (`k2` = 2nd-highest window, default; `max`; `mean`).
- `--show-windows`: Print per-window probabilities.
- `--cache-dir PATH`: Override weight cache directory (default: `$WIZARD_BOXER_CACHE` or `~/.cache/wizard-boxer`).
- `--device {auto,mps,cuda,cpu}`: Accelerator override for `neural`.
- `--json`: Emit machine-readable JSON.

## Benchmark Summary (`v0.2.0`, Untouched Holdout & Zero-Shot)

| Model | Golden FPR (`105k` docs, `@0.1%` / `@0.01%` cal) | Academic Body / OOD Enron (`@0.01%` cal) | Zero-Shot `editlens/test` (`@0.5` F1 / AUC) | Zero-Shot 2026 Frontier (`@0.1%` cal) |
| :--- | :---: | :---: | :---: | :---: |
| **`neural`** (`v2_r2_ft`) | `0.065%` / **`0.0104%`** | **`0.000%`** / **`0.000%`** | **`99.63%`** / **`0.9998`** | GPT-5.5 `100%` · Gemini 3.5 `100%` · Claude 5.5 `97.0%` |
| **`bow`** (`v2_r2_bow`) | `0.134%` / `0.022%` | **`0.000%`** / **`0.000%`** | `96.50%` / `0.9981` | GPT-5.5 `90.9%` · Gemini 3.5 `95.8%` · Claude 5.5 `86.0%` |

## Limitations

- Trained on English passages of 50+ words. Short snippets (<50 words) have higher variance.
- Trained primarily for Human vs. AI detection (plus soft-labeled AI-edited mirrors); lightly AI-edited human text scores lower than fully AI-generated text.
- No AI detector has a zero false-positive rate; treat scores as probabilistic signals, never sole proof of authorship.
