# Wizard Boxer — Standalone AI Text Detector

A self-contained, single-file AI text detector with bundled trained weights (`68 MB` total). Trained entirely on pre-2022 human text + `$16.53` of open-weights synthetic mirrors and hard-negative mining (zero closed-model training data).

## Quickstart

### Option 1: Zero setup with `uv` (recommended)

```sh
# Score a text file (defaults to ModernBERT-base neural detector)
uv run predict.py --file essay.txt

# Pipe text from clipboard or stdin
pbpaste | uv run predict.py

# Fast offline CPU Bag-of-Words detector (<0.5s, no GPU needed)
uv run predict.py --model bow --file essay.txt

# Run both side-by-side + 50/50 average
uv run predict.py --model both --file essay.txt
```

On the first run of `--model neural`, `transformers` downloads the public `answerdotai/ModernBERT-base` base weights from Hugging Face (no login/token needed) and overlays the bundled `40 MB` fine-tuned delta in `model/r1_ft_delta.safetensors`. Subsequent runs are local and fast (automatically using Apple MPS, CUDA, or CPU).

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

- `--model {neural,bow,both}`: Choose detector (default: `neural`).
- `--file PATH` / `--text "..."` / stdin: Input text source.
- `--operating-point {fpr_0.001,fpr_0.01,thr_0.5}`: Saved dev-calibrated threshold (default: `fpr_0.001`, tuned for ~`0.1%` false positive rate).
- `--threshold FLOAT`: Manual probability threshold override.
- `--device {auto,mps,cuda,cpu}`: Accelerator override for `neural`.
- `--json`: Emit machine-readable JSON.

## Benchmark Summary (Untouched Holdout & Zero-Shot)

| Model | Golden FPR (`108k` docs, `@0.1%` cal) | OOD Enron / ESL FPR | Unseen Open Models Rec (`@0.1%` cal) | Zero-Shot Frontier Rec (`@0.1%` cal) |
| :--- | :---: | :---: | :---: | :---: |
| **`neural`** (`r1_ft`) | `0.095%` | `0.000%` / `0.000%` | `97.3%` (AUC `0.9995`) | GPT-5.5 `96.0%` · Gemini 3.5 `100%` · Claude 5.5 `88.0%` |
| **`bow`** (`r1_bow`) | `0.073%` | `0.007%` / `0.000%` | `94.3%` (AUC `0.9980`) | GPT-5.5 `87.9%` · Gemini 3.5 `95.8%` · Claude 5.5 `86.0%` |

## Limitations

- Trained on English passages of 50+ words (truncated to 512 tokens for `neural`). Short snippets (<50 words) have higher variance.
- Trained purely for binary Human vs. AI detection. Lightly AI-edited human text scores lower than fully AI-generated text.
- No AI detector has a zero false-positive rate; treat scores as probabilistic signals, never sole proof of authorship.
