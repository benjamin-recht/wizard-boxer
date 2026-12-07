# Round 1 Hard-Negative Mining Summary (Step 5)

- **Mining pass (`05_mine_hard_negatives.py`):** Scored all **486,207** untouched `mining.jsonl` docs with `r0_bow_38413` (5,872 FPs) and `r0_ft_38413` (4,769 FPs) -> **9,631** unique hard negatives harvested (**41.4% Wikipedia**).
- **Round 1 mirrors (`02_generate_mirrors.py`):** **8,841** clean AI twins generated for **$2.14** ($0.24/1k mirrors).
- **Total Round 1 training set:** **47,254** matched human/AI pairs (94,508 docs).
- **Cumulative project spend:** **$19.97 / $1,000.00** (<2% of cap).

## Round 0 vs. Round 1 Comparison

| Model (Eval Golden N) | Golden FPR @0.5 | Golden FPR @0.1% cal | In-Roster AUC | In @0.5 | In @0.1% | Unseen AUC | Unseen @0.5 | Unseen @0.1% | `Kimi-K3.1-Pro` @0.1% | OOD Enron @0.5 | ESL @0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 BoW (20k) | 1.110% | 0.075% | 0.9987 | 98.1% | 93.3% | 0.9977 | 97.7% | 92.1% | 85.0% | 0.020% | 0.00% |
| R1 BoW (20k) | 0.225% | 0.060% | 0.9990 | 97.1% | 95.1% | 0.9980 | 96.9% | 94.3% | 87.5% | 0.020% | 0.00% |
| **R1 BoW (108k full)** | **0.236%** | **0.073%** | **0.9990** | **97.1%** | **95.1%** | **0.9980** | **96.9%** | **94.3%** | **87.5%** | **0.007%** | **0.00%** |
| R0 Neural-FT (20k) | 0.920% | 0.115% | 0.9998 | 99.5% | 97.1% | 0.9992 | 98.6% | 95.1% | 88.3% | 0.020% | 0.00% |
| R1 Neural-FT (20k) | 0.130% | 0.100% | 0.9999 | 98.8% | 98.3% | 0.9995 | 97.6% | 97.3% | 93.5% | 0.000% | 0.00% |
| **R1 Neural-FT (108k full)** | **0.133%** | **0.095%** | **0.9999** | **98.8%** | **98.3%** | **0.9995** | **97.6%** | **97.3%** | **93.5%** | **0.000%** | **0.00%** |

## Per-Domain Golden FPR (Full 108,315 Untouched Human Docs)

| Domain | n | R1 BoW (@0.5 / @0.1%) | R1 Neural-FT (@0.5 / @0.1%) |
|---|---:|---:|---:|
| `news` | 15,000 | 0.193% / 0.067% | **0.000% / 0.000%** |
| `esl` | 586 | **0.000% / 0.000%** | **0.000% / 0.000%** |
| `student` | 2,729 | 0.037% / **0.000%** | 0.037% / **0.000%** |
| `scientific` | 15,000 | 0.193% / 0.053% | 0.060% / 0.047% |
| `reviews` | 15,000 | 0.060% / 0.020% | 0.067% / 0.053% |
| `books` | 15,000 | 0.027% / 0.013% | 0.080% / 0.067% |
| `creative` | 15,000 | 0.173% / 0.080% | 0.133% / 0.100% |
| `qa` | 15,000 | 0.367% / 0.133% | 0.153% / 0.113% |
| `wikipedia` | 15,000 | 0.687% / 0.160% | 0.460% / 0.307% |
| `email` *(OOD)* | 15,000 | 0.007% / 0.007% | **0.000% / 0.000%** |

## Unseen-Generator Recall (@ thr=0.5 / @ 0.1% FPR, n=969)

| Unseen Model | n | R1 BoW | R1 Neural-FT |
|---|---:|---:|---:|
| `elorian-labs/glimpse-1.0` | 248 | 98.4% / 97.2% | **99.2% / 98.8%** |
| `stepfun-ai/Step-5` | 226 | 98.2% / 96.0% | **99.1% / 98.7%** |
| `tencent/Hy4` | 248 | 99.2% / 96.8% | **98.4% / 98.4%** |
| `moonshotai/Kimi-K3.1-Pro` | 247 | 91.9% / 87.5% | **93.9% / 93.5%** |
