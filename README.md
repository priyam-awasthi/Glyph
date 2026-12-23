# Glyph

**Local, reversible writer personalization for visual handwritten word recognition.**

**[Try the live browser demo →](https://priyam-awasthi-glyph.static.hf.space)** *(free, zero install, runs 100% in your browser — [Space page](https://huggingface.co/spaces/priyam-awasthi/Glyph))*

![Glyph local web demo](preview.png)

Glyph transcribes handwritten words directly from pixels (no dictionary, spellchecker, or language model) and adapts to an individual writer from **5–10 confirmed words** — **without modifying any weights in the neural network**. All inference and profiles stay local on-device, and deleting or correcting a saved word exactly undoes its effect.

---

## Quickstart

Requires Python 3.11 on macOS or Linux (`fcntl` is used for safe profile file locking).

```sh
# 1. Clone and install
git clone https://github.com/priyam-awasthi/Glyph.git
cd Glyph
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download the trained model checkpoints (13.5 MB total)
mkdir -p artifacts
curl -L -o artifacts/v2_iam_gnhk.pt \
  https://github.com/priyam-awasthi/Glyph/releases/download/v1.0/v2_iam_gnhk.pt
curl -L -o artifacts/charnet.pt \
  https://github.com/priyam-awasthi/Glyph/releases/download/v1.0/charnet.pt

# 3. Launch the local web demo
.venv/bin/python -B demo.py
```

Open **`http://127.0.0.1:8765`**. Highlights:
- **Drawing-first writing bench (`Word` | `Letter`):** smoothed Bézier ink on a ruled canvas, tuned stroke weights (`Fine` / `Med` / `Bold`), optional practice prompts (`Shuffle`), dedicated **`Letter` mode** backed by `CharNet` (`62` classes `0–9`, `A–Z`, `a–z`, with `Top matches` confidence cards and automatic fallback to the word model if `charnet.pt` is absent), smart word/letter padding, and one-click `Yes, "…"` confirmation or typed correction.
- **Previous drawings & accuracy over time:** logs each predict-before-confirm attempt (thumbnail, `Default` guess, `Personal` guess, `You wrote`, `Exact` / `Fixed` / `Miss` badge), renders a live cumulative accuracy SVG curve, and supports inline **`Edit`** (`POST /api/correct`) and **`×`** exact unlearning (`POST /api/remove`).
- **Persistence:** confirmed examples persist locally in `profiles/demo/` (gitignored; pass `--ephemeral` for a temporary session), and UI preferences + attempt history persist in browser `localStorage`. Without model weights in `artifacts/`, `demo.py` still opens in preview mode.

### CLI Usage

```sh
# Transcribe a single cropped word image
.venv/bin/python -B glyph_core.py predict --image path/to/word.png --checkpoint artifacts/v2_iam_gnhk.pt

# Train a checkpoint from a local <prefix>.csv + <prefix>.u8 corpus (writer-disjoint split)
.venv/bin/python -B glyph_core.py train --corpus path/to/corpus_prefix --out artifacts/model.pt --epochs 20

# Check macOS ARM64 preflight before importing PyTorch
.venv/bin/python -B glyph_core.py preflight
```

### Hosted Demo (Zero Install)

A free, zero-server browser build runs directly at **[priyam-awasthi-glyph.static.hf.space](https://priyam-awasthi-glyph.static.hf.space)** using exported `word.onnx` and `char.onnx` models in WebAssembly (`localStorage` saves each visitor's previous inputs and reversible profile privately on-device). For running the Python backend in multi-visitor mode, `demo.py` also accepts `--hosted` and `--fetch-weights`.

---

## Why I Built It

General handwriting recognizers miss writer-specific habits (slants, letter shapes, thin strokes), and fine-tuning a full neural network on a few user corrections is slow, risks overfitting, and makes it hard to cleanly undo a bad label. Glyph explores a lightweight alternative: keep the base model frozen, compute a small per-writer channel shift and frame residual memory from confirmed examples, and rebuild cleanly whenever a word is removed or edited.

## How It Works

```text
Word Image -> Normalize (32xW strip) -> CNN -> BiLSTM -> CTC Greedy Decode
                                           ^
                    5+ confirmed words ----+ (frozen-base FiLM shift + frame memory)
```

Everything lives in one readable core module, [`glyph_core.py`](glyph_core.py):

1. **Preprocessing (`strip`, `trim_margin`):** Trims blank outer paper and normalizes each word into a `32×W` grayscale ink strip (`W` rounded up to a multiple of `4`).
2. **CNN–BiLSTM–CTC Recognizer (`CRNN`, `CRNNv2`):**
   - **CNN** collapses height `32 → 1` at horizontal stride `4`, producing learned visual features (`v`) for each vertical slice.
   - **2-layer BiLSTM** adds left-to-right and right-to-left sequence context (`h`).
   - **CTC decode (`decode`):** merges consecutive duplicate tokens first, then drops blanks (`[o, _, o] → "oo"`, `[o, o] → "o"`).
3. **Weight-Frozen Personalization (`extract_evidence`, `build_state`):**
   - Computes per-example softened-CTC gradients with respect to zero-initialized FiLM scale/offset parameters on every `BatchNorm2d` channel (`1,920` coords for `CRNN`, `2,688` for `CRNNv2`), RMS-clips per layer, sums, and shrinks toward zero.
   - Stores active frame residuals keyed by normalized `[v, h]` for damped cosine-similarity nudging on similar strokes.
   - Stays inactive below `5` confirmed words and guarantees exact unlearning because profiles store only compressed `(strip, text)` pairs and recompute state from scratch on edit/delete.
4. **Alignment-Free Ensemble (`ctc_rescore_ensemble`):** Scores candidate strings with weighted exact CTC log-likelihood across independently trained models instead of averaging misaligned frame logits.

---

## Results

### Phase 1 — Locked IAM Test Benchmark (124 Held-Out Writers, Pure Visual)
Evaluated across `1,127` paired contrasts (`10,000` paired writer bootstrap resamples, seed `410`):

| Contrast | Writers | Queries | Fixed → Adapted (writer) | Δ pp [95% CI] | CER |
|---|---:|---:|---:|---:|---:|
| **Primary: 10 labels, novel word types** | 124 | 48,220 | 75.85% → 77.04% | **+1.19 [+0.68, +1.73]** | 7.98% → 7.44% |
| vs rotated unrelated-writer donor | 124 | 48,220 | 76.22% → 77.04% | **+0.82 [+0.54, +1.12]** | 7.80% → 7.44% |
| vs matched-text foreign donor | 124 | 48,478 | 76.15% → 76.58% | **+0.43 [+0.18, +0.69]** | 7.82% → 7.60% |
| 3-seed replication (`410`, `862`, `1211`) | 124 | 48,220 | — | **+1.10 ± 0.13** | — |
| Predict-before-confirm stream | 128 | 11,818 | 77.04% → 78.53% | **+1.49 [+0.91, +2.13]** | 7.87% → 7.03% |

### Phase 2 — Error-Driven Data Expansion (Validation 1 & 2, Test Untouched)
Expanded training **+55%** (`60,579 → 93,975` real English words: IAM train + `9,842` recovered train-only IAM segments + `23,554` **GNHK** CC-BY-4.0 camera-captured words, deduplicated against all evaluation splits):

| Model / Method (Zero LM / Dictionary) | Train Words | Val 1 Exact | Val 1 CER | Val 2 Exact | Val 2 CER |
|---|---:|---:|---:|---:|---:|
| `crnn410` (Phase 1 baseline) | 60,579 | 79.79% | 6.98% | 81.43% | 6.57% |
| `v2_iam_extra` (`CRNNv2` + SE + aug) | 70,421 | 82.29% | 5.96% | 82.62% | 5.87% |
| `v2_iam_gnhk` (`CRNNv2` + GNHK) | **93,975** | **83.21%** | **5.58%** | **83.63%** | **5.51%** |
| Naive frame-logit avg *(peak-shift collision)* | — | 73.78% | 7.85% | 74.17% | 8.06% |
| `v2_iam_gnhk` + mild slant TTA *(single model, ±0.12)* | — | — | — | **84.54%** | **5.20%** |
| **3-model CTC-rescored + beam-4 + slant TTA** *(default in `demo.py`)* | — | — | — | **86.57%** | **4.42%** |
| **CTC-rescored `top4` / `all_5`** *(Phase 2 offline ensemble)* | — | **85.69%** | **4.73%** | **86.56%** | **4.41%** |

- **−32.7% relative CER on val 2** (`6.57% → 4.42%`, **+5.14 pp** exact vs Phase 1 baseline `crnn410` using only 3 models + slant TTA, live inside `demo.py`!).
- **Single-checkpoint visitors benefit too:** mild slant TTA (`±0.12`) lifts `v2_iam_gnhk` alone from `83.63% → 84.54%` exact (`5.51% → 5.20%` CER) with zero extra download.
- **Improved personalization shrinkage (`shrink=8.0`):** across 3 independent support-split seeds (`410`, `862`, `1211`, 43 val-2 writers), stronger shrinkage raised single-model `k=10` gain from `+0.55 → +0.64 pp` and cut 3-model ensemble harm rate at `k=5` from `21.7% → 18.6%` (`k=10`: `24.0% → 20.2%`, **`+0.66 pp`** on top of the `86.57%` ensemble).
- **ALL-CAPS single model:** `63.16%` (`21.26%` CER) → **`89.47%` (`5.12%` CER)**.
- Exact unlearning verified: **`0/42`** recovery mismatches after deleting corrupted examples.

### Isolated Character Recognition (`CharNet`, EMNIST ByClass)
Dedicated `1.05M`-parameter SE-ResNet (`4.2 MB` checkpoint, local-only `artifacts/charnet.pt`) trained on writer-varied **EMNIST ByClass** (`62` classes: `0–9`, `A–Z`, `a–z`, `cap=4,000/class/epoch` balanced resampling from `628,139` training samples to counter the `20×` digit/letter imbalance), paired with EMNIST-matched framing (`24×24` in `28×28` + `0.8px` Gaussian anti-aliasing halo) and reversible 3-example FiLM personalization:

| Evaluation Split | Top-1 Exact | Top-2 | Case-Insensitive | Macro (62-class) |
|---|---:|---:|---:|---:|
| **Official EMNIST ByClass test** (`116,323` chars) | **82.60%** | **95.74%** | **87.33%** | **72.92%** |
| 4 handwritten/print fonts (`a–z`, `A–Z`, `208` chars)* | **72.6%** | **95.2%** | **88.5%** | — |
| 4 handwritten/print fonts (`0–9`, `40` digits)* | **92.5%** | — | — | — |

*\*Bradley Hand Bold, ChalkboardSE, Comic Sans MS, Georgia (vs `54.3%` top-1 with the word model + 1-char CTC fallback). Including extreme cursive SnellRoundhand: `64.9%` top-1 / `87.5%` top-2 letters, `92.5%` digits.*

---

## Key Challenges & Fixes

- **Peak-frame shift collapse in ensembling:** Averaging frame logits across independently trained CTC models dropped accuracy from `~83%` to `73.78%` because each model placed character peaks at slightly shifted frames. Switching to exact CTC log-likelihood rescoring raised the ensemble to `85.69%` val 1 / `86.56%` val 2.
- **PyTorch macOS ARM64 edge cases:** Added a `ctypes` `sysctlbyname` preflight (`ensure_safe()`) before importing PyTorch so restricted sandboxes fail cleanly, and duplicated batch-size-1 CPU tensors during backward gradient extraction to avoid a PyTorch 2.16 ARM64 singleton VJP bug.
- **Reversible personalization without weight drift:** Storing only compressed `(strip, text)` examples lets any word be corrected or deleted with exact state recovery.

## Repository Structure

```text
Glyph/
├── glyph_core.py      # Engine & CLI: preflight, preprocessing, CRNN/CRNNv2, CTC, FiLM, training
├── demo.py            # Local web app (embedded HTML/CSS/JS, zero external dependencies)
├── test_glyph.py      # Verification tests (CTC, finite-diff gradients, persistence, unlearning)
├── preview.png        # Screenshot of the local web UI
├── requirements.txt   # torch, numpy, pillow
├── README.md
└── .gitignore
```

## Notes on Development, Data & Limitations

- **AI-assisted development:** Built iteratively with AI coding tools used to accelerate scaffolding, UI polish, and refactoring, with core architecture, evaluation splits, testing, and debugging reviewed and verified locally.
- **Data & licensing:** Raw datasets and binary weights are not committed. Trained on the **IAM Handwriting Database** (CC BY-NC 4.0, noncommercial research only; Marti & Bunke, 2002; [Zenodo 19003721](https://zenodo.org/records/19003721)), **GNHK** (CC-BY-4.0), and **EMNIST ByClass** (NIST SD19, local research input only for `CharNet`; Cohen et al., 2017).
- **Limitations & roadmap:** Isolated single words only (no full-page note segmentation yet), ~26.6% (`33/124`) of IAM test writers saw slight declines at 10 random labels, and IAM lacks verified multi-session timestamps. Planned next steps: full-page note segmentation (page → lines → words) and an always-on client-side browser demo.
