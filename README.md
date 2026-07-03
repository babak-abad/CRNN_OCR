# CRNN OCR - License-Plate Recognition with CNN + LSTM

A deep-learning OCR for **already-cropped** license plates built from a
**CRNN**: a convolutional network reads the image, a bidirectional **LSTM**
models the character sequence, and a **CTC** loss aligns the two without any
per-character boxes. Unlike the classical, contour-based
[Adhoc_OCR](https://github.com/babak-abad/Adhoc_OCR), it does **not** segment the
plate into individual glyphs, so it survives blur, low resolution, noise, skew,
shadows and touching characters.

**Repository:** <https://github.com/babak-abad/CRNN_OCR>

```bash
git clone https://github.com/babak-abad/CRNN_OCR.git
cd CRNN_OCR
```

## Why CRNN instead of the adhoc pipeline?

The [adhoc project](https://ai-programmer.com/index.php/projects/ad-hoc-ocr)
thresholds the plate, finds each character as a **contour**, and classifies each
crop with an SVM. That chain breaks whenever segmentation breaks - a single
smudge, a low-res upscale or two touching letters and the whole read fails. The
CRNN removes segmentation entirely: it slides across the plate and emits a
character sequence end to end, learning robustness from millions of degraded
training images.

## Architecture

```
Plate crop (1 x 32 x 160)
    -> CNN backbone (7 conv layers)   collapse height, keep width
    -> Feature sequence (41 x 512)
    -> BiLSTM (2 x 256)               read left-to-right and right-to-left
    -> Per-step scores (41 x 37)      36 characters + 1 CTC blank
    -> CTC greedy decode              "7H5K829"
```

| Component | File |
|-----------|------|
| CNN + BiLSTM + CTC head | [`src/model.py`](src/model.py) |
| Alphabet + CTC decoding | [`src/charset.py`](src/charset.py) |
| Synthetic plate renderer | [`src/plate_gen.py`](src/plate_gen.py) |
| Augmentation + torch `Dataset` | [`src/dataset.py`](src/dataset.py) |
| Training loop (CTC loss) | [`src/train.py`](src/train.py) |
| Inference on a crop | [`src/recognize.py`](src/recognize.py) |

## How CTC ties it together

The CNN emits one prediction **per column** (41 columns here). A character usually
spans several columns, and the gaps emit a special **blank** (`-`). To turn the
column predictions into text you (1) merge runs of the same label and (2) drop the
blanks:

```
raw path : 7 7 - H H - 5 5 5 K - 8 2 2 9   ->  7H5K829
```

The key idea is that **many** column alignments decode to the same string, so no
per-character boxes are needed. For a two-letter label `AB` over six columns, all
of these are valid alignments:

```
A A - B B -  ->  AB      A - - - - B  ->  AB
- A - - B -  ->  AB      A A A - B B  ->  AB
```

The blank is what allows repeated letters: to output `AA` a blank must sit between
them (`A - A`), otherwise the merge step fuses them into one `A`. Training never
picks a single "correct" alignment. The **CTC loss** is the negative log of the
summed probability of *every* path that decodes to the label:

```
loss(y) = -log  Σ_{π ∈ B⁻¹(y)}  Π_t  p_t(π_t)
```

where `B` is the collapse operation and `B⁻¹(y)` is every column path that
collapses to target `y`. That sum over exponentially many paths is computed with a
forward–backward dynamic program (via [`nn.CTCLoss`](src/train.py)), so one
backward pass pushes the network toward all plausible alignments at once. The
worked example is illustrated in the `04_ctc_example.png` figure.

## Data sources

> **No images or trained model ship with this repository.** The `data/`,
> `models/` and `outputs/` folders are git-ignored. There are two kinds of
> images, obtained two different ways:

- **Training data is *generated*, not downloaded.** `python -m src.train` renders
  random `0-9 / A-Z` plate strings and augments them on the fly - rotation,
  perspective, blur, low resolution, noise, uneven light, touching characters -
  in [`src/dataset.py`](src/dataset.py). The label is the string we drew, so no
  annotated character dataset is required.
- **Real plate crops (optional)** to test the model on genuine photos can be
  downloaded from the public **OpenALPR Benchmark**
  (<https://github.com/openalpr/benchmarks>).

For a larger real ALPR dataset to fine-tune or benchmark on:

- Kaggle **ALPR License Plates**: <https://www.kaggle.com/datasets/raj4126/alpr-license-plates>
- **RodoSol-ALPR** (20k images, plate text + corners): <https://github.com/raysonlaroca/rodosol-alpr-dataset>
- **OpenALPR Benchmark** (EU + US, annotations): <https://github.com/openalpr/benchmarks>

Each plate image comes with a ground-truth text label; drop cropped plates into
`data/real/` and run `run_pipeline.py` on them (or fine-tune the model).

## Setup

Install PyTorch first (CUDA build for an NVIDIA GPU), then the rest:

```bash
python -m venv .venv
.venv\Scripts\activate                                   # Windows

# GPU (CUDA 12.1 wheels - RTX 3060, driver 546.80 / CUDA 12.3):
pip install torch --index-url https://download.pytorch.org/whl/cu121
# CPU-only machine: pip install torch

pip install -r requirements.txt
```

## Usage

```bash
# 1. TRAIN the network (CTC loss on generated plates) -> models/crnn_ocr.pt
python -m src.train --iterations 4000            # ~5 min on an RTX 3060

# 2. READ one plate crop (no training)
python run_pipeline.py --image data/samples/plate_7H5K829.png
```

Training data is generated on the fly, so there is no download step. To evaluate on
real photos, download cropped plates from the datasets linked above and place them
in `data/real/`.

## Results

Trained purely on generated plates (~4000 iterations, batch 64, Adam + OneCycle):

| Quantity | Value |
|----------|-------|
| Classes | 37 (0-9, A-Z, + CTC blank) |
| Input | 32 x 160 grayscale |
| Parameters | ~8.7 M |
| Held-out **sequence** accuracy (medium-difficulty synthetic) | ~99% |
| Held-out **character** accuracy | ~99.8% |

On the easy-to-hard comparison the CRNN reads blurred, low-resolution, noisy,
skewed, shadowed and touching-character plates that the adhoc pipeline cannot.

## Layout

```
src/            model, charset, plate_gen, dataset, train, recognize
run_pipeline.py read one plate crop with the trained model
article/        HTML write-up + figures
models/         trained model (crnn_ocr.pt)  [git-ignored]
outputs/        generated results and figures  [git-ignored]
```

## Limitations

Trained on Latin `0-9 / A-Z` plates only; it does not read non-Latin scripts
(Persian/Arabic/Chinese) without retraining on that alphabet, and a real
deployment still needs a separate **detector** to crop the plate first. Accuracy
on genuine photos improves further by fine-tuning on a real ALPR dataset (links
above). Configuration (image size, alphabet, model width, training) lives in
[`src/config.py`](src/config.py).

Full write-up: <https://ai-programmer.com/index.php/projects/crnn-ocr>
