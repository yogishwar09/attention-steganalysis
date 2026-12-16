# Attention-Based Deep Learning Framework for Detecting Content-Adaptive Image Steganography

Project Stage – I (CD753PC) · Department of CSE (Data Science), MGIT
Guide: Dr. Barnali Gupta Banik
Team: K. Manasa (23261A6731), N. Anshika Nissi (23261A6743), P. Yogishwar (23261A6746)

**Live demo: https://yogishwar09.github.io/attention-steganalysis/**. Upload a JPEG (or pick a sample) and get the
prediction, confidence score, Grad-CAM heatmap and forensic report. The model runs entirely in your browser
(ONNX Runtime Web), so no image is uploaded anywhere.

An image steganalysis system that classifies a JPEG image as a **cover** or **stego**
image. It uses high-pass residual extraction and a CNN with a Convolutional Block
Attention Module (CBAM), reports a **confidence score**, generates a **Grad-CAM heatmap**
of the regions that influenced the prediction, and produces a **forensic report**. It is
trained on the **ALASKA2** dataset (JPEG covers + J-UNIWARD, UERD and JMiPOD stego images).

## Proposed methodology → implementation

| # | Step (project deck) | Implementation |
|---|---|---|
| 1 | **Image acquisition**: accepts JPEG images | `Analyzer.analyze_bytes` rejects anything that is not JPEG; dataset loader reads `.jpg` |
| 2 | **Preprocessing**: decoding & normalisation | JPEG decoded to RGB at full resolution (`data.load_image`), then `model.Preprocess` scales to [0, 1]. No resizing: it would erase the stego signal |
| 3 | **High-pass residual extraction** | `model.HighPassResidual`: 30 fixed SRM high-pass kernels per colour channel (90 residual maps) + truncation |
| 4 | **CNN backbone** | `model.Backbone`: a stem plus 6 residual blocks; the first 2 keep full resolution so the weak noise is not averaged away, then 4 downsample |
| 5 | **CBAM attention module** | `attention.CBAM` on the backbone output: channel attention → spatial attention |
| 6 | **Classification** | `model.Classifier`: global average pooling → dropout → fully connected → 2 classes (cover, stego), softmax |
| 7 | **Grad-CAM** | `gradcam.GradCAM` on the CBAM-refined features, for the predicted class |
| 8 | **Output**: classification result, confidence and visual explanation | `inference.Analyzer` (prediction + confidence + heatmaps) and `report.forensic_report_pdf` (forensic report) |

## System architecture

```
Input JPEG image (cover or stego)
  → Image preprocessing        decoding & normalisation          3 × H × W, values in [0, 1]
  → High-pass residual extraction  30 SRM filters × 3 channels  90 × H × W
  → CNN backbone               residual blocks                   16w × H/16 × W/16
  → CBAM attention module      channel → spatial attention       16w × H/16 × W/16
  → Classification layer       pool → FC → softmax               P(cover), P(stego)
      ├─ Prediction            class & confidence
      ├─ Grad-CAM              visual heatmap
      └─ Forensic report       classification summary & heatmap
```

`w` is the backbone width (`--width`, default 32: about 5 M parameters). Training uses
cross-entropy over the two classes, AdamW, warm-up plus a cosine learning rate, balanced
cover/stego pairs, lossless flips and rotations, and 8×8-aligned crops. The best epoch
is chosen by validation weighted AUC.

## Live demo on GitHub Pages (`docs/`)

`docs/` is a browser-only version of the web application, served by GitHub Pages
(Settings → Pages → Deploy from a branch → `main` / `/docs`). It has the same use cases,
architecture view, heatmaps and forensic report (PDF and JSON) as `webapp/`, with no server:

- `tools/export_onnx.py` exports the trained network to ONNX with every output the app shows.
  Grad-CAM is computed in closed form inside the graph: the classification layer is global
  average pooling + one linear layer, so the gradient-weighted map equals ReLU(Σ_k W[c,k]·A_k)
  up to a positive scale.
- The browser decodes the JPEG with libjpeg-turbo, giving the same pixels as Pillow, so the
  in-browser results match `predict.py` (checked to 6 decimal places on the test samples).
- Images over 1.6 megapixels are analysed on a centred 1024×1024 crop aligned to the 8×8 JPEG grid
  (never resized), so the page stays fast on phones and laptops.

To publish a different checkpoint (for example the ALASKA2 model from Kaggle), rebuild and push `docs/`:

```
python tools/build_site.py --checkpoint run/best.pt --data-root data/alaska2
```

## Use case: the web application

```bash
python webapp/app.py --checkpoint runs/demo_jpeg/best.pt     # then open http://127.0.0.1:5055
```

The application implements the project's use case diagram, *Image Steganalysis System*:

| Use case | In the application |
|---|---|
| **Upload Image** | Drop or choose a JPEG (other formats are refused), or pick a held-out sample JPEG. A preview shows the file and its dimensions. |
| **Request Steganalysis** (includes Preprocess → Analyse → Classify Image) | The button runs the pipeline, and the three included steps tick off as they complete. The **Proposed System Architecture** diagram then fills in, stage by stage, with that image's real outputs: the decoded/normalised input, the high-pass residual, backbone feature maps, CBAM channel weights and spatial attention map, class probabilities, the Grad-CAM heatmap, and per-stage timings. |
| **View Prediction Result** | Cover image or stego image. |
| **View Confidence Score** | The softmax probability of the predicted class, with P(cover) and P(stego). |
| **View Attention Heatmap** | Grad-CAM (and the CBAM spatial attention map) over the image, with an opacity slider and the three most suspicious regions marked and listed. |
| **Generate Forensic Report** | A one-page PDF with the classification summary and heatmap: file name, SHA-256 hash, JPEG quality estimate, dimensions, prediction, confidence, Grad-CAM and attention heatmaps, suspicious regions, model and time. JSON is also available. |
| **View Results** | All of the above together, then **Analyse another image** returns to the start. |

## Setup

```bash
cd ~/attention-steganalysis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## 1. Quick demo on synthetic JPEGs (minutes, no download)

```bash
python tools/make_synthetic_alaska.py --out data/synthetic_jpeg --n 600
python train.py --data-root data/synthetic_jpeg --epochs 20 --width 16 --crop 128 --lr 2e-3 --out runs/demo_jpeg
python evaluate.py --checkpoint runs/demo_jpeg/best.pt
python predict.py --checkpoint runs/demo_jpeg/best.pt data/synthetic_jpeg/JUNIWARD/00013.jpg
python webapp/app.py --checkpoint runs/demo_jpeg/best.pt
```

The generator writes colour JPEGs in the ALASKA2 folder layout. It embeds in the JPEG
domain, changing quantised luminance DCT coefficients by ±1 in textured blocks, with
three simplified cost rules named after J-UNIWARD, UERD and JMiPOD. Its embedding is
much stronger than ALASKA2's, so the demo model scores far higher than a real ALASKA2
model will. **Use it to show the system working; report results from ALASKA2.**

## 2. ALASKA2

```bash
./scripts/download_alaska2.sh data/alaska2   # needs a Kaggle account; see the script header
```

Layout: `data/alaska2/{Cover,JMiPOD,JUNIWARD,UERD}/00001.jpg ... 75000.jpg`
(512×512 JPEG, quality 75/90/95, about 33 GB).

```bash
python train.py --data-root data/alaska2 --limit 5000 --crop 256 --epochs 20 --out runs/alaska_5k   # first result
python train.py --data-root data/alaska2 --crop 256 --epochs 30 --batch-size 32 --out runs/alaska_full
python evaluate.py --checkpoint runs/alaska_full/best.pt     # metrics per algorithm + ROC
```

The full 300k-image set needs a CUDA GPU, so use the Kaggle notebook.

## 3. Training on Kaggle (recommended)

`kaggle/alaska2_attention_cnn.ipynb` is self-contained: it writes this package into
the session, finds the attached ALASKA2 data, then trains, evaluates, and produces
predictions, heatmaps and forensic reports.

1. On kaggle.com, open the *ALASKA2 Image Steganalysis* competition once and accept its rules.
2. **Create → New Notebook → File → Import Notebook** and choose `kaggle/alaska2_attention_cnn.ipynb`.
3. **Add Input → Competitions → ALASKA2 Image Steganalysis.**
4. **Settings → Accelerator → GPU T4 x2** (both GPUs are used automatically).
5. Run the first cells, then **Save Version → Save & Run All** to train in the background
   (up to 12 h; it stops and saves at 11 h).
6. Results are in the version's **Output** tab (`run/best.pt`, `run/eval_test/`, `predictions/`).
   To use the trained model in the web app, download `run/` and pass `run/best.pt` with `--checkpoint`.

To continue a run that hit the time limit, add the previous version's output as an input,
set `RESUME_DIR` in the settings cell, and run again. After editing any source file,
regenerate the notebook with `python tools/build_kaggle_notebook.py`.

## Command line

```bash
python predict.py --checkpoint runs/demo_jpeg/best.pt suspect1.jpg suspect2.jpg
```

For each JPEG it prints the prediction and confidence, and writes `<name>_heatmap.png`,
`<name>_report.json` and `<name>_report.pdf` (the forensic report) to `predictions/`.

## Evaluation

`evaluate.py` reports Accuracy, Precision, Recall, F1-score, AUC, the official ALASKA2
**weighted AUC** (TPR band [0, 0.4] counted twice) and P_E (minimum average error),
overall and per embedding algorithm, on the held-out test split. It also saves the ROC
data and a ROC/confusion-matrix figure.

Outputs in `runs/<name>/`: `best.pt` / `last.pt` (checkpoints; `--resume` continues),
`split.json` (train/val/test split by photograph, no leakage), `history.json`, and
`eval_test/metrics.json`, `roc.json`, `roc_confusion.png`.
