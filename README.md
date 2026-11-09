# Attention-Based CNN for Detecting Content-Adaptive Image Steganography

Project Stage I (CD753PC). Guide: Dr. Barnali Gupta Banik.
Team: K. Manasa (23261A6731), N. Anshika Nissi (23261A6743), P. Yogishwar (23261A6746).

The system classifies an image as **Cover** or **Stego** with an attention-based
CNN trained on the **ALASKA2** dataset. For each decision it draws heatmaps of
the regions behind it and writes a forensic report.

## Pipeline (matches the proposed methodology)

| Step | Where |
|---|---|
| Data collection: ALASKA2 covers + JMiPOD / J-UNIWARD / UERD stego | `scripts/download_alaska2.sh`, `steganalysis/data.py` |
| Preprocessing: split by image id, normalisation, lossless flips/rotations, 8x8-aligned crops | `steganalysis/data.py` |
| Feature learning: SRM high-pass filters -> residual CNN with CBAM attention | `steganalysis/srm.py`, `attention.py`, `model.py` |
| Classification: one logit, cover vs stego | `train.py` |
| Attention analysis: Grad-CAM + CBAM spatial attention heatmaps | `steganalysis/gradcam.py`, `predict.py` |
| Validation: Accuracy, Precision, Recall, F1, AUC, ALASKA2 weighted AUC, P_E | `steganalysis/metrics.py`, `evaluate.py` |
| Prototype: image in -> prediction + heatmap + JSON forensic report | `predict.py` |

**Images are never resized.** Stego changes are ±1 on DCT coefficients/pixels.
Resizing interpolates pixels and erases that signal, so the "resize" step in
the slides is replaced by cropping.

## The CNN (`srm_cbam`, default)

```
RGB image (0..255)
 └─ SRM layer: 30 fixed high-pass kernels per channel -> 90 residual maps, TLU clamp ±3
 └─ Conv 3x3 -> BN -> ReLU                               (full resolution)
 └─ 2 residual blocks, no pooling                        (learn the stego noise)
 └─ 4 residual blocks, stride 2, each followed by CBAM   (channel + spatial attention)
 └─ Global average pool -> Dropout -> Linear -> P(stego)
```

* **SRM filters** remove image content so the network sees the noise residual
  where the hidden data lives (Fridrich & Kodovsky's Spatial Rich Model).
* **No early pooling**: pooling averages ±1 changes away (the SRNet idea).
* **CBAM** (Woo et al., 2018): channel attention picks informative residual
  maps; spatial attention picks image regions and is shown as a heatmap.

`effnet_cbam` is a second option: ImageNet-pretrained EfficientNet-B0 with a
CBAM block, the backbone family the top ALASKA2 Kaggle solutions used. Use it
as the stronger baseline for the results chapter.

## Setup

```bash
cd ~/attention-steganalysis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## 1. Quick check on synthetic data (minutes, no download)

```bash
python tools/make_synthetic_alaska.py --out data/synthetic --n 600 --size 256
python train.py --data-root data/synthetic --epochs 8 --width 16 --crop 128 --lr 2e-3 --out runs/synthetic
python evaluate.py --checkpoint runs/synthetic/best.pt
python predict.py --checkpoint runs/synthetic/best.pt data/synthetic/JUNIWARD/00013.png
```

Measured on an Apple M4 (MPS), 8 epochs, about 3 minutes: test AUC 0.92,
weighted AUC 0.94. These synthetic numbers only show that the pipeline works.
Do not report them as ALASKA2 results.

## 2. Real ALASKA2

```bash
./scripts/download_alaska2.sh data/alaska2   # needs a Kaggle account; see the script header
```

Layout: `data/alaska2/{Cover,JMiPOD,JUNIWARD,UERD}/00001.jpg ... 75000.jpg`
(512x512 JPEG, quality 75/90/95, about 33 GB in total).

Start small, then scale up:

```bash
# 5,000 ids (~10k training images): a first result in hours on a GPU
python train.py --data-root data/alaska2 --limit 5000 --crop 256 --epochs 20 --out runs/alaska_5k

# full dataset
python train.py --data-root data/alaska2 --crop 256 --epochs 30 --batch-size 32 --out runs/alaska_full

# pretrained baseline
python train.py --data-root data/alaska2 --model effnet_cbam --lr 3e-4 --epochs 15 --out runs/effnet

python evaluate.py --checkpoint runs/alaska_full/best.pt     # per-algorithm table + ROC
```

**Hardware.** The Mac's GPU is fine for the synthetic data and `--limit` runs.
The full 300k-image set needs a CUDA GPU, so use the Kaggle notebook below.

## 3. Training on Kaggle (recommended)

`kaggle/alaska2_attention_cnn.ipynb` is self-contained: it writes this package
into the session, finds the attached ALASKA2 data, then trains, evaluates and
draws heatmaps. Nothing needs uploading or downloading.

1. On kaggle.com, open the *ALASKA2 Image Steganalysis* competition once and accept its rules.
2. **Create → New Notebook → File → Import Notebook** and choose `kaggle/alaska2_attention_cnn.ipynb`.
3. **Add Input → Competitions → ALASKA2 Image Steganalysis.**
4. **Settings → Accelerator → GPU T4 x2** (both GPUs are used automatically).
5. Run the first cells to check the data and GPU. Then **Save Version → Save & Run All**
   so training runs in the background (up to 12 h; it stops and saves at 11 h).
6. Results are in that version's **Output** tab (`run/best.pt`, `run/eval_test/`, `predictions/`).

To continue a run that hit the time limit, start a new version, add the previous
version's output as an input, set `RESUME_DIR` in the settings cell, and run again.

The settings cell starts at `LIMIT = 20000` ids. The first training log lines show
speed and ETA. Raise `LIMIT` (or set it to `None` for all 75,000) once you know an
epoch's duration. Kaggle gives 30 free GPU-hours per week.

After editing any source file, regenerate the notebook: `python tools/build_kaggle_notebook.py`.

## Web prototype: StegoScope

```bash
python webapp/app.py --checkpoint runs/demo/best.pt     # then open http://127.0.0.1:5055
```

Four tabs, one per part of the proposed methodology:

| Tab | What it does |
|---|---|
| **Analyse** | Upload a JPEG/PNG or click a held-out test sample. Shows Cover/Stego with P(stego), the decision margin and a confidence level. A layer viewer (with opacity slider and the top-3 regions boxed) switches between **Grad-CAM**, **CBAM spatial attention**, the **SRM noise residual** the CNN actually sees, and, for stego test samples, the **true changed pixels** with their correlation to Grad-CAM. Optional **test-time augmentation** averages the CNN over the 8 lossless flips/rotations and reports agreement. The **forensic report** prints (or saves as PDF) and downloads as JSON. |
| **Batch screening** | Screen many images, or the whole held-out test set, at once. Gives verdict counts, accuracy/precision/recall/F1/AUC when ground truth is known, a P(stego) histogram against the threshold, a sortable/filterable table, and a CSV export. |
| **Model performance** | Test-set Accuracy, Precision, Recall, F1, AUC, weighted AUC and P_E; ROC curves per embedding algorithm; confusion matrix; per-algorithm table; training loss and validation curves. Reads `eval_test/` next to the checkpoint, so run `evaluate.py` first. |
| **Architecture** | Methodology steps mapped to code, the CNN layer by layer (output shapes, parameters), why each design choice was made, and the 30 SRM kernels. |

The decision threshold defaults to the one **calibrated on the validation set** during training
(the P_E point), because the network trains on crops but analyses full images. It can be
adjusted on the Analyse tab. The Performance tab shows the metrics at both the calibrated
threshold and 0.5. On the small synthetic demo the calibration is noisy; on ALASKA2's large
validation set it is stable.

Images are analysed at full resolution (up to 16 MP / 25 MB). Without `--checkpoint` it uses
`$STEG_CHECKPOINT` or the newest `runs/*/best.pt`. To use a model trained on Kaggle,
download the `run/` folder from the notebook's Output tab and pass `run/best.pt` with `--checkpoint`.
The Performance tab reads `run/eval_test/` from that folder.

## Outputs

* `runs/<name>/best.pt`, `last.pt`: checkpoints (best by validation weighted AUC); `--resume` continues training
* `runs/<name>/split.json`: train/val/test ids (split by photograph, no leakage)
* `runs/<name>/history.json`: per-epoch loss and validation metrics
* `runs/<name>/eval_test/metrics.json` (at the calibrated threshold and at 0.5), `roc.json`, `roc_confusion.png`
* `predictions/<image>_heatmap.png`, `<image>_report.json`

## Notes on metrics

`weighted_auc` is the official ALASKA2 score (ROC area with the TPR band
[0, 0.4] counted twice). It matches the Kaggle reference code to 1e-15 on
realistic scores. It also handles a perfect detector, which the reference
code scores as 0. `pe` is the minimum average error used in steganalysis papers.
