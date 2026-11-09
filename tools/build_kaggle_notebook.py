"""Build kaggle/alaska2_attention_cnn.ipynb from the project's source files.

The notebook is self-contained: it writes the package into the Kaggle session
with %%writefile cells, so nothing has to be uploaded or pip-installed. Re-run
this script after changing any source file so the notebook stays in sync.

    python tools/build_kaggle_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "steganalysis/__init__.py",
    "steganalysis/srm.py",
    "steganalysis/attention.py",
    "steganalysis/model.py",
    "steganalysis/data.py",
    "steganalysis/metrics.py",
    "steganalysis/gradcam.py",
    "steganalysis/utils.py",
    "steganalysis/inference.py",
    "steganalysis/report.py",
    "train.py",
    "evaluate.py",
    "predict.py",
]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = """
# Attention-Based CNN for Detecting Content-Adaptive Image Steganography (ALASKA2)

Project Stage I (CD753PC): K. Manasa, N. Anshika Nissi, P. Yogishwar. Guide: Dr. Barnali Gupta Banik.

**Before running**
1. Join the competition once: open *alaska2-image-steganalysis* on Kaggle and accept its rules.
2. In this notebook: **Add Input → Competitions → ALASKA2 Image Steganalysis**.
3. **Settings → Accelerator → GPU T4 x2** (or P100). Internet can stay off.
4. For long training use **Save Version → Save & Run All (Commit)**. It runs in the background
   for up to 12 hours, and everything in `/kaggle/working` is kept as the version's output.

Proposed system architecture: input JPEG → preprocessing (decoding & normalisation) → high-pass
residual extraction → CNN backbone → CBAM attention (channel → spatial) → classification layer (cover /
stego) → prediction with confidence, Grad-CAM heatmap and forensic report.
"""

FIND_DATA = r"""
import os, glob, torch
DATA_ROOT = None
for cand in sorted(glob.glob('/kaggle/input/**/', recursive=True), key=len):
    if os.path.isdir(os.path.join(cand, 'Cover')) and os.path.isdir(os.path.join(cand, 'JUNIWARD')):
        DATA_ROOT = cand.rstrip('/')
        break
assert DATA_ROOT, 'ALASKA2 not found: Add Input -> Competitions -> ALASKA2 Image Steganalysis'
print('ALASKA2 at', DATA_ROOT, '|', {d: len(os.listdir(os.path.join(DATA_ROOT, d))) for d in ['Cover', 'JMiPOD', 'JUNIWARD', 'UERD']})
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or 'NONE - enable a GPU accelerator')
"""

CONFIG = """
# ---- experiment settings -------------------------------------------------
MODEL      = 'srm_cbam'   # the attention CNN: high-pass residuals -> CNN backbone -> CBAM -> classifier
LIMIT      = 20000        # image ids to use (x4 versions). None = all 75,000
EPOCHS     = 15
CROP       = 256          # training crop (multiple of 8); evaluation uses the full 512x512 image
BATCH      = 32
LR         = 1e-3
WIDTH      = 32           # CNN backbone channel width
HOURS      = 11.0         # stop and save before Kaggle's 12-hour limit
RUN        = '/kaggle/working/run'
# To continue an earlier run: add that notebook version's output as an input and set its run folder here,
# e.g. '/kaggle/input/<your-notebook>/run'. Use the same MODEL / LIMIT / WIDTH as before.
RESUME_DIR = None
# --------------------------------------------------------------------------
"""

TRAIN = """
import shutil, subprocess
resume = ''
if RESUME_DIR:
    shutil.copytree(RESUME_DIR, RUN, dirs_exist_ok=True)   # inputs are read-only; continue in /kaggle/working
    resume = f'--resume {RUN}/last.pt'
limit = f'--limit {LIMIT}' if LIMIT else ''
cmd = (f'python train.py --data-root {DATA_ROOT} --model {MODEL} {limit} --epochs {EPOCHS} --crop {CROP} '
       f'--batch-size {BATCH} --lr {LR} --width {WIDTH} --workers 4 --time-limit-hours {HOURS} --out {RUN} {resume}')
print(cmd)
subprocess.run(cmd, shell=True, check=True)
"""

HISTORY = """
import json, matplotlib.pyplot as plt
h = json.load(open(f'{RUN}/history.json'))
ep = [r['epoch'] for r in h]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(ep, [r['train_loss'] for r in h], 'o-'); ax[0].set(title='Training loss', xlabel='epoch')
for k in ['val_accuracy', 'val_auc', 'val_weighted_auc']:
    ax[1].plot(ep, [r[k] for r in h], 'o-', label=k[4:])
ax[1].set(title='Validation', xlabel='epoch'); ax[1].legend(); plt.show()
"""

EVAL = """
subprocess.run(f'python evaluate.py --checkpoint {RUN}/best.pt --data-root {DATA_ROOT} --workers 4 --batch-size {BATCH}',
               shell=True, check=True)
from IPython.display import Image as Show, display
display(Show(f'{RUN}/eval_test/roc_confusion.png'))
"""

PREDICT = """
# Heatmaps for one held-out photo: its cover and its three stego versions.
split = json.load(open(f'{RUN}/split.json'))
img_id = split['test'][0]
files = [f'{DATA_ROOT}/{d}/{img_id}.jpg' for d in ['Cover', 'JMiPOD', 'JUNIWARD', 'UERD']]
subprocess.run(f'python predict.py --checkpoint {RUN}/best.pt --out /kaggle/working/predictions ' + ' '.join(files),
               shell=True, check=True)
for f in sorted(glob.glob('/kaggle/working/predictions/*_heatmap.png')):
    display(Show(f))
print(open(f'/kaggle/working/predictions/{img_id}_report.json').read())
"""

OUTRO = """
## Outputs (in this version's Output tab)
* `run/best.pt`: best checkpoint (by validation weighted AUC); `run/last.pt`: latest, for resuming
* `run/history.json`, `run/split.json`
* `run/eval_test/metrics.json`, `run/eval_test/roc_confusion.png`: test-set results per algorithm
* `predictions/*_heatmap.png`, `predictions/*_report.pdf` (forensic report), `predictions/*_report.json`

If training stopped at the time limit, start a new version with this one's output added as an input,
set `RESUME_DIR`, and run again. Training continues from the last finished epoch.
"""


def build() -> dict:
    cells = [md(INTRO), code("!mkdir -p steganalysis")]
    cells.append(md("## 1. Project source\nThese cells write the package into the session (generated from the repository)."))
    for rel in SOURCES:
        cells.append(code(f"%%writefile {rel}\n" + (ROOT / rel).read_text()))
    cells += [
        md("## 2. Locate ALASKA2 and the GPU"), code(FIND_DATA),
        md("## 3. Settings"), code(CONFIG),
        md("## 4. Train\nOne log line every 200 steps with speed and ETA. Check the ETA on the first lines and "
           "lower `LIMIT` or `EPOCHS` if a run would not fit in the time limit."), code(TRAIN),
        md("## 5. Training curves"), code(HISTORY),
        md("## 6. Test-set evaluation (cover vs each algorithm)"), code(EVAL),
        md("## 7. Prediction, confidence, Grad-CAM heatmap and forensic report"), code(PREDICT),
        md(OUTRO),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    out = ROOT / "kaggle" / "alaska2_attention_cnn.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(build(), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
