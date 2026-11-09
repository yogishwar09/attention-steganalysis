#!/usr/bin/env bash
# Download the ALASKA2 dataset (Kaggle competition "alaska2-image-steganalysis").
#
# One-time setup:
#   1. Sign in at https://www.kaggle.com and open
#      https://www.kaggle.com/competitions/alaska2-image-steganalysis/rules
#      then accept the competition rules (required, or the download is refused).
#   2. Kaggle > Settings > API > "Create New Token" saves kaggle.json;
#      move it to ~/.kaggle/kaggle.json and run: chmod 600 ~/.kaggle/kaggle.json
#   3. pip install kaggle
#
# Size: about 32 GB zipped, ~33 GB unzipped (75,000 covers x 4 versions, 512x512 JPEG).
set -euo pipefail

DEST="${1:-data/alaska2}"
mkdir -p "$DEST"
kaggle competitions download -c alaska2-image-steganalysis -p "$DEST"
unzip -q "$DEST/alaska2-image-steganalysis.zip" -d "$DEST"
rm "$DEST/alaska2-image-steganalysis.zip"
ls "$DEST"
echo "Done. Train with: python train.py --data-root $DEST"
