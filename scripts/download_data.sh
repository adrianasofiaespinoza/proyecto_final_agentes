#!/usr/bin/env bash
# Download the Superstore dataset from Kaggle into data/raw/.
# Needs the Kaggle CLI (pip install -r requirements.txt) and your own API token in
# ~/.kaggle/kaggle.json (Kaggle → Settings → API → Create New Token).
# Run from the project root: bash scripts/download_data.sh
set -e
kaggle datasets download vivek468/superstore-dataset-final -p data/raw --unzip
