#!/usr/bin/env bash
# Download the Kaggle competition data into data/.
# Auth: KAGGLE_API_TOKEN, else the token in <repo root>/.kaggle/access_token.
set -euo pipefail
cd "$(dirname "$0")"

COMP=nycu-big-data-2026-fall-assignment-3
if [[ -z "${KAGGLE_API_TOKEN:-}" ]]; then
    export KAGGLE_API_TOKEN="$(cat ../.kaggle/access_token)"
fi

mkdir -p data
kaggle competitions download -c "$COMP" -p data --force
unzip -oq "data/$COMP.zip" -d data
rm "data/$COMP.zip"

# Expected row counts (header included), from the assignment slides.
check() { local n; n=$(wc -l < "data/$1"); [[ $n -eq $2 ]] || { echo "data/$1: $n lines, expected $2" >&2; exit 1; }; }
check train.csv 15001
check test.csv 10001
check sample_submission.csv 10001
echo "ok: data/ ready"
