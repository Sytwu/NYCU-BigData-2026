#!/usr/bin/env bash
# Final run: fetch GH Archive up to END, build the 8 tables with the official preprocess.py, re-check the
# scorer, train the GNN on every labelled week, write outputs/output_315551056.csv and check its format.
# The tables cover GH Archive 2025-12-01 00:00 UTC up to END (default: the last full hour, UTC).
set -euo pipefail
cd "$(dirname "$0")"
END=${END:-$(date -u -d '1 hour ago' '+%Y-%m-%d %H:00')}
[ -d assignment2 ] || git clone --depth 1 https://github.com/nycubigdata-2026fall/BigData2026-Assignment2.git assignment2
python fetch.py 2025-12-01 "$END"                                    # cohort-filtered hour files -> gharchive/
rm -rf data
python assignment2/scripts/preprocess.py --raw gharchive --out data  # -> data/db/*.parquet
python data.py
python model.py
python assignment2/scripts/evaluate.py --pred outputs/output_315551056.csv --input assignment2/submission/test_input.csv
