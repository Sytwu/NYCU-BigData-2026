#!/usr/bin/env bash
# Reproduce the final submission and every number and figure of the report. Run from Assignment3/.
set -euo pipefail
export OMP_NUM_THREADS=4
PY=${PY:-python}

bash download.sh                 # competition data -> data/
$PY -m experiments.zoo linear lgbm ebm_clf ebm_clf_aonly lgbm_bag lgbm_ai lgbm_ai_bag cat_clf_ar   # OOF/test cache, 3 seeds
# optional, Q3 reference row only (GPU + TabPFN token): $PY -m experiments.tabpfn_oof
$PY -m experiments.group_policy  # final model -> outputs/e7/subs/group_policy.csv
for q in q1_analysis q2_design q3_ablation q4_explain; do
    $PY -m questions.$q          # -> outputs/report/
done
