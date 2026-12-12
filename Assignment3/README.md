# Assignment 3: Explainable Model for Wine Quality Inference

NYCU Big Data, Fall 2026 · student 315551056

Kaggle competition `nycu-big-data-2026-fall-assignment-3`: predict the quality grade (3–8) of 10,000 wines from 11
physicochemical features, given 15,000 labelled wines. The score is quadratic weighted kappa (QWK).
Only the files on the competition's Data tab are used.

The final model is **lookup + group policy** (`experiments/group_policy.py`, public LB 0.4450):

1. **Stage 1 (intrinsic).** Look the grade up from `floor(alcohol)`: 9 → 5, 10 → 6, 11 → 7, 12 → 8, 13+ → 6.
2. **Stage 2 (post-hoc).** Within each alcohol group, rank the wines by the mean of their within-group percentiles
   under two models: a LightGBM regressor (5-seed bag, with `floor(alcohol)` as a feature) and a CatBoost classifier
   (expected grade). The lowest-ranked fraction of a group is demoted one grade. The fractions are learned on train:
   10% of 11.x, 40% of 12.x. TreeSHAP explains the ranking.

Every QWK in the report is honest: cut points or the policy are fitted on 4/5 of train and graded on the other 1/5,
over 3 model seeds × 5 splits (`core.metrics.honest_qwk`).

## Setup

```bash
conda create -n bigdata python=3.11 && conda activate bigdata
pip install -r requirements.txt
pip install typst          # only to build the report PDF and Figure 2
```

`download.sh` needs a Kaggle API token: `KAGGLE_API_TOKEN`, or else the file `../.kaggle/access_token` (repo root, gitignored).

## Run

Run everything from `Assignment3/`.

| Command | What it does |
|---|---|
| `bash run.sh` | The whole pipeline: data, model cache, final submission, report figures and tables |
| `bash download.sh` | Competition data → `data/` (checks the row counts) |
| `python -m experiments.zoo linear lgbm ebm_clf ebm_clf_aonly lgbm_bag lgbm_ai lgbm_ai_bag cat_clf_ar` | 5-fold OOF + test predictions for each model, 3 fold seeds → `outputs/e7/<model>_s<seed>.npz` |
| `python -m experiments.group_policy` | **Final model** → `outputs/e7/subs/group_policy.csv` (Kaggle submission 3, public 0.4450) |
| `python -m experiments.candidates` | LightGBM + `floor(alcohol)` bag with global cut points → `outputs/e7/subs/lgbm_ai_bag.csv` (submission 2, public 0.4454) and other candidates |
| `python train.py --model ebm_clf` | EBM classifier with global cut points → `outputs/runs/ebm_clf/submission.csv` (submission 1, public 0.4418) |
| `python -m questions.q1_analysis` … `q4_explain` | Report figures and tables → `outputs/report/` (see below) |
| `python -m experiments.tabpfn_oof` | Optional TabPFN reference row in Q3 (GPU and a TabPFN token in `TABPFN_TOKEN`) |

Report scripts (`questions/`, need the zoo cache and `group_policy.csv`):

| Script | Report question | Output |
|---|---|---|
| `q1_analysis.py` | Q1 preliminary analysis | `q1_data.png` (labels, quality vs alcohol, Spearman), baselines, log-loss information bound |
| `q2_design.py` | Q2 model design | learned rules per alcohol group (`q2_rules.csv`) |
| `q3_ablation.py` | Q3 ablation | `q3_ablation.png`, design and feature ablations, public scores |
| `q4_explain.py` | Q4 explainability | `q4_global.png` (global SHAP), `q4_case.png` (a demoted and a kept 12.x wine) |

Report PDF (Figure 2 is `docs/figures/framework.svg`, the others come from `outputs/report/`):

```bash
python -c "import typst; typst.compile('docs/figures/framework.typ', output='docs/figures/framework.svg', root='.')"
python -c "import typst; typst.compile('docs/report.typ', output='docs/Asg3_315551056.pdf', root='.')"
```

## Files

| Path | Content |
|---|---|
| `core/` | Data loading and submission writer, QWK, cut-point search and honest QWK, base models |
| `train.py` | One model from `core/models.py`: OOF QWK and a submission |
| `experiments/zoo.py` | Model zoo: caches OOF and test predictions |
| `experiments/group_policy.py` | Final model |
| `experiments/candidates.py` | Global-cut-point candidate submissions |
| `experiments/` (others) | Further studies: honest scoring of cached models (`evaluate.py`), CatBoost tuning, TabPFN, LLM in-context learning, VAE features, Bayesian-network generator, last tweaks and final selection (`tweaks.py`) |
| `questions/` | Report figures and tables |
| `outputs/report/` | Report figures and tables |
| `outputs/e7/subs/`, `outputs/runs/ebm_clf/` | The Kaggle submissions |
| `docs/` | Assignment, report template, report (`report.typ`, PDF `Asg3_315551056.pdf`, bilingual reading copy `report.html`), Figure 2 source |
| `ref/` | Notes on related Kaggle solutions and papers |
