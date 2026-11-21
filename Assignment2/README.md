# Assignment 2: Predicting GitHub User Activity

NYCU Big Data, Fall 2026 · student 315551056

For each of the 4,465 test users, predict whether they will open a PR, open an issue, comment on an
issue, review a PR, comment on a PR diff, or push during 2026-11-21 16:00 – 11-28 16:00 UTC
(11/22 00:00 – 11/29 00:00 Taiwan time).
The score is (macro-F1 + micro-F1) / 2.

The model is a **temporal heterogeneous GNN that runs directly on the relational database**:
every row of the 8 tables is a node, every foreign key is an edge, and each weekly training
sample is a snapshot of the graph at its cutoff time.

## Setup

```bash
conda create -n bigdata python=3.11 && conda activate bigdata
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
conda install -c conda-forge librsvg         # only for figures/diagrams.py (`rsvg-convert`)
git clone --depth 1 https://github.com/nycubigdata-2026fall/BigData2026-Assignment2.git assignment2
```

## Data

**Data source: [GH Archive](https://www.gharchive.org/)** (public archive of GitHub events), turned into
the 8 tables by the course's `assignment2/scripts/preprocess.py`.

**Time period used: 2025-12-01 00:00 UTC to the last hour before the final run** (the final run used
the 8,528 hour files 2025-12-01 00:00 – 2026-11-21 07:59 UTC; last event 07:57:50). The test week starts 2026-11-21 16:00 UTC.

Two equivalent ways to build the tables:

```bash
# official: download every hour file (~250 GB), then preprocess
wget -P gharchive https://data.gharchive.org/2025-12-{01..31}-{0..23}.json.gz   # ... and every month up to the test week
python assignment2/scripts/preprocess.py --raw gharchive --out data

# what run.sh does: fetch.py downloads each hour and keeps only the lines preprocess.py keeps
# (the cohort's events, via preprocess.py's own extract_hour), so gharchive/ is < 1 GB; same tables
python fetch.py 2025-12-01 "2026-11-21 08:00"
python assignment2/scripts/preprocess.py --raw gharchive --out data
```

The tables are written to `data/db/`. Building them from the full and from the filtered hour files was
checked to give identical Parquet files.

A single 24 GB GPU is enough (peak use is about 15 GB). Training on CPU works but is slow.

## Run

| Command | What it does | Time |
|---|---|---|
| `./run.sh` | Fetches GH Archive up to the last hour (`END="2026-11-21 08:00" ./run.sh` reproduces the final run), builds the tables, runs the checks, trains, writes `outputs/output_315551056.csv` and checks its format | ~80 min first time (download), ~4 min once `gharchive/` is filled |
| `python model.py` | Trains the GNN on every labelled week and writes the submission plus the weights (`outputs/model_315551056.pt`) | ~5 min |
| `python model.py exp [variant ...]` | Holds out the 3 newest weeks and compares the baseline with all (or the named) variants, 3 seeds each, plus their 3-seed ensemble; `"gnn, hidden=32"` etc. runs an hp config; results in `outputs/exp.csv` | ~15 min per variant |
| `python model.py hp [config or variant ...]` | Hyperparameter search, one change at a time, validated on the 3 weeks before the held-out ones (10/03–10/17), a second, independent check for variants; results in `outputs/hp.csv` | ~15 min per config |
| `python baseline.py` | Rule baseline: predict 1 when the user did the activity at least m times in the last k observed days | ~1 min |
| `python fetch.py [start] [end]` | Downloads the GH Archive hours of [start, end) UTC, keeping only the cohort's events; re-running fetches only missing hours | ~75 min for all hours |
| `python data.py` | Self-checks: the scorer equals `scripts/evaluate.py`, copy-last-week on the 09/27 week vs the README reference score, test users vs the test-user rule | ~30 s |
| `python -m figures.plots` | Data and result charts → `figures/*.png`: daily volume, weekly base rates, persistence, Q2 cross-table F1, ablation, hp grid, threshold window (reads `outputs/exp.csv`, `outputs/hp.csv`) | ~10 s |
| `python -m figures.diagrams` | Method diagrams → `figures/fig_*.svg/png`: schema, message passing, temporal snapshots, drift handling, framework, validation protocol | ~20 s |

## Files

| File | Content |
|---|---|
| `data.py` | Loading, labels, upstream-gap detection, test-user rule, gap-aware recent counts, scorer |
| `graph.py` | The database as a PyG `HeteroData` graph, snapshot masks, time encoding, RelGNN-style routes |
| `model.py` | GNN, training, threshold tuning, experiments, final prediction |
| `baseline.py` | Rule baseline |
| `fetch.py` | Cohort-filtered GH Archive download (see Data) |
| `figures/` | Slide figures: `plots.py` (charts), `diagrams.py` (method diagrams), and their outputs |
| `run.sh` | One command for the final run |

## Method

**Labels and test users.** An activity happens at `created_at` (`submitted_at` for reviews) and is
attributed through `PullRequests.author_id`, `Issues.author_id` (non-PR issues),
`IssueComments.author_id`, `PRReviews.reviewer_id`, `PRReviewComments.author_id` and
`Pushes.user_id`. Test users are cohort users with at least 3 activity records in the 90 days
before 2026-11-04 12:00 UTC (17 days 4 hours before the test week); `data.eligible()` reproduces `test_input.csv` exactly, so every training week
uses the same rule.

**Upstream gaps.** GH Archive is missing whole days, for example push from 10/27 on. A day is a
gap when it has fewer than 25% of its 15-day rolling median rows. Per the TA's rule, an activity
whose week touches a gap is not scored, so it is masked in the loss and in validation. Count
features use only gap-free days.

**Graph.** 2.59M nodes of 8 types and 10.1M edges of 37 types: 19 FK relations (20 minus the known-later `merged_by_id`) plus their reverses (the self-referencing `in_reply_to_id` has none). Node
features come from non-text columns, such as draft, review state, bot and is-new-ref. Known-later
columns (`merged_at`, `merged_by_id`, `closed_at`, `state_reason`, `dismissed_at`) are not used.

**Temporal modelling.**
- Each weekly sample uses cutoff c = week start − 3 h, the same lag as the final run.
- Only edges whose two rows were seen before c take part, so messages never come from the future.
- Every node gets its age at c as log(1+age), exp(−age), exp(−age/7) and exp(−age/30).
- Each user also gets 48 gap-aware counts: 6 activities over the last 1, 2, 3, 5, 7, 14, 28 and 56 observed days.

**Model.**
- Per-type linear encoders feed 3 layers of `HeteroConv` with one `SAGEConv` per edge type, summed, with ReLU and a residual.
- The optional RelGNN-style routes send a message from a user straight to the PR/repo/issue that a bridge row (push, review, comment) links them to, in one hop and carrying the bridge row's features, and back.
- The user embedding is concatenated with the 48 counts and passed through an MLP to 6 logits.
- Loss: masked BCE, Adam, 15 epochs, each step one weekly snapshot on the full graph.

**Thresholds.** Base rates drift a lot (open_pr ranges from 1% to 29% of users per week), so each
activity's probability threshold is the F1-optimal one over the 8 newest weeks where that activity
is scored. The F1-optimal cut moves with the base rate, so a short window is pulled around by a single
odd week; 8 weeks beat 2 and 4 weeks on both sets of validation weeks.

## Results

Validation weeks start 10/24, 10/31 and 11/07 (16:00 UTC). Push is unscored in all three because of
upstream gaps. Training uses the 38 earlier weeks. Scores are the mean ± std over 3 seeds, thresholds
from the 8 newest scored weeks. Results: `outputs/exp.csv`.

| Variant | Score |
|---|---|
| Baseline: last 7 days ≥ 1 | 0.3422 |
| **GNN (final)** | **0.4105 ± 0.0018** |
| GNN without the graph, MLP on counts (Q2) | 0.3831 ± 0.0066 |
| GNN without temporal encoding (Q3) | 0.3312 ± 0.0059 |
| GNN + RelGNN-style routes (Q2) | 0.4069 ± 0.0016 |
| GNN + staleness: gap days skipped by the last 7 observed days (Q3) | 0.4062 ± 0.0020 |
| GNN without the summer weeks | 0.4038 ± 0.0025 |
| GNN trained on the post-summer weeks only | 0.3714 ± 0.0083 |
| GNN + per-week logit offsets, dropped at prediction (Q3) | 0.4059 ± 0.0025 |
| GNN + fine-tune on post-summer weeks (from 09/03) (Q3) | 0.4085 ± 0.0028 |
| GNN + fine-tune from 09/18 (when non-push volume dropped) | 0.4085 ± 0.0015 |
| GNN + offsets + fine-tune | 0.4081 ± 0.0023 |
| GNN, graph keeps only events from the last 180 / 90 / 30 days | 0.4065 / 0.4063 / 0.4030 |
| GNN, 3-seed ensemble | 0.4086 |
| GNN + fine-tune, thresholds from 2 / 4 weeks | 0.3940 ± 0.0022 / 0.3945 ± 0.0046 |

Second check on the weeks starting 10/03–10/17 (push unscored, pr_review_comment unscored on 10/03;
training uses the 35 earlier weeks; `outputs/hp.csv`):

| Variant | Score |
|---|---|
| Baseline | 0.3767 |
| **GNN** | **0.4145 ± 0.0005** |
| GNN + fine-tune (from 09/03 / 09/18) | 0.4146 ± 0.0030 / 0.4128 ± 0.0024 |
| GNN + offsets + fine-tune | 0.4153 ± 0.0043 |
| GNN, graph keeps only events from the last 180 / 90 / 30 days | 0.4109 / 0.4086 / 0.4117 |
| GNN, 3-seed ensemble | 0.4225 |
| GNN + fine-tune, thresholds from 2 / 4 weeks | 0.4059 ± 0.0041 / 0.3980 ± 0.0049 |

Hyperparameters were searched one change at a time on these weeks: hidden 32 (0.4120), layers 2 / 4
(0.4118 / 0.4147), lr 3e-4 / 3e-3 (0.4109 / 0.4063), epochs 8 / 30 (0.4115 / 0.4152), BCE positive
weight (neg/pos)^0.5 (0.4129); hidden 128 ran out of GPU memory. None beats the defaults by more than
the seed noise, so the defaults stay.

- The graph adds +0.027 and the temporal encoding +0.079 over the same model without them; without
  temporal encoding the GNN is below the baseline, so knowing *when* things happened matters most.
- Fine-tuning, week offsets and routes tie with the plain GNN on both sets of weeks (within ±0.004),
  so the plain GNN is kept. The ensemble helps on one set (+0.008) and not on the other (−0.002).
- Cutting old events out of the graph (`HP["window"]`) loses 0.003–0.008 on both sets: old history still
  helps, and the row-age features already let the model weigh recent rows more.
- The 8-week threshold window beats 2 and 4 weeks on both sets (+0.01 to +0.02).
- Training on the post-summer weeks only loses 0.04: 9 weeks are too few.
- Push has been nearly absent from GH Archive since 10/27, so it is probably unscored in the test week
  too; the model still predicts it with thresholds from the last weeks where push was scored.

Results are not bit-identical across runs because GPU scatter operations are non-deterministic.
