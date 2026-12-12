// Assignment 3 report, styled after the course template
// (docs/Big Data Course - Assignment 3 (Report Template).docx: A4, 1.54 cm margins, Times New Roman
// header/title/headings in #073763, Arial 11 pt body; Tinos/Arimo are their metric-compatible versions).
// Build from Assignment3/ (figures come from outputs/report/, written by run.sh):
//   python -c "import typst; typst.compile('docs/report.typ', output='docs/Asg3_315551056.pdf', root='.')"
// The bilingual reading copy is docs/report.html; keep the two in step.

#let student-name = "Li-Zhong Szu-Tu 司徒立中"
#let student-id = "315551056"
#let repo-url = "https://github.com/Sytwu/NYCU-BigData-2026/tree/main/Assignment3"
#let fa = $floor("alcohol")$
#let navy = rgb("#073763")
#let serif = ("Tinos", "Noto Serif CJK TC")
#let sans = ("Arimo", "Noto Sans CJK TC")

#set page(paper: "a4", margin: 1.54cm, numbering: "1")
#set text(font: sans, size: 11pt, lang: "en")
#set par(justify: true, leading: 0.72em, spacing: 1.1em)
#set list(spacing: 0.85em, indent: 0.4em)
#show heading.where(level: 1): set text(font: serif, size: 15pt, fill: navy, weight: "regular")
#show heading.where(level: 1): set block(above: 1.8em, below: 0.8em)
#show figure: set block(above: 1.3em, below: 1.3em)
#set figure(gap: 0.8em)
#show figure.caption: set text(size: 9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 6pt, y: 4.5pt))
#show table: set text(size: 9.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#let rules = (table.hline(stroke: 0.8pt), table.hline(y: 1, stroke: 0.5pt))
#let prompt(body) = block(below: 1.1em, sticky: true, text(style: "italic", fill: rgb("#444444"), body))

// ---- template header and title ----
#align(right, text(font: serif, size: 13pt, style: "italic")[Big Data Analytics Techniques and Applications, Fall 2026])
#v(0.3em)
#align(center, text(font: serif, size: 20pt, fill: navy)[*Assignment 3 Report:* \ Explainable Model for Wine Quality Inference])
#v(0.2em)
#align(center, text(size: 10pt)[
  #student-name (#student-id) #h(1em) Kaggle display name: #student-id \
  Code: #link(repo-url)
])
#line(length: 100%, stroke: 1.5pt + rgb("#A0A0A0"))

= *(10%) Question 1:* Preliminary Analysis.
#prompt[Please provide preliminary analyses to support your model design (e.g., feature analysis, baseline performance).]

*Setup.* The data has 15,000 training and 10,000 test wines with 11 physicochemical features and quality 3–8, synthetically generated from the red-wine data [1, 2]; only the competition files are used. Train and test are indistinguishable (adversarial AUC 0.497), so models are selected by cross-validation. Every local score is an *honest QWK*: models give 5-fold out-of-fold scores, the cut points or policy that turn scores into grades are fitted on 4/5 of the rows and graded on the other 1/5, and we report mean ± sd over 5 split seeds × 3 model seeds.

#figure(
  image("../outputs/report/q1_data.png", width: 100%),
  caption: [*Data overview.* (a) Label distribution. (b) Mean quality vs alcohol. (c) Spearman $rho$ with quality, overall and pooled within #fa groups.],
)

#figure(
  table(
    columns: (1fr, auto),
    align: (left, center),
    ..rules,
    table.header([Baseline], [Honest QWK]),
    [Lookup table on #fa: 9 → 5, 10 → 6, 11 → 7, 12 → 8, 13+ → 6 (fixed, no cut points)], [0.4205],
    [Linear regression + QWK-fitted cut points], [0.4054 ± 0.0012],
    [EBM classifier, #fa only + cut points], [0.4188 ± 0.0007],
    [EBM classifier, 11 features + cut points], [0.4194 ± 0.0011],
    [LightGBM regressor, 11 features + cut points], [0.4209 ± 0.0010],
    [LightGBM + #fa (5-seed bag), rounded instead of cut points], [0.3112 ± 0.0008],
    table.hline(stroke: 0.8pt),
  ),
  caption: [*Baselines.* The lookup table is the best monotone table on the training labels.],
)

*Observations.*
- *Quality is a step function of #fa (Fig. 1b):* it jumps exactly at 10, 11 and 12% and is flat in between.
- *Little signal is left in the other features (Fig. 1c).* Pooled within #fa groups, every $|rho| <= 0.04$; per group, the largest is pH in 12.x ($-0.16$), the rest are $<= 0.08$ (13+ has only 43 wines). OOF log loss drops from 1.186 (class prior) to 1.062 with a #fa table, but only to 1.060 with CatBoost on #fa + the 10 other features.
- *A five-entry table already matches every learned model (Table 1),* and turning scores into grades matters more than the model: cut points fitted for QWK beat rounding by 0.11.

= *(10%) Question 2:* Model Design.
#prompt[Please provide the figure of your model framework and explain how your design balances explainability and model performance.]

#figure(
  image("figures/framework.svg", width: 100%),
  caption: [*Framework of the final model* ("lookup + group policy"), traced on test wine 19990.],
)

*Stage 1* assigns a grade from the #fa lookup table. *Stage 2* ranks wines inside each alcohol group by the average percentile of two models, a LightGBM regressor [4] and a CatBoost classifier [5] that does not see raw alcohol. Percentiles are taken within the batch being graded (the held-out fold in CV, the test set on Kaggle). For each group it learns one rule, "move the lowest (or highest) fraction $f$ of wines down (or up) one grade", kept only if it improves training QWK.

#figure(
  table(
    columns: 5,
    align: (center, center, center, center, left),
    ..rules,
    table.header([#fa], [Train wines], [Mean quality], [Stage 1], [Stage 2 (learned)]),
    [9.x], [8,108], [5.38], [5], [—],
    [10.x], [3,647], [5.75], [6], [—],
    [11.x], [2,499], [6.17], [7], [→ 6 if mean pct ≤ 0.10],
    [12.x], [703], [6.48], [8], [→ 7 if mean pct ≤ 0.40],
    [13+], [43], [5.98], [6], [—],
    table.hline(stroke: 0.8pt),
  ),
  caption: [*Alcohol groups and learned rules.* 309 test wines (3.1%) are demoted; none are promoted.],
)

*Balancing explainability and performance.*
- *Explainable:* 96.9% of test predictions are a table lookup; each of the other 3.1% is a one-grade demotion with a stated rank, explained by SHAP (Question 4).
- *Accurate:* separate rules per group use the weak within-group signal only where it helps, which global cut points cannot do (Table 4).
- *Robust:* percentiles make the two models comparable. Inside 12.x, LightGBM's rank correlates with raw alcohol ($rho = -0.28$, its bias near 13%) while CatBoost's does not ($-0.03$), so averaging limits that bias.

= *(10%) Question 3:* Ablation Study.
#prompt[Report your final public leaderboard score on Kaggle and conduct an ablation study to evaluate the effectiveness of your model design.]

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, center, center),
    ..rules,
    table.header([Kaggle submission], [Public LB], [Honest QWK]),
    [*Final: lookup + group policy*], [*0.4450*], [*0.4229*],
    [LightGBM + #fa (5-seed bag), global cut points], [0.4454], [0.4212],
    [EBM classifier, global cut points], [0.4418], [0.4194],
    table.hline(stroke: 0.8pt),
  ),
  caption: [*Kaggle submissions* (Baseline 3: 0.4364). The first two are selected for the private leaderboard, which shows the better public score, 0.4454. The public set has only 2,000 rows (sd ≈ 0.005 between near-identical submissions), so we rank by honest QWK.],
)

#figure(
  image("../outputs/report/q3_ablation.png", width: 100%),
  caption: [*Ablations.* Left: design ablation (mean ± sd over 15 splits). Right: removing one feature from LightGBM + #fa.],
)

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, center, center, center),
    ..rules,
    table.header([Variant (one change to the full model)], [Honest QWK], [Δ], [Full wins]),
    [*Full model*], [*0.4229 ± 0.0009*], [—], [—],
    [− CatBoost ranker], [0.4226 ± 0.0014], [−0.0003], [8 / 15],
    [− LightGBM ranker], [0.4230 ± 0.0014], [+0.0000], [8 / 15],
    [− stage 2 (fixed lookup table only)], [0.4205], [−0.0024], [15 / 15],
    [group policy → global cut points], [0.4212 ± 0.0013], [−0.0018], [13 / 15],
    [EBM classifier [6] (intrinsic)], [0.4194 ± 0.0011], [−0.0035], [15 / 15],
    [TabPFN classifier [7] (black box)], [0.4207 ± 0.0010], [−0.0022], [15 / 15],
    table.hline(stroke: 0.8pt),
  ),
  caption: [*Design ablation.* "Full wins" counts the paired splits where the full model scores higher.],
)

*Observations.*
- *Stage 2 gives a small but consistent gain:* +0.0024 over the table in all 15 splits, and +0.0018 over global cut points.
- *Which ranker is used does not matter;* each one alone is within noise of the pair.
- *Only alcohol matters as a feature (Fig. 3, right):* without it QWK falls to 0.134, while removing any other feature costs ≈ 0.003 or less.

#figure(
  table(
    columns: (1fr, auto),
    align: (left, center),
    ..rules,
    table.header([Other attempts (none adopted)], [Honest QWK / result]),
    [7 engineered ratio and sum features], [±0.002],
    [KNN, splines, ordinal models, model blends, TabICL, MLP, VAE], [≤ 0.4218],
    [Bayesian-network reconstruction of the generator], [links quality almost only to #fa],
    [Per-group chemistry rules: tuned on all labels → nested in CV], [0.4263 → 0.4217],
    table.hline(stroke: 0.8pt),
  ),
  caption: [*Other experiments.* The last row shows a +0.005 selection bias, which is why every score here is honest.],
)

= *(10%) Question 4:* Model Explainability.
#prompt[How does your model explain its outcomes (intrinsic or post-hoc)? Please provide at least one case study with supporting visualizations.]

Stage 1 is *intrinsic*: "12.x% alcohol → grade 8". Stage 2 is explained *post hoc* with TreeSHAP [3], which gives exact Shapley values for the LightGBM ranker (computed on the same model refit on all training data; its test scores correlate $r = 1.000$ with the deployed ones). Inside a group, only differences in SHAP change the ranking. The CatBoost half is reported by its percentile.

#figure(
  image("../outputs/report/q4_global.png", width: 100%),
  caption: [*Global explanation.* Left: mean |SHAP| over all test wines. Right: SHAP values of the 11.x and 12.x wines that stage 2 acts on.],
)

*Global view.* Alcohol and #fa dominate because they set the group. Within groups, high pH, total SO#sub[2] and citric acid lower the score. In 12.x, pH is the strongest driver besides raw alcohol (mean |SHAP| 0.037 vs 0.041 for alcohol and ≤ 0.008 for the rest), matching its correlation in Question 1; in 11.x, citric acid and total SO#sub[2] lead (≈ 0.016).

#figure(
  image("../outputs/report/q4_case.png", width: 100%),
  caption: [*Case study:* SHAP values of two 12.x test wines.],
)

#figure(
  table(
    columns: 7,
    align: center,
    ..rules,
    table.header([id], [Alcohol], [pH], [LightGBM pct], [CatBoost pct], [Mean pct], [Grade]),
    [19990], [12.9], [3.47], [0.002], [0.006], [0.004], [8 → *7*],
    [17219], [12.3], [3.22], [0.994], [0.994], [0.994], [8],
    table.hline(stroke: 0.8pt),
  ),
  caption: [*Case-study decisions* (12.x rule: demote if mean pct ≤ 0.40).],
)

*Case study.* Both wines get grade 8 from stage 1. Wine 19990 ranks at the very bottom of 12.x and is demoted to 7. Relative to wine 17219, SHAP attributes its lower score mainly to alcohol (−0.17, close to the drop at 13%) and pH (−0.11, 3.47 vs 3.22). CatBoost, which cannot see raw alcohol, also ranks it in the bottom 1%, so the demotion does not depend on the alcohol boundary effect.

= *References*

#text(size: 8.5pt)[
  #set enum(numbering: "[1]", spacing: 0.6em)
  + P. Cortez et al. Wine Quality. _UCI Machine Learning Repository_, 2009. doi:10.24432/C56S3T.
  + Kaggle. Wine Quality Dataset. https://www.kaggle.com/datasets/yasserh/wine-quality-dataset
  + S. M. Lundberg et al. From Local Explanations to Global Understanding with Explainable AI for Trees. _Nature Machine Intelligence_ 2, 2020.
  + G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. _NeurIPS_, 2017.
  + L. Prokhorenkova et al. CatBoost: Unbiased Boosting with Categorical Features. _NeurIPS_, 2018.
  + H. Nori et al. InterpretML: A Unified Framework for Machine Learning Interpretability. _arXiv:1909.09223_, 2019.
  + N. Hollmann et al. Accurate Predictions on Small Data with a Tabular Foundation Model. _Nature_ 637, 2025.
]
