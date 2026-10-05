#import "@preview/kunskap:0.1.0": *

// ---- Fill these in ----
#let student-name = "司徒立中 Li-Zhong Szu-Tu"
#let student-id = "315551056"
#let repo-url = "https://github.com/Sytwu/NYCU-BigData-2026/tree/main/Assignment1"

// Red marker for everything still to be written; grep "todo" before submitting.
#let todo(body) = text(fill: red)[*TODO:* #body]
// Stand-in for a chart; replace each call with image("figures/<name>.png", width: 100%).
#let placeholder(name, height: 9em) = rect(
  width: 100%,
  height: height,
  stroke: (dash: "dashed", paint: red),
  align(center + horizon, text(size: 8pt, fill: red)[#name]),
)

#set math.mat(delim: "[")
#set math.vec(delim: "[")

#show: kunskap.with(
  title: "Assignment 1: Analysis of SVD for Fine-Tuning LLMs",
  author: student-name + " (" + student-id + ")",
  header: "NYCU Big Data Analytics, Fall 2026",
  paper-size: "a4",
)

#v(-5em)

*GitHub repository:* #link(repo-url)

#v(-0.5em)

= *Setup*

#v(-0.3em)
We fine-tune *Llama-3.2-1B* on 25,000 samples of *MetaMathQA* [3] for one epoch (learning rate $2 times 10^(-5)$, FP16) with the *PiSSA* [1] adapter, and report *accuracy* on 1,000 test samples each of *GSM8K* [4] and *MATH* [5]. For every target projection $W$ (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), PiSSA takes the SVD $W = U S V^top$, picks $r$ singular triplets, and trains only

$ A = U_r sqrt(S_r), quad B = sqrt(S_r) V_r^top, quad W_"res" = W - A B "(frozen)". $

#v(-1em)

= *Question 1: Accuracy vs. Target Rank*

#v(-0.3em)
*(a, b)* Accuracy of the original model and of the models fine-tuned with the top-$r$ singular values (`component = "default"`), $r in {16, 64, 256}$.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: center,
    table.header(
      [*Accuracy*],
      [*Original LLM*],
      [*Fine-Tuned \ (Rank = 16)*],
      [*Fine-Tuned \ (Rank = 64)*],
      [*Fine-Tuned \ (Rank = 256)*],
    ),
    [GSM8K], [3.5%], [15.8%], [20.5%], [*27.1%*],
    [MATH], [0.1%], [3.8%], [4.9%], [*5.5%*],
  ),
  caption: [*Accuracy of the original and fine-tuned Llama-3.2-1B* on GSM8K and MATH.],
)

*(c) Observations and explanations.*
- *Fine-tuning helps, and more rank helps more.* Accuracy rises monotonically with rank on both datasets, and the final training loss falls with it (0.455, 0.414, 0.375). A larger $r$ makes more of each weight's spectrum trainable (11.3M, 45.1M, 180.4M parameters), so in the same single epoch the model can move further from the pre-trained weights.
- *GSM8K gains far more than MATH.* GSM8K is grade-school arithmetic, close to much of MetaMathQA, while MATH is harder and needs exact symbolic answers. Part of the gap is answer format: 956 of the original model's 1,000 MATH outputs contain no extractable final answer, and 446 still do not at $r = 256$ within the 256 generated tokens.

#v(-1em)

= *Question 2: Training Time vs. Target Rank*

#v(-0.3em)
*(a)* Training time of the three runs from Question 1, measured between the tagged start and end of training on Kaggle's 2 #sym.times Tesla T4.

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr),
    align: center,
    table.header([], [*Fine-Tuned \ (Rank = 16)*], [*Fine-Tuned \ (Rank = 64)*], [*Fine-Tuned \ (Rank = 256)*]),
    [Training Time (min.)], [63.1], [67.8], [91.7],
  ),
  caption: [*Training time* for each target rank.],
)

*(b) Observations and explanations.*
- *Time grows much more slowly than the parameter count, and not linearly.* From $r = 16$ to $256$ the trainable parameters grow 16 #sym.times but the time only 1.45 #sym.times. Going from 16 to 64 adds 4.7 min (+7%), while going from 64 to 256 adds 23.9 min (+35%).
- *Why.* Every step runs the forward and backward pass through the whole frozen network, a rank-independent cost that dominates at small $r$. The adapter path costs $O(r (d_"in" + d_"out"))$ per projection against $O(d_"in" d_"out")$ for the frozen weight: negligible at $r = 16$, but not at $r = 256$, half of the full rank of the $512 times 2048$ `k_proj` and `v_proj`. The one-off SVD initialization (about 2.4 min for every rank) is not included above.

#v(-1em)

= *Question 3: Which Singular Values to Fine-Tune*

#v(-0.3em)
*(a)* With the target rank fixed to 16, we fine-tune four ranges of the singular-value spectrum (descending order, $n$ values): *Top*, the 16 largest (`default`); *25%* and *50%*, 16 consecutive values starting at index $floor(n\/4)$ (`p25`) and $floor(n\/2)$ (`p50`); and *Bottom*, the 16 smallest (`bottom`).

#figure(
  image("figures/q3_components.png", width: 42%),
  caption: [*Accuracy when fine-tuning different ranges of singular values* (rank 16).],
)

*(b) Observations and explanations.*
- *The top singular values are the best choice.* Top is the most accurate on both datasets and also fits the training data best (final training loss 0.455, against 0.495, 0.496 and 0.506).
- *Below the top, the position hardly matters.* The other three ranges lie within 1.3 points on GSM8K and 0.9 on MATH, about one standard error with 1,000 test samples and a single seed, so we cannot rank them reliably.
- *Why.* The principal components carry most of the energy of $W$ (Question 4), so PiSSA [1] argues that training them moves the model along its most important directions from the first step. Further down the spectrum $sigma_i$ is small, so $A$ and $B$ start small and receive smaller gradients, closer to a near-zero LoRA-style [2] initialization.

#v(-1em)

= *Question 4: Singular-Value Spectrum of `q_proj`*

#v(-0.3em)
*(a)* Without any fine-tuning, we take the full SVD of the query-projection weight of layers 0, 7 and 15 of the original Llama-3.2-1B and compute the cumulative energy retained by the top-$r$ singular values, $E(r) = sum_(i=1)^r sigma_i^2 \/ sum_(i=1)^n sigma_i^2 times 100%$. *(b)* Minimum rank $r$ such that $E(r) >= 50%$:

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr),
    align: center,
    table.header([], [*Layer 0*], [*Layer 7*], [*Layer 15*]),
    [Minimum target rank for `q_proj`], [62], [120], [84],
  ),
  caption: [*Minimum target rank retaining at least 50% cumulative energy.*],
)

#figure(
  grid(
    columns: (23%, 23%, 23%),
    align: center,
    column-gutter: 8pt,
    row-gutter: 6pt,
    image("figures/q4_sv_layer0.png", width: 100%),
    image("figures/q4_sv_layer7.png", width: 100%),
    image("figures/q4_sv_layer15.png", width: 100%),

    image("figures/q4_energy_layer0.png", width: 100%),
    image("figures/q4_energy_layer7.png", width: 100%),
    image("figures/q4_energy_layer15.png", width: 100%),
  ),
  caption: [*(c) Spectrum of `q_proj`* in layers 0, 7 and 15 (left to right), first 200 singular values. Top: singular-value magnitude. Bottom: cumulative energy in %.],
)

*(d) Observations.* Each `q_proj` weight has $n = 2048$ singular values.
- *Heavy-tailed, not sharply low-rank.* A few dominant singular values are followed by a long, slowly decaying tail: the first 200 values (under 10% of the directions) hold only 71.2%, 63.5% and 68.8% of the energy in layers 0, 7 and 15.
- *Not monotonic in depth.* Layer 0 is the most concentrated ($sigma_1 = 31.4$, more than twice the second value, about 17% of the energy alone). Layer 7 has the flattest spectrum ($sigma_1 = 10.3$) and needs about twice the rank of layer 0, with layer 15 in between ($sigma_1 = 12.9$).
- *Implication.* Reaching 50% of the energy takes rank 62 to 120, so a rank-16 adapter captures far less than half of the energy of `q_proj`.

#v(-1em)

= *Reference*

#v(-0.3em)
#text(size: 8pt)[
  #set enum(numbering: "[1]", spacing: 0.6em)
  + F. Meng et al. PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models. _NeurIPS_, 2024.
  + E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. _arXiv:2106.09685_, 2021.
  + L. Yu et al. MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models. _ICLR_, 2024.
  + K. Cobbe et al. Training Verifiers to Solve Math Word Problems. _arXiv:2110.14168_, 2021.
  + D. Hendrycks et al. Measuring Mathematical Problem Solving with the MATH Dataset. _arXiv:2103.03874_, 2021.
]
