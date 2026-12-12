# 文獻調查：合成紅酒品質資料的 QWK 預測（可解釋模型）

整理日期：2026-12-05。所有 arXiv 編號都用 arXiv API 確認過標題；DOI 用 Crossref 確認過。沒有親自讀到原文的數字或說法標成（未確認）。
`pdf/` 裡有 10 篇 arXiv 原文（約 57 MB，見文末清單）。

**我們的處境（決定哪些方法有用）**：15k 列 × 11 個數值特徵、6 個有效類別（3–8）、訊號很弱（只有 alcohol 還有明顯關係）、驗證 QWK 雜訊約 0.015、模型必須可解釋、截止 2026-12-22。

---

## 0. 先講最重要的：QWK 為什麼獎勵「拉開」預測（附我們自己的驗證）

QWK 的權重是 (i−j)²，期望矩陣是兩個邊際分布的外積。把它展開（母體動差，1/N）可以得到一個**精確**等式：

```
QWK = 2·Cov(y, ŷ) / ( Var(y) + Var(ŷ) + (mean(y) − mean(ŷ))² )
```

這正是 Lin 的 concordance correlation coefficient（CCC）。分子是 Σ(y−ŷ)² 的期望，分母是「y 與 ŷ 獨立配對」時的 Σ(y−ŷ)²。

推論（我們自己的推導，不是出自單一論文）：若 ŷ = a + b·s，r = corr(s, y)：
- 平均要對齊（mean(ŷ)=mean(y)），且標準差要對齊（b·sd(s) = sd(y)）時，QWK 達到最大值 **r**。
- 最小平方迴歸（OLS）的預測會「縮向平均」：sd(ŷ) = r·sd(y)，代入得 **QWK = 2r²/(1+r²) < r**。訊號越弱，縮得越嚴重，損失越大。
- 所以弱訊號下，**把預測拉開到和標籤一樣分散**，比換模型更有效。

**在我們的資料上驗證**（seed 0 的 80/20 切分，linear regression，只用 train 的統計量；腳本沒有存進 repo）：

| 做法 | val QWK |
|---|---|
| 四捨五入（目前的 baseline） | 0.2845（用上面的 CCC 公式算出 0.28448，完全一致） |
| 理論值 2r²/(1+r²)，r = 0.3997 | 0.275 |
| 先拉開到 train 標籤的 mean/sd 再四捨五入 | **0.400** |
| 按 train 標籤分布做分位數對應（quantile mapping） | 0.354 |

→ 光是校正分散程度，linear 就從 0.28 提升到 0.40。模型本身的上限大約是 r（預測和標籤的相關係數），所以接下來的工作是：(1) 提高 r（換更好的模型），(2) 用切點（cut point）把 r 盡量完整地轉成 QWK。

| 名稱 | 出處 | 核心想法 | 對我們的意義 |
|---|---|---|---|
| Lin's CCC | Biometrics 1989, https://doi.org/10.2307/2532051 | 同時懲罰低相關和平均、尺度偏差的一致性係數 | 上面的等式；說明 QWK 會懲罰「縮向平均」 |
| Fleiss & Cohen：weighted kappa ≡ ICC | Educ. Psychol. Meas. 1973, https://doi.org/10.1177/001316447303300309 | 二次權重的 kappa 和組內相關係數（ICC）等價 | 理論背景，可在報告中引用 |

---

## 1. 表格資料 SOTA：foundation model、深度學習、GBDT

| 名稱 | 出處 | 核心想法 | 可解釋性 | 適用性 | 成本 |
|---|---|---|---|---|---|
| **TabPFN v2** | Nature 2025（Hollmann et al.）, https://doi.org/10.1038/s41586-024-08328-6 ；程式 https://github.com/PriorLabs/TabPFN | 用大量合成資料預訓練的 Transformer，一次前向傳播就完成 in-context learning，不必針對資料集訓練 | post-hoc：`tabpfn-extensions` 的 interpretability 模組（SHAP、部分相依圖） | **high**：TabArena 顯示 foundation model 在小資料上領先；但 v2 的分類版限制在 1 萬列以內（TabArena 論文），我們 12k 的訓練集要抽樣或改用新版 | `pip install tabpfn`（套件 Apache-2.0，v2 權重是 Prior Labs License = Apache-2.0 加上署名要求）；CPU 預設只允許約 1,000 列 → **要用 GPU** |
| **TabPFN-2.5** | arXiv 2511.08667, https://arxiv.org/abs/2511.08667 | 規模放大到 5 萬列、2,000 個特徵 | 同上 | high | 權重非商業授權（TABPFN-2.5 License）；GPU |
| **TabPFN-3 / 3.5** | TabPFN-3 技術報告 arXiv 2605.13986, https://arxiv.org/abs/2605.13986；TabPFN-3.5 arXiv 2609.17895, https://arxiv.org/abs/2609.17895 | 3：比 2.5 快約 20 倍，宣稱在 TabArena 上單次前向傳播就贏過調參加集成的 baseline。3.5：再進步，另有 Fast 和 "Thinking"（推論時多花計算）版本 | 同上 | **high**：目前 `pip install tabpfn` 的預設模型就是 3.5（GitHub README）。CPU 上限 5,000 列，可用 `TABPFN_ALLOW_CPU_LARGE_DATASET=true` 解除，但會很慢 | 權重**非商業**授權（tabpfn-3-license：允許研究與內部評估）。課堂 Kaggle 應該算研究用途（未確認）。保守做法是用 v2 權重，或在報告中註明授權。GPU 約 8–16 GB |
| **TabICL / TabICLv2** | v1：ICML 2025, https://arxiv.org/abs/2502.05564；v2：ICML 2026, https://arxiv.org/abs/2602.11139 | 先 column-wise、再 row-wise 的 attention 把每一列壓成固定維度的向量，再做 ICL。v2 支援**迴歸**，宣稱不需調參就贏過 RealTabPFN-2.5 | post-hoc（SHAP / 置換重要性，模型無關） | **high**：開放的替代方案，授權比較乾淨 | `pip install tabicl`（程式 BSD-3；權重授權未確認）；GPU 建議，CPU 可用 `n_jobs` |
| Mitra | NeurIPS 2025, https://arxiv.org/abs/2510.21204 | 混合多種合成 prior（SCM、各種樹）來預訓練，宣稱贏過 TabPFNv2 和 TabICL | post-hoc | med：有迴歸權重 `autogluon/mitra-regressor`，可以透過 AutoGluon 使用 | `pip install autogluon.tabular`（Apache-2.0；權重授權未確認）；GPU |
| TabDPT | arXiv 2410.18164, https://arxiv.org/abs/2410.18164 | 用**真實**資料（而非合成資料）預訓練的 ICL 模型 | post-hoc | med | `pip install tabdpt`（Apache-2.0）；GPU |
| Real-TabPFN | arXiv 2507.03971, https://arxiv.org/abs/2507.03971 | 拿真實資料對 TabPFN 做 continued pre-training | post-hoc | low：屬於上游的改進，我們不會自己重訓 | — |
| TabFM（Google）/ TabAbax / LimiX | Google blog 2026-06, https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/ ；TabAbax arXiv 2611.00562, https://arxiv.org/abs/2611.00562 ；LimiX arXiv 2509.03505, https://arxiv.org/abs/2509.03505 | 新一代的 TFM；TabAbax 自稱在 TabArena 迴歸排第 7/99（作者自報） | post-hoc | low–med：已經有 TabPFN 和 TabICL，再加這些的邊際效益小 | TabFM 是非商業授權（未確認）；GPU |
| **TabM** | ICLR 2025, https://arxiv.org/abs/2410.24210 | MLP 加上參數高效率的 BatchEnsemble 式集成（一個模型內含 k 個子模型） | post-hoc SHAP | med：TabArena 加上 post-hoc 集成後排第一；單獨使用時不如 CatBoost | `pip install tabm`（Apache-2.0）；需要 PyTorch，15k×11 用 CPU 也行 |
| **RealMLP** | NeurIPS 2024, https://arxiv.org/abs/2407.04491 | 精心調好預設值的 MLP，加上「預先調好」的 GBDT 預設參數 | post-hoc | med：TabArena 中要集成約 25 組以上設定才會超過 GBDT | `pip install pytabkit`（Apache-2.0）；CPU 可 |
| ModernNCA | ICLR 2025, https://arxiv.org/abs/2407.03257 | 現代化的 Neighborhood Component Analysis（可學習的 kNN） | 中等：可以用「最近的訓練樣本」來解釋 | low–med | TALENT 套件 https://github.com/LAMDA-Tabular/TALENT（MIT） |
| **TabArena** | NeurIPS 2025 D&B spotlight, https://arxiv.org/abs/2506.16791 | 持續維護的基準（51 個資料集，500–25 萬列）。重點：GBDT 仍然很強；DL 調參加集成後追上；**TFM 在小資料上領先**；跨模型集成最好；**holdout 驗證會誤導，應使用 CV** | — | **high**（作為方法論）：EBM(T+E) 的 Elo 1286，LightGBM(T+E) 1527，CatBoost(T+E) 1482，TabPFNv2(T+E) 1405，Linear 967（v4 附錄 Table A.1） | — |
| TabRepo | arXiv 2311.02971（AutoML 2024）, https://arxiv.org/abs/2311.02971 | 大量模型設定的評測資料庫，用來做 zero-shot 的設定組合（portfolio）與集成 | — | low：等同 AutoGluon 的預設組合 | — |
| Grinsztajn et al. | NeurIPS 2022 D&B, https://arxiv.org/abs/2207.08815 | 在中型資料（約 1 萬列）上樹模型贏 DL：DL 偏好平滑解、對**無用特徵**不夠穩健、具旋轉不變性 | — | **high**（作為論點）：我們多數特徵已經接近無用，正好是樹模型佔優勢的情境 | — |
| McElfresh et al. | NeurIPS 2023 D&B, https://arxiv.org/abs/2305.02997 | 176 個資料集：NN 和 GBDT 的差距常常很小；CatBoost 和 TabPFN 都很強 | — | med（論點） | — |
| CatBoost / LightGBM / XGBoost | CatBoost NeurIPS 2018 https://arxiv.org/abs/1706.09516 ；LightGBM docs https://lightgbm.readthedocs.io | GBDT；三者都支援 `monotone_constraints` | **TreeSHAP 精確且很快**（Lundberg et al., Nature MI 2020, https://arxiv.org/abs/1905.04610） | **high**：最穩的主力模型 | 都可以 pip 安裝，CPU 就夠（記得 `OMP_NUM_THREADS=4`） |

**小結**：主力 = GBDT（CatBoost/LightGBM）+ TFM（TabPFN 或 TabICLv2，放到 GPU 上跑）。DL 類（TabM、RealMLP）要調參加集成才會贏，以我們的期限和雜訊水準，投資報酬率偏低。

---

## 2. Ordinal regression 與 QWK 最佳化

| 名稱 | 出處 | 核心想法 | 可解釋性 | 適用性 | 成本 |
|---|---|---|---|---|---|
| **切點最佳化（OptimizedRounder）** | Kaggle 社群的常用做法（沒有單一論文）；理論上對應 Yamasaki 的 threshold labeling | 先學一個連續分數，再用 Nelder-Mead 找能讓 QWK 最大的 K−1 個切點 | 切點本身就是單調轉換，**不影響解釋** | **high**：`core/metrics.py` 的 `fit_cuts()` 已經實作了。改進方向：**在 5-fold OOF（全部 15k 列）上找切點**，不要只用 3k 列的 val，以減少過擬合；多個 seed 的結果取平均 | 零成本 |
| Optimal threshold labeling | Yamasaki, TMLR 2023, https://mlanthology.org/tmlr/2023/yamasaki2023tmlr-optimal ；平行化版本 arXiv 2405.12756, https://arxiv.org/abs/2405.12756 | 證明用似然（likelihood）做的標籤指派其實也是一種切點法，而且常常不是最佳；應該直接用經驗風險最小化來選切點（DP 演算法） | 同上 | high（理論依據） | 低 |
| **期望值解碼** | 一般的貝氏決策理論；見 Metrics Reloaded 的討論 https://arxiv.org/abs/2206.01653 | 有類別機率 p(k\|x) 時，先算 E[y\|x] = Σ k·p(k) 當作連續分數，再套切點。在平方損失下，後驗平均是最佳點估計 | 同上 | **high**：適用於任何會輸出機率的模型（GBDT multiclass、TabPFN classifier）。因為 QWK 是**整個資料集層級的比值**，無法逐列分解，所以「最大化期望 QWK」沒有逐列的封閉解（我們沒有找到專門解這個問題的論文）；實務上用「後驗平均 + 切點」就夠了 | 低 |
| 直接最大化 QWK | Vaughn & Justice, arXiv 1509.07107, https://arxiv.org/abs/1509.07107 | 分析 QWK 的結構，提出直接最大化的方法 | — | low：**作者在 arXiv 的註解中承認文中有不精確之處** | — |
| Weighted kappa loss | de la Torre et al., Pattern Recognition Letters 2018, https://doi.org/10.1016/j.patrec.2017.05.018 | 把 QWK 寫成可微分的 loss，直接用來訓練神經網路 | — | low：只適用於神經網路；QWK loss 不是 proper scoring rule，機率會失準（Kook et al. 指出） | 中，需要 PyTorch（`pip install dlordinal` 有實作） |
| CORAL | Pattern Recognition Letters 2020, https://arxiv.org/abs/1901.07884 | K−1 個共享權重的二元輸出 P(y>k)，保證排序一致（rank-consistent） | — | low–med：只用於神經網路 | `pip install coral-pytorch`（MIT） |
| CORN | Pattern Analysis and Applications 2023, https://arxiv.org/abs/2111.08851 | 用條件機率 P(y>k \| y>k−1) 鏈式訓練，限制比 CORAL 少 | — | low–med | 同上 |
| Frank & Hall 二元分解 | ECML 2001, https://doi.org/10.1007/3-540-44795-4_13 | K−1 個任意的二元分類器 P(y>k)，相加就得到期望值。**可以直接套在 GBDT 上** | 每個二元模型都可以用 TreeSHAP；E[y] 是它們的和，所以 SHAP 也可以直接相加 | med：比多類別分類更能利用順序資訊，可以和「迴歸 + 切點」比較 | 低（5 個 LightGBM） |
| Cumulative link model（ordered logit/probit） | 一致性分析：Pedregosa et al., JMLR 2017, https://arxiv.org/abs/1408.2327 | 線性潛在分數加上學習到的切點；完全可解釋 | **intrinsic**（係數就是解釋） | med：當作可解釋的 baseline；訊號弱的時候線性模型不一定輸太多 | `statsmodels` 的 `OrderedModel`；`pip install mord` |
| ONTRAM | arXiv 2010.08376, https://arxiv.org/abs/2010.08376 | 可解釋的深度 ordinal 模型（transformation model），係數可以解讀成 log-odds ratio | intrinsic（部分） | low：實作成本高 | R 為主 |
| Cumulative link 深度模型 | arXiv 1905.13392, https://arxiv.org/abs/1905.13392 | CLM 輸出層加上 QWK loss | — | low | — |
| RPS（Ranked Probability Score） | MICCAI 2023, https://arxiv.org/abs/2309.08701 | 評估 ordinal 機率預測的 proper scoring rule | — | med：可以用來檢查類別機率的品質（例如在比較 TabPFN 和 GBDT 時） | 低 |

**要點**：在我們的情況下，「連續分數 → 拉開/切點」這一步的貢獻（+0.10 以上）遠大於選擇哪一種 ordinal loss（估計 ≤ 0.01，未確認）。

---

## 3. 可解釋模型

| 名稱 | 出處 | 核心想法 | 可解釋性 | 適用性 | 成本 |
|---|---|---|---|---|---|
| **EBM（GA2M）** | GA2M：Lou et al., KDD 2013, https://www.microsoft.com/en-us/research/publication/accurate-intelligible-models-pairwise-interactions/ ；InterpretML arXiv 1909.09223, https://arxiv.org/abs/1909.09223 | 每個特徵一個 shape function，加上少量自動偵測的兩兩交互作用，用 cyclic boosting 加 bagging 訓練 | **intrinsic**：每個特徵或交互作用一張圖，`term_importances()`、`explain_global()` | **high**：TabArena 中 EBM(T+E) Elo 1286，低於 GBDT（約 1480–1530），但和預設 LightGBM 差不多（預設 EBM 1198 vs 預設 LightGBM 1197）。有 `monotone_constraints`，也有事後的 `monotonize(term)`（用 isotonic regression）；objective 有 rmse 和 `pseudo_huber`。報告最好寫的一條路 | `pip install interpret`（MIT）；CPU；`n_jobs` 預設 -2，**要改成 4** |
| NAM | NeurIPS 2021, https://arxiv.org/abs/2004.13912 | 每個特徵一個小型神經網路，輸出相加 | intrinsic | low–med：一般來說準確度不如 EBM；STATE.md 把它列為之後的加分項 | PyTorch；官方程式在 google-research |
| NBM | NeurIPS 2022, https://arxiv.org/abs/2205.14108 | 共用 basis 的 neural GAM，擴展性較好 | intrinsic | low：11 個特徵用不到它的擴展性 | 程式 https://github.com/facebookresearch/nbm-spam（授權未確認） |
| NODE-GAM | ICLR 2022, https://arxiv.org/abs/2106.01613 | 可微分的 oblivious tree 組成的 GAM／GA2M | intrinsic | low–med | `pip install nodegam`（MIT）；GPU 較佳 |
| GAMformer | arXiv 2410.04560（v2 2026-02）, https://arxiv.org/abs/2410.04560 | 用 ICL 一次產生 GAM 的 shape function（Caruana、Hutter 等人） | intrinsic | low：摘要只提到分類；沒有找到公開程式（未確認） | — |
| 「GAM 準確又可解釋嗎」 | Chang et al., KDD 2021, https://arxiv.org/abs/2006.06466 | 比較各種 GAM：準確度相近，但學到的形狀差很多；樹狀 GAM（例如 EBM）比較忠實 | — | med：報告中可以用來支持「為什麼選 EBM」 | — |
| GAM 基準 | Kruschel et al., BISE 2024, https://arxiv.org/abs/2409.14429 | 20 個資料集：新一代 GAM 和黑盒模型之間**沒有嚴格的取捨** | — | med（論點） | — |
| **TreeSHAP** | Nature MI 2020, https://arxiv.org/abs/1905.04610 | 樹模型的精確 SHAP，多項式時間 | post-hoc：beeswarm、dependence plot、交互作用 | **high**：搭配 GBDT 是標準做法 | `pip install shap`（MIT） |
| SHAP for TabPFN | Rundel et al., arXiv 2403.10923, https://arxiv.org/abs/2403.10923 ；shapiq NeurIPS 2024, https://arxiv.org/abs/2410.01649 | 利用 ICL 的特性，把特徵從 context 中移除再重新預測，就能算出精確的 Shapley 值，不必重訓 | post-hoc | **high**：**11 個特徵只有 2¹¹ = 2048 種組合，任何模型都可以算精確 Shapley**，所以 TFM 或集成模型都能完整解釋 | `pip install shapiq`（MIT）或 `tabpfn-extensions` |
| TabPFN monotone 模組 | `tabpfn-extensions`, https://github.com/PriorLabs/tabpfn-extensions | 不必重訓，讓 TabPFN 的預測在指定特徵上單調 | — | low–med | Apache-2.0 |
| xRFM | arXiv 2508.10053, https://arxiv.org/abs/2508.10053 | Recursive Feature Machine 加上樹狀切分；用 AGOP 提供特徵重要性；宣稱在 100 個迴歸資料集上最佳（作者自報） | 中等（AGOP） | low：還很新，沒有在 TabArena 上獨立驗證 | 程式未確認 |
| TalkToEBM | AAAI-24 workshop, https://arxiv.org/abs/2402.14474 | 讓 LLM 讀 EBM 的 shape function，產生摘要並找出異常 | 輔助解釋 | med：**可以幫報告寫解釋**，也可以抓出不合常識的形狀 | https://github.com/interpretml/TalkToEBM |

**集成的可解釋性**：Shapley 值對模型是線性的，所以 w₁·GBDT + w₂·EBM 的 SHAP 就等於 w₁·SHAP(GBDT) + w₂·SHAP(EBM)。最後的切點是單調轉換，不改變特徵的排序方向。這是「集成之後仍然可以解釋」的論證基礎（我們自己的推論，來自 Shapley 值的 linearity 公理）。

---

## 4. LLM 先驗（要批判地看）

核心問題：LLM 的化學知識描述的是**真實**的紅酒，但 hw3 的生成器把多數關係抹掉了（volatile acidity 的 Spearman 從 −0.40 變成 0.00；sulphates 從 0.39 變成 0.06）。**若把真實世界的先驗硬套在 hw3 上，可能反而有害。** 而且有 15k 列時，資料本身就足以估計關係；LLM 先驗主要在少樣本（few-shot）時才有價值。

| 名稱 | 出處 | 核心想法 | 可解釋性 | 適用性 | 成本 |
|---|---|---|---|---|---|
| CAAFE | NeurIPS 2023, https://arxiv.org/abs/2305.03403 | LLM 根據資料集描述反覆生成特徵工程的程式碼，用 CV 決定保留或丟掉；14 個資料集中 11 個有進步，平均 ROC AUC 從 0.798 提升到 0.822（作者自報，分類任務） | 每個新特徵都附有文字說明 | low–med：概念可以借用（請 LLM 提出比例、交互作用特徵），但訊號已經被抹掉了，預期增益接近 0 | `pip install caafe`；需要 LLM API |
| FeatLLM | ICML 2024, https://arxiv.org/abs/2404.09491 | LLM 從少量樣本歸納規則，轉成二元特徵 | 規則可讀 | **low**：針對 few-shot（4–64 列）設計 | API |
| OCTree | NeurIPS 2024, https://arxiv.org/abs/2406.08527 | LLM 提出特徵規則，再用決策樹的文字描述當回饋，反覆改進 | 規則可讀 | low–med：比 CAAFE 系統化，但成本較高 | API；https://github.com/jaehyun513/OCTree |
| LLM-Select | TMLR 2025, https://arxiv.org/abs/2407.02694 | 讓 LLM 給特徵重要性分數，用來做特徵選擇 | — | low：只有 11 個特徵，不需要選 | API |
| LLM-Lasso | arXiv 2502.10648, https://arxiv.org/abs/2502.10648 | LLM 產生每個特徵的 Lasso 懲罰權重，並有內部驗證步驟決定要多信任 LLM | intrinsic（線性） | low：11 個特徵、15k 列，懲罰權重幾乎沒有影響 | API |
| LLM Processes | NeurIPS 2024, https://arxiv.org/abs/2405.12856 | 從 LLM 引出數值預測分布，條件可以是自然語言 | — | low：15k 列放不進 prompt，而且慢 | 大量 API |
| AutoElicit | arXiv 2411.17284, https://arxiv.org/abs/2411.17284 | 用 LLM 引出線性模型的先驗分布，做貝氏推論，以減少需要的標籤數 | intrinsic（貝氏線性） | low：有 15k 列時先驗會被資料淹沒 | API |
| LLM priors → MonotonicLR | NeurIPS 2023 TRL workshop, https://arxiv.org/abs/2311.11628 | LLM 判斷連續特徵和目標的正負相關，當作 soft prior | intrinsic | low（few-shot 才有用） | — |
| Had enough of experts? | arXiv 2402.07770, https://arxiv.org/abs/2402.07770 | 用 LLM 做專家先驗引出和缺失值插補 | — | low | — |
| TabLLM | AISTATS 2023, https://arxiv.org/abs/2210.10723 | 把表格列序列化成文字，對 LLM 做 few-shot 微調 | — | **low**：針對 few-shot 分類；15k 列的成本高且沒有優勢 | GPU 微調 |
| TabuLa-8B | NeurIPS 2024, https://arxiv.org/abs/2406.12031 | 大規模表格語料微調的 Llama，用於零樣本或少樣本預測 | — | low | 大 GPU |
| Elephants Never Forget | COLM 2024, https://arxiv.org/abs/2404.06209 | LLM 逐字記住了許多熱門表格資料集；在見過的資料集上表現較好 = 過擬合 | — | **重要的警告**：Wine Quality 是 UCI 的熱門資料集，LLM 很可能看過原始資料（wine 有沒有在該論文的測試清單中未確認）。因此 LLM 的「直覺」反映的是**原始資料**的關係，而不是 hw3 的 | 套件：LLM-Tabular-Memorization-Checker |
| 單調限制（領域知識） | XGBoost docs https://xgboost.readthedocs.io/en/stable/tutorials/monotonic.html ；Kokel et al. AAAI 2020, https://ojs.aaai.org/index.php/AAAI/article/view/5873 | 在 GBDT 或 EBM 上限制某些特徵的影響方向 | 讓 shape function 符合常識，**報告比較好寫** | med：**只對 hw3 上方向仍然清楚的特徵加（目前只有 alcohol 是 +）**；對已經歸零的特徵加限制沒有意義 | 零成本（參數） |
| 原始資料論文 | Cortez et al., Decision Support Systems 2009, https://doi.org/10.1016/j.dss.2009.05.016 | 原始 Vinho Verde 資料，SVM 表現最好，並報告了特徵重要性 | — | med：報告的背景，也可以用來比較 hw3 和真實資料的特徵重要性 | — |
| 領域特徵：molecular SO₂ | AWRI 的公式說明 https://www.awri.com.au/s1886 | molecular SO₂ = free SO₂ / (1 + 10^(pH − 1.8))，抑菌效果的實際指標 | 有化學意義、好解釋 | low–med：便宜、好寫，但在 hw3 上預期增益約 0（因為生成器多半沒有保留跨特徵的化學關係，未確認） | 一行程式 |

**結論**：LLM 最實際的用途是 (a) 提出少量有化學意義的候選特徵（molecular SO₂、free/total SO₂ 比例、fixed/volatile acidity 比例、alcohol×sulphates），交給 CV 決定去留；(b) 幫忙解讀 EBM 的形狀、撰寫報告（TalkToEBM）。不建議用 LLM 做預測、做 few-shot，或在 15k 列上使用 LLM 先驗。

---

## 5. 從合成或含雜訊的資料學習，以及利用小型真實資料

我們已經知道：hw3 的 train 和 test 同分布（adversarial AUC 0.497）；original 和 hw3 明顯不同（AUC 0.819）；用 linear 合併 original 一起訓練的增益在雜訊範圍內。

| 名稱 | 出處 | 核心想法 | 可解釋性 | 適用性 | 成本 |
|---|---|---|---|---|---|
| CTGAN（說明關係為什麼會減弱） | NeurIPS 2019, https://arxiv.org/abs/1907.00503 | 條件 GAN 加上 mode-specific normalization 生成表格；這類生成器常常保留邊際分布，但弱化條件關係 p(y\|x) | — | med：報告中「資料為什麼這麼難」的論據；hw3 實際上用的是哪一種生成器未知 | — |
| Frustratingly Easy Domain Adaptation | Daumé III, ACL 2007, https://arxiv.org/abs/0907.1815 | 把特徵複製成「共用、來源專屬、目標專屬」三份，讓模型自己決定要共用多少 | 可以（仍然是同一個模型） | low–med：在 GBDT 上可以簡化成合併資料再加一個 `is_original` 指示欄位；用 linear 測試時增益在雜訊內，用 GBDT 可能有些不同（未確認） | 低 |
| Importance weighting（covariate shift） | Shimodaira, J. Stat. Plan. Inference 2000, https://doi.org/10.1016/S0378-3758(00)00115-4 | 用密度比 p_target/p_source 對來源樣本加權；密度比可以從 adversarial classifier 的輸出換算 | — | low：只有 1,143 列 original，就算加權，訊號量也遠小於 15k 列 hw3；而且問題主要出在 p(y\|x) 不同，不是 covariate shift | 低（現成的 adversarial 模型） |
| 「original 模型的預測」當作特徵（stacking） | Kaggle 常見技巧（沒有單一論文） | 在 original 上訓練模型，把它對 hw3 的預測當作一個新特徵；hw3 的模型會自己學該信任多少 | 解釋時會多一個「真實資料模型的分數」特徵，可以接受，但要說明 | low–med：如果生成器有保留部分真實關係，這個特徵可以把它濃縮起來；成本低，可以試一次 | 低 |
| TabPFN 用 original 當 context | 我們的想法 | 把 original 和 hw3 一起放進 ICL 的 context（加指示欄位） | post-hoc | low–med：和上面一樣，只是換成 TFM | GPU |
| Confident Learning | JAIR 2021, https://arxiv.org/abs/1911.00068 | 估計標籤的雜訊轉移矩陣，找出可能標錯的樣本 | — | **low**：hw3 的「雜訊」是生成器的本質，test 也一樣有雜訊；刪掉 train 中的「錯誤」樣本不會讓 test 變乾淨，反而可能讓預測分布偏掉 | `pip install cleanlab`（Apache-2.0） |
| Noisy labels survey | TNNLS 2022, https://arxiv.org/abs/2007.08199 | 整理穩健 loss、樣本篩選、正則化等方法 | — | low–med：對我們而言，最便宜的穩健做法是 Huber 或 pseudo-Huber loss（EBM 支援），以及強正則化（淺樹、大 min_child_samples） | 低 |

**結論**：外部資料最多只能當作一次低成本嘗試（stacking 特徵或 `is_original` 欄位，交給 GBDT 判斷）；不值得投入太多時間。

---

## 建議實驗順序

全部用 **5-fold（或重複 2–3 次）CV 的 OOF QWK** 來比較，不要只看單一的 80/20 切分：15k 列的 OOF 雜訊約為 val 的 1/√5，大約 0.007（估計）。切點一律在 OOF 上擬合（`fit_cuts`），而且所有實驗共用同一組 folds。

| # | 實驗 | 預期增益（估計，未驗證，除非另外註明） | 風險 | 可解釋性 |
|---|---|---|---|---|
| 1 | **對所有模型套用「拉開 + OOF 切點」**：先把 linear baseline 改成 mean/sd 對齊或 `fit_cuts` | linear 已經驗證：0.2845 → **0.400**（seed 0 val）。這是最大、也最確定的一步 | 極低 | 不受影響（單調轉換） |
| 2 | **LightGBM / CatBoost 迴歸 + 強正則化 + OOF 切點 + TreeSHAP** | 上限 ≈ corr(OOF, y)；如果非線性能把 r 從 0.40 提高到 0.43–0.46，就可能超過 B3 的 0.4364 | 低；要注意過擬合（淺樹、低學習率、early stopping） | TreeSHAP，報告的標準做法 |
| 3 | **EBM（含交互作用，objective 試 rmse 和 pseudo_huber）+ OOF 切點** | 和 #2 相差約 −0.01 到 0（TabArena 顯示調參後的 EBM 略輸 GBDT） | 低；`n_jobs=4`，並確認 outer_bags 的時間成本 | **intrinsic**；報告的主角，可以搭配 alcohol 的單調限制和 TalkToEBM |
| 4 | **TFM：TabPFN（v2 或 3.5）或 TabICLv2，在 GPU 上跑**；迴歸輸出取平均或中位數，或分類機率取 E[y]，再套切點；用 shapiq 或 exact Shapley 解釋 | 不確定，可能是單一模型最強（TFM 在小資料上領先，而且對雜訊有類似貝氏平均的效果）；+0 到 +0.02 | 中：授權（3.x 非商業）、context 大小（v2 限 1 萬列 → 抽樣或用 2.5 以上版本）、GPU 排程（gpu11 不能用） | post-hoc SHAP（11 個特徵，可以算精確 Shapley） |
| 5 | **Ordinal 版本比較**：GBDT multiclass 或 Frank & Hall 的 K−1 個二元模型 → E[y] → 切點，和迴歸版比較 | 0 到 +0.01 | 低 | TreeSHAP（二元模型的 SHAP 可以相加） |
| 6 | **集成**：#2 + #3 + #4 的 OOF 分數做加權平均（權重在 OOF 上選，最好限制為非負且總和為 1），最後再套一次切點 | +0.005 到 +0.015（TabArena：跨模型集成最好） | 中：權重和切點都在同一組 OOF 上選，會稍微高估 → 用巢狀 CV 或固定等權重 | SHAP 是線性的，可以加權相加；EBM 的部分仍然是 intrinsic |
| 7 | 少量 LLM 或化學特徵（molecular SO₂、比例特徵）加上單調限制（**只限 alcohol**） | 約 0（±0.005） | 低 | 提升報告的敘事品質 |
| 8 | 外部資料：`is_original` 欄位合併，或把「original 模型的預測」當作特徵 | 約 0（用 linear 測試已經在雜訊內） | 低，但可能浪費時間 → 只做一次 | 可以 |

建議時程：12/6–12/9 做 #1–#3（確保在 B3 之上、可以交件）；12/10–12/14 做 #4–#5；12/15–12/18 做 #6–#7；之後只寫報告，不再加新實驗。**Kaggle 每天只能交 3 次**：只交 OOF 有明顯進步（超過約 0.01）的版本，public LB 只當作參考，不要拿來挑模型。

---

## pdf/ 清單（arXiv 原文）
`tabarena.pdf`（2506.16791）、`tabiclv2.pdf`（2602.11139）、`tabpfn3.pdf`（2605.13986）、`grinsztajn_trees.pdf`（2207.08815）、`corn.pdf`（2111.08851）、`ontram_ordinal.pdf`（2010.08376）、`yamasaki_threshold_labeling.pdf`（2405.12756）、`interpretml_ebm.pdf`（1909.09223）、`caafe.pdf`（2305.03403）、`elephants_llm_memorization.pdf`（2404.06209）。
