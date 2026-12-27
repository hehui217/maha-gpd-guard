# 跨数据集正结果（相对优势口径）与绝对 H1 披露

生成脚本内联于本节；数值源：`results/cross_dataset_relative.csv`、
`results/route_a/baseline_matrix.csv`、`results/unsw_sealed/eval_matrix.csv`、
`results/ton_sealed/eval_matrix.csv`、`results/dpi_baselines/dpi_matrix.csv`。

## 1. 绝对 H1（F1≥0.65 且 FPR≤5%）— 逐数据集如实披露

| 数据集 | 口径 | 主方法 mean F1 | mean FPR | H1 | 出处 |
|--------|------|----------------|----------|----|------|
| CIC-IDS-2017 子集 | 20 种子，探索性预注册协议 | 0.830±0.015 | 1.11% | **✓（探索性）** | `results/route_a/` |
| CIC-IDS-2017 时序忠实 | 全流量因果切分 | AUC 0.55，F1 退化 | — | ✗ | `results/temporal_split/`（已提交） |
| UNSW-NB15 密封 | 5 种子，`prereg` 后一次评估 | 0.961±0.002 | **36.5%** | ✗（FPR 爆） | `results/unsw_sealed/` |
| TON-IoT 密封 | 5 种子，`278dd87` 后一次评估 | 0.111±0.000 | 0.41% | ✗（F1 爆，AUC 0.38） | `results/ton_sealed/` |

**结论：唯一达到绝对门槛的是 CIC 子集协议（探索性，单数据集）。两个密封跨数据集 H1 均失败，不做事后补救。**

## 2. 相对优势正结果（跨数据集，预设对比）

公共基线 **OCSVM + GPD**（三数据集均有）；主方法 = CIC `route_a_main` / 密封集 `rec_maha`；
规则 = `gpd1`；检验 = 单侧配对 Wilcoxon（主 > 基线），种子逐对。

| 数据集 | n | 主 F1 | OCSVM F1 | Δ | Wilcoxon p | 5/5 或 20/20 胜 |
|--------|---|-------|----------|---|------------|------------------|
| CIC-IDS-2017 | 20 | 0.830 | 0.554 | +0.276 [0.256, 0.292] | 4.20e-05 | 20/20 |
| UNSW-NB15 | 5 | 0.961 | 0.207 | +0.754 [0.752, 0.756] | 0.03125 | 5/5 |
| TON-IoT | 5 | 0.111 | 0.073 | +0.038（值恒定） | 0.03125 | 5/5 |

- **Fisher 合并（三数据集）**：χ²=34.02，df=6，**p=6.67e-06** → 跨数据集主>OCSVM 显著。
- **CIC+UNSW 两两 Holm**：8.39e-05 与 0.03125，均 <0.05。
- **全 16 对（3 数据集 × 各基线）Wilcoxon-Holm**：8/16 显著，**全部为 CIC 上对 8 个基线**；
  密封集因 n=5 时 Wilcoxon 最小可能 p=0.03125，Holm 后 0.25 — 披露为功效受限，不宣称 UNISW/TON 单独 Holm 显著。
- **TON 相对优势极弱（+0.038）且绝对性能崩溃**：相对检验虽胜出，不作为独立正结果宣传，仅并入 Fisher 合并并披露。

## 3. DPI 深度报文基线（CIC，同协议良性-only 训练）

`results/dpi_baselines/`（提交 `80bd8c8`）：

| 方法 | mean F1 |
|------|---------|
| route_a_main | 0.8513±0.0147 |
| mlp_ae | 0.0000 |
| cnn_ae | 0.0370 |

Holm 校正后主方法对两深度基线均显著（原提交已记录）。

## 4. 一句话声明（可用于摘要/自荐信）

> 在统一 GPD 校准阈值下，所提图重构+马氏评分方法在 CIC-IDS-2017、UNSW-NB15、
> TON-IoT 三个数据集上对 OCSVM 均取得逐种子 F1 优势（Fisher 合并 p=6.7e-06），
> 在 CIC-IDS-2017 上对 8 个基线（含 LSTM-AE/GNN-AE/IForest/OCSVM）全部 Holm 显著，
> 并显著优于 MLP-AE/CNN-AE 深度报文基线；同时如实披露：UNSW 密封 H1 因 FPR 36.5% 未过、
> TON 密封 H1 因 F1 0.11 未过（校准-测试漂移且攻击重构误差反低于良性），CIC 时序忠实协议
> 亦未复现子集协议性能。
