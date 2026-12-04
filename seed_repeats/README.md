# Seeds 355/356 重复实验

本目录新增两组与原 seed 354 匹配的 A/B 重复实验，不修改原研究问题、数据或超参数，也不覆盖原结果。

## 文件

- `results/three_seed_overall.csv`：三个 seed 的 FP32 完整答案、奇偶性和条件准确率。
- `results/three_seed_by_length.csv`：长度 4–16 的同口径结果。
- `results/three_seed_B_minus_A_gains.csv`：每个 seed 的 B−A 差值。
- `results/three_seed_mean_sd.csv`：三组均值和样本标准差。
- `results/three_seed_B_intermediate.csv`：B 辅助头在各中间位置的精确值与奇偶性准确率。
- `seed_355/run_manifest.json`、`seed_356/run_manifest.json`：运行环境、源提交和数据哈希。
- [`../notebooks/CSE354_seed_355_356_reproduction.ipynb`](../notebooks/CSE354_seed_355_356_reproduction.ipynb)：已运行完成的 Colab Notebook，含训练、FP32 评估、诊断和汇总输出。
- [`../docs/REPRODUCING_SEEDS_355_356.md`](../docs/REPRODUCING_SEEDS_355_356.md)：从空白 Colab GPU runtime 开始的复现说明。

## 核心结论

三个 seed 中 B 的完整答案准确率均高于 A，平均提升 6.67 个百分点（样本 SD 1.74）。B 的奇偶性优势也在三个 seed 中重复出现，平均提升 33.79 个百分点（样本 SD 4.93）。

已知预测奇偶性正确后，完整答案准确率并未显示稳定的 B 优势：B−A 分别为 −1.91、+0.86、−0.61 个百分点。A/B 的三组条件均值为 21.05% 和 20.49%，均接近五个同奇偶候选数均匀随机选择的 20% 理论 baseline。这表明奇偶性与 B 的提升高度相关，但目前不足以证明它完整解释或因果性地导致 B 的提升。

## 未提交内容

Colab Drive 中的 `cache/`、完整 `model.safetensors`、`step_head.pt` 和 GitHub Token 均未提交。Notebook 只通过 Colab Secret `GH_TOKEN` 读取凭据，不包含凭据值。模型权重继续使用仓库既有的 Release/manifest 流程管理。
