# 在 Google Colab 复现 seeds 355/356

## 复现范围

Notebook 在不修改原研究问题、数据和超参数的前提下，依次训练 seed 355 与 356 的 A/B 模型，执行原 FP16 评估、FP32 最终答案评估、B 中间状态诊断，并与仓库中 seed 354 的正式结果合并。

## 运行前准备

1. 在 Colab 选择 `Runtime > Change runtime type > T4 GPU`（或兼容 CUDA 12.8 的 NVIDIA GPU）。
2. 将 [`notebooks/CSE354_seed_355_356_reproduction.ipynb`](../notebooks/CSE354_seed_355_356_reproduction.ipynb) 上传到 Colab。
3. 在 Colab 左侧 `Secrets` 新建 `GH_TOKEN`，值为只需读取该私有仓库与 Release 的 GitHub Token，并允许该 Notebook 访问。不要把 Token 写进代码单元或输出。
4. 从头顺序运行全部单元。Google Drive 首次挂载时需要授权。

## 持久化目录

所有运行产物先写入：

```text
MyDrive/cse354_seed_repeats/
├── environment_and_data_manifest.json
├── cache/
├── seed_355/
├── seed_356/
└── three_seed_comparison/
```

每个阶段完成后会写 marker；断线后重跑会跳过已经完成且文件存在的阶段。Drive 中保留完整 checkpoint，GitHub 只提交轻量汇总、Notebook 和复现元数据。

## 已验证环境

- Google Colab / Tesla T4（14.6 GB）
- Python 3.13.16
- PyTorch 2.11.0+cu128
- CUDA runtime 12.8
- 源提交 `607c756f35ceafc48e91987e13b27221242fc7f7`

Notebook 会移除 Colab 预装但与固定 Transformers 版本冲突的 `peft`、`trl`、`torchvision`、`torchaudio` 和 `librosa`，随后执行 GPT-NeoX 具体类的 import smoke test。看到 `Concrete GPT-NeoX import smoke test passed` 后再开始训练。

## 结果口径

- `three_seed_overall.csv` 和 `three_seed_by_length.csv`：最终答案基于 FP32 预测。
- `exact_accuracy`：预测数字与标签完全一致。
- `parity_accuracy`：预测数字与标签奇偶性一致。
- `exact_given_parity`：仅在奇偶性正确的样本中计算完整答案准确率。
- `three_seed_B_intermediate.csv`：沿用原实验的 FP16 辅助头诊断协议。

如果重新运行产生不同结果，先核对 Notebook 的数据 SHA-256、源提交、seed、GPU 与依赖版本；不要直接覆盖已提交的 seed 354 结果。
