# Pythia-160M 中间状态监督实验

## 最新三组 seed FP32 正式结果

原始 seed 354 的文件和结果均保留不变。新增的 seed 355、356 使用同一数据集、Pythia-160M 底模、A/B 目标、训练轮数、批大小、优化器与学习率计划；最终答案统一用 FP32 打分。运行完成的 Colab Notebook、逐长度结果和复现说明见 [seed_repeats/README.md](seed_repeats/README.md) 与 [notebooks/CSE354_seed_355_356_reproduction.ipynb](notebooks/CSE354_seed_355_356_reproduction.ipynb)。

| seed | A 完整答案 | B 完整答案 | A 奇偶性 | B 奇偶性 | A 完整答案｜奇偶性正确 | B 完整答案｜奇偶性正确 |
|---:|---:|---:|---:|---:|---:|---:|
| 354 | 11.00% | 15.65% | 50.65% | 79.04% | 21.72% | 19.81% |
| 355 | 9.88% | 17.54% | 49.88% | 84.85% | 19.81% | 20.67% |
| 356 | 10.46% | 18.15% | 48.42% | 86.46% | 21.60% | 21.00% |
| 三组均值 ± 样本 SD | 10.45% ± 0.56% | 17.12% ± 1.30% | 49.65% ± 1.13% | 83.45% ± 3.90% | 21.05% ± 1.07% | 20.49% ± 0.62% |

B 相对 A 的完整答案提升在三个 seed 中分别为 **+4.65、+7.65、+7.69 个百分点**，方向稳定；奇偶性提升分别为 **+28.38、+34.96、+38.04 个百分点**。但是，在奇偶性已经正确的样本中，A/B 的完整答案准确率都约为 20%，也接近“已知正确奇偶性后在五个数字中均匀随机选择”的 20% baseline。因此，现有证据支持“B 稳定学到了更强的奇偶性信号”，但不能证明奇偶性本身充分或因果性地解释全部完整答案提升。

### 研究局限

- 只有三个训练 seed；均值和样本标准差用于描述稳定性，不构成充分的显著性检验。
- “完整答案｜奇偶性正确”来自同一最终预测的条件切片，是描述性分析，不能单独建立因果解释。
- 理论 20% baseline 假设已知正确奇偶性后在五个合法数字中均匀随机选择；它不是另一个训练模型。
- seed 355/356 在 Colab Tesla T4 上运行，seed 354 来自原环境；代码、数据和超参数保持一致，但硬件与软件栈并非完全相同。
- 最终答案指标使用 FP32；B 的中间状态辅助头沿用原实验的 FP16 诊断协议，两者不应混为同一精度口径。
- 任务是合成的模 10 状态跟踪，结论不应直接外推到开放域推理。

## 下载项目和权重

克隆仓库即有数据、代码、全部已保存的评测结果，以及 B 的辅助分类头。17 份完整模型权重位于同一私有仓库的 [checkpoints-v1 Release](https://github.com/tt-Tim-Tang/cse354-final-project/releases/tag/checkpoints-v1)。[清单](weights_manifest.json) 列出了每个附件应该放回的路径、字节数和 SHA-256。底模及正式 A/B 合计约 1.67 GB；全部权重为 10.76 GB。

在仓库根目录运行以下 PowerShell。需要 GitHub CLI（`gh`），并用有仓库读取权限的账号执行过 `gh auth login`。默认下载所有权重并逐文件校验。只复核正式实验时，可以启用注释里的筛选行。

```powershell
$manifest = Get-Content -Raw weights_manifest.json | ConvertFrom-Json
$weights = $manifest.files
# $weights = $weights | Where-Object { $_.path -match '^(pythia-160m|formal_run_fp16)/' }
foreach ($w in $weights) {
    if ((Test-Path -LiteralPath $w.path) -and ((Get-FileHash -LiteralPath $w.path).Hash -eq $w.sha256)) { continue }
    $part = "$($w.path).download"
    gh release download $manifest.tag --repo tt-Tim-Tang/cse354-final-project --pattern $w.asset --output $part --clobber
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $($w.asset)" }
    if ((Get-FileHash -LiteralPath $part).Hash -ne $w.sha256) { throw "SHA-256 mismatch: $part" }
    Move-Item -LiteralPath $part -Destination $w.path -Force
}
```

## 队友要复核的两项结果

| 复核内容 | 结果文件 | 复现命令 |
|---|---|---|
| 正式权重的 FP32 推理，2,600 道主测试题 | [汇总](formal_run_fp16/metrics_fp32.json)、[A 逐题预测](formal_run_fp16/A/test_predictions_fp32.jsonl)、[B 逐题预测](formal_run_fp16/B/test_predictions_fp32.jsonl)。A 答对 286 道，B 答对 407 道。 | `python evaluate_formal_fp32.py` |
| 新版正式 B 的 FP16 辅助头，500 道验证题 | [逐步计数、前缀重合和错例](length_pilot_fp16/formal_B_first_step.json)。第 1–3 步精确值分别答对 390/500、196/500、141/500，第 4 步起分母随题长变化。 | `python diagnose_first_step.py` |

## 正式 A/B 实验

在本目录用 PowerShell 运行以下命令。数据已经生成，第一条用于复现数据。第二条从相同的预训练权重依次微调 A、B，并自动加载保存的模型做最终评测。

```powershell
D:\miniconda3\envs\myenv\python.exe make_data.py
D:\miniconda3\envs\myenv\python.exe -u run_experiment.py
```

正式训练包含 15,000 道 4–8 步题。每组按相同的顺序训练 3 遍，每批直接放 32 题，每遍最后一批 24 题，共 1,407 个计划更新。AdamW 峰值学习率为 2e-5，前 5% 更新线性预热，随后余弦衰减。训练使用 FP16 autocast 和 GradScaler，反向传播后先还原梯度再裁剪；评测同样使用 FP16。每遍用 500 道独立短题记录最终答案正确数，并记录实际更新数与溢出跳步数。

测试包含每种长度 200 道新题（4–16 步），以及 200 对顺序交换题（短题和长题各 100 对）。另从短测试题中取 200 道，每道分别改写成未见措辞和转盘故事。按起点和逐步运算去重，模 10 等价的加减操作使用同一去重键。改写与其测试原题有意配对，均与训练和验证题隔离。

`formal_run_fp16/metrics.json` 给出两组各长度的答对数和总数、长短题汇总、整对正确率及改写和原题的对照。`formal_run_fp16/A` 和 `formal_run_fp16/B` 各自保存模型、验证历史及 `test_predictions.jsonl`。人工分析时按题目 ID 对齐两组预测，在 `data` 相应文件里查英文题面和标签。最终答案按完整词表最高分的下一词元严格评分。旧 BF16 正式结果位于 `formal_run`。

已有正式模型时，可单独评测：

```powershell
D:\miniconda3\envs\myenv\python.exe -u run_experiment.py --evaluate-only
```

`--smoke` 使用独立的 `smoke_data` 和 `smoke_run_fp16` 验证流程，每组 25 个计划更新，测试包含 16 步长题和不足 8 题的尾批。重复训练或评测会更新对应目录的同名结果。

## 一步与两步复验

运行 `D:\miniconda3\envs\myenv\python.exe -u run_short_stage.py`。使用与原 `short_stage` 相同的数据划分，分别训练 A/B 16 遍（每组 1,008 个计划更新，接近旧实验的 1,000 步）。训练过程中记录的监控成绩来自固定的 160 条训练样本。最后重新加载各自的模型，对全部训练题、20 道留出的一步题和 120 道未见组合的两步题分别评分，写入 `short_stage_fp16/metrics.json`。

## 32 题训练调试

在本目录用 PowerShell 运行以下两条命令。训练依次执行 A 和 B，结果写入 `debug_run_fp16`，重跑会更新同名结果。

```powershell
D:\miniconda3\envs\myenv\python.exe make_debug_data.py
D:\miniconda3\envs\myenv\python.exe train_debug.py
```

两个模型从本地 `pythia-160m` 中的同一份预训练权重开始。来源为 [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m/tree/50f5173d932e8e61f858120bcb800b97af589f46)。模型用 FP16 混合精度和 GradScaler 进行全参数微调，每批 32 题，训练 640 遍，每组 640 个计划更新。

A 根据答案位置的下一词元计算损失。B 另用一个共享的十分类线性层读取最后一层在中间操作分号处的隐藏向量。先在每题内对中间步骤损失取平均，再在批次中取平均，与最终答案损失等权相加。两组均在整个词表中选取得分最高的下一词元作为答案。

- `debug32.jsonl` 包含 32 道训练题及每步真值，前两题是顺序交换对。
- `debug_run_fp16/alignment.json` 记录每个打分位置、截至此处的题面和对应真值。
- `debug_run_fp16/A`、`debug_run_fp16/B` 保存微调后的模型。各自的 `history.json` 记录训练题准确数，`predictions.json` 保存逐题输出。B 的中间分类器单独保存在 `step_head.pt`。

这些分数衡量模型对同一批 32 道训练题的拟合程度。长度泛化需要独立的测试题。
