# What Does Intermediate Supervision Teach a State-Tracking Model?

Repository for the CSE 354 course project evaluating intermediate state supervision on `Pythia-160M` in a ten-state sequential arithmetic task (`add`, `subtract`, `negate` modulo 10).

---

## 1. Original Code Base and Custom Implementation

- **Pretrained Backbone & API:** [`EleutherAI/pythia-160m`](https://huggingface.co/EleutherAI/pythia-160m/tree/50f5173d932e8e61f858120bcb800b97af589f46) (12-layer causal Transformer, hidden size 768, ~162M parameters; pinned revision `50f5173d932e8e61f858120bcb800b97af589f46`) loaded via HuggingFace `transformers`.
- **Original Code:** All dataset generators, tokenization/boundary alignment, training loops, auxiliary heads, strict FP32 evaluators, multi-seed replication, linear probes, stepwise reuse, dial-symmetry decoding, live TA demo, and plotting scripts were written by us.

## 2. Files and Core Functions

| File | Core Functions / Role |
|---|---|
| `make_debug_data.py` | `make_example`: deterministic modulo-10 trajectory generation and English rendering |
| `make_data.py` | `build`, `key`: generates deduplicated `train` (15k), `valid` (500), `test` (2.6k, 4–16 steps), `swap` (200 pairs), `unseen` (200), and `story` (200) splits in `data/` |
| `train_debug.py` | `encode`, `forward`, `train_batch`, `evaluate`: semicolon token-index alignment, final-answer vs. Layer-12 10-class auxiliary loss, FP16 training step with `GradScaler` |
| `run_experiment.py` | `fit`, `test_saved`: matched single-seed (`354`) A/B training and checkpoint evaluation |
| `evaluate_formal_fp32.py` | `main`: strict FP32 greedy full-vocabulary evaluation on `formal_run_fp16/` (`A=286/2,600`, `B=407/2,600`) |
| `run_multiseed_fp16.py` | `fit_with_seed`, `eval_fp32_all_splits`, `aggregate_seeds`: trains seeds `355` and `356`, verifies `354`, and writes 3-seed FP32 summary (`formal_run_fp16_seeds/summary_3seeds_fp32.json`) |
| `explore_frozen_probes.py` | `design`, `features`, `main`: fits frozen ridge-regression probes (Layers 0, 3, 6, 9, 12) on 4,000 fresh prompts and evaluates on 800 held-out programs |
| `explore_state_reuse.py` | `decode`, `rollout`, `main`: stepwise state reuse (`chunk=1,2,4,16`) with LM and auxiliary heads on frozen `seed-354` A/B checkpoints |
| `explore_dial_symmetry.py` | `infer_map`, `roll`, `main`: infers rotation/reflection mappings from 10 starting digits without test labels and evaluates dial-symmetry decoding |
| `conference_revision/plot_figures.py` | `main`: regenerates Figures 1–3 (`fig1_length.pdf`, `fig2_controls.pdf`, `fig3_readout.pdf`) from archived JSON/JSONL outputs |
| `demo.py` | `main`, `stepwise_aux`, `dial_symmetry_aux`: 5-minute TA live sanity check on `swap-0` and `swap-20` plus 3-seed summary |

## 3. Software Requirements

Tested on Windows with an NVIDIA RTX 5060 Laptop GPU (8 GB VRAM):

- Python `3.10.20`
- PyTorch `2.11.0+cu128` (CUDA `12.8`)
- `transformers` `5.3.0`
- `tokenizers` `0.22.2`
- `safetensors` `0.7.0`
- `huggingface_hub` `1.19.0`
- `numpy`, `matplotlib`

## 4. Data, Prompts, and Checkpoints

- **Datasets:** All generated splits live in `data/` (`train.jsonl`, `valid.jsonl`, `test.jsonl`, `swap.jsonl`, `unseen.jsonl`, `story.jsonl`).
- **Prompt Templates:** All arithmetic, unseen-paraphrase, and circular dial-story prompt templates are documented in [`prompts.txt`](prompts.txt).
- **Pretrained & Fine-Tuned Checkpoints:** Cloning the repo includes all datasets, code, archived evaluation logs/predictions, and auxiliary classifier weights (`step_head.pt`). Full model weights (17 checkpoints, 10.76 GB total; 1.67 GB for base + `formal_run_fp16` A/B) are hosted in the [`checkpoints-v1` Release](https://github.com/tt-Tim-Tang/cse354-final-project/releases/tag/checkpoints-v1) and verified against [`weights_manifest.json`](weights_manifest.json).

Run the following PowerShell script from the repository root (requires GitHub CLI `gh` authenticated with repo access) to download and SHA-256 verify the base model and `formal_run_fp16` A/B checkpoints (1.67 GB total). To download all 17 checkpoints, replace the filtered assignment with the commented full-list assignment:

```powershell
$manifest = Get-Content -Raw weights_manifest.json | ConvertFrom-Json
$weights = $manifest.files | Where-Object { $_.path -match '^(pythia-160m|formal_run_fp16)/' }
# $weights = $manifest.files  # Optional: download all 17 checkpoints (10.76 GB).
foreach ($w in $weights) {
    if ((Test-Path -LiteralPath $w.path) -and ((Get-FileHash -LiteralPath $w.path).Hash -eq $w.sha256)) { continue }
    $part = "$($w.path).download"
    gh release download $manifest.tag --repo tt-Tim-Tang/cse354-final-project --pattern $w.asset --output $part --clobber
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $($w.asset)" }
    if ((Get-FileHash -LiteralPath $part).Hash -ne $w.sha256) { throw "SHA-256 mismatch: $part" }
    Move-Item -LiteralPath $part -Destination $w.path -Force
}
```

## 5. Reproducible Commands (Run from Repository Root)

### Quick 5-Minute TA Demo & Sanity Check

```powershell
# Live FP32 inference on swap-0-a/b and swap-20-a/b + archived 3-seed summary check
python -u demo.py

# Re-score saved seed-354 checkpoints in strict FP32 (2,600 main test items)
python evaluate_formal_fp32.py

# Regenerate Figures 1-3 from archived predictions (no GPU required)
python conference_revision/plot_figures.py
```

### Full Training & Evaluation Pipeline

```powershell
# 1. Generate dataset splits (already committed in data/)
python make_data.py

# 2. Train seed-354 A & B (~3.3 min/model on RTX 5060) and run FP16 eval
python -u run_experiment.py
# Or evaluate saved formal_run_fp16 checkpoints only:
python -u run_experiment.py --evaluate-only

# 3. Replicate seeds 354-356 in strict FP32 (writes formal_run_fp16_seeds/summary_3seeds_fp32.json)
python -u run_multiseed_fp16.py

# 4. Run frozen probes, stepwise state reuse, and dial-symmetry decoding on seed-354
python explore_frozen_probes.py
python explore_state_reuse.py
python explore_dial_symmetry.py
```

## 6. Summary of Verified Results (FP32 Evaluation)

**Three-Seed Main Comparison (`formal_run_fp16_seeds/summary_3seeds_fp32.json`, mean ± sample SD across seeds `354, 355, 356`):**

| Length Band | $n$ | A Exact (%) | B Exact (%) | B Parity (%) | B Exact \| Parity (%) | B Mod 5 (%) |
|---|---:|---:|---:|---:|---:|---:|
| 4–8 (train len) | 1,000 | 10.6 ± 1.2 | 20.4 ± 1.1 | 98.7 ± 0.9 | 20.7 ± 0.9 | 20.7 ± 0.9 |
| 9–12 | 800 | 11.2 ± 1.3 | 16.4 ± 0.8 | 83.8 ± 3.9 | 19.6 ± 1.2 | 20.2 ± 0.4 |
| 13–16 | 800 | 11.3 ± 1.4 | 11.5 ± 1.3 | 60.5 ± 4.7 | 19.0 ± 1.3 | 18.8 ± 1.1 |
| **All** | **2,600** | **11.0 ± 0.3** | **16.4 ± 0.7** | **82.3 ± 3.0** | **20.0 ± 0.3** | **20.0 ± 0.2** |

**Frozen `seed-354` Inference Protocols (`state_reuse/results.json` and `state_reuse/symmetry_results.json`):**

- Model A: Whole-question `286/2,600 (11.0%)`, Stepwise `281 (10.8%)`, Dial symmetry `262 (10.1%)` (`0/200` swap pairs).
- Model B (LM head): Whole-question `407 (15.7%)`, Stepwise `506 (19.5%)`, Dial symmetry `551 (21.2%)`.
- Model B (Auxiliary head): Whole-question `432 (16.6%)`, Stepwise `725 (27.9%)`, Dial symmetry `870 (33.5%)` (`69/200` swap pairs).
- Independent Colab replication branch for reference: [`results/seeds-355-356`](https://github.com/tt-Tim-Tang/cse354-final-project/tree/results/seeds-355-356).
