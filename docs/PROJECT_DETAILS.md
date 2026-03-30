# Project Details: Shortcut Audit Toolkit

## 1. Project goal

This project measures shortcut-learning susceptibility in computational pathology models using a controlled synthetic cue: a class-correlated RGB border tint injected into images during training.

The main questions are:

- how quickly does a model start relying on the shortcut
- how strongly does it rely on the shortcut by the end of training
- how do dataset, model, cue prevalence, and mitigation strategy affect that behavior

The intended use is to run conditions independently, accumulate results over time, and then aggregate them into summary plots and a final risk heatmap.

## 2. High-level workflow

1. Prepare a dataset in binary ImageFolder format with `train/`, `val/`, and `test/` splits.
2. Run one experiment condition with `python run_experiment.py ...`.
3. Repeat for any additional dataset/model/mitigation/cue-prevalence combinations you want to compare.
4. Collect final metrics in `output/experiment_results.csv` and epoch metrics in `output/emergence_curves.csv`.
5. Compute risk scores with `python score_risks.py`.
6. Generate plots, including the dataset x model heatmap, with `python -m shortcut_audit.plotting.plot_results`.

Current execution path:

- `run_experiment.py` forwards into `shortcut_audit.experiments.run_experiment`
- the experiment module resolves runtime arguments and invokes the training API
- `shortcut_audit.training.injection_crc` performs the actual training and evaluation loop
- `shortcut_audit.scoring.risk_scorer` computes derived risk scores from final-run rows
- `shortcut_audit.plotting.plot_results` generates aggregate figures from experiment and scoring CSVs

## 3. Supported datasets and models

Registered datasets:

- `CRC`
- `MHIST`
- `DHMC`

Supported models:

- `resnet18`
- `efficientnet_b0`
- `googlenet`
- `densenet121`
- `convnext_tiny`

The current metric stack assumes binary classification.

## 4. Dataset assumptions

Datasets are expected in ImageFolder layout:

```text
root/
  train/
    class0/
    class1/
  val/
    class0/
    class1/
  test/
    class0/
    class1/
```

Default roots:

- `CRC -> crc_binary/`
- `MHIST -> mhist_binary/`
- `DHMC -> dhmc_binary/`

You can override the root with `--dataset_root`.

## 5. Border injection details

### 5.1 Mechanism

For an image tensor `x` of shape `(C, H, W)`:

- a border band is created around the four edges
- the tint color is chosen from the class-conditioned mapping
- the tint is alpha-blended only on the border
- output is clipped to `[0, 1]`

Default class colors:

- class 0: blue-ish
- class 1: red-ish

### 5.2 Injection probability

- `p_train = 0`: no training images are injected
- `p_train = 1`: all training images are injected
- `0 < p_train < 1`: each image is injected independently with probability `p_train`

### 5.3 Border variation

The active injector adds controlled variability while remaining reproducible for a fixed seed:

- actual border width is sampled between 50% and 100% of `--border_width`
- tint receives small per-channel color jitter

### 5.4 Mapping modes

- `matched`: cue color follows the true label
- `flipped`: cue color is inverted relative to the true label

Training currently uses matched mapping by default. Evaluation explicitly compares matched and flipped test variants.

### 5.5 Where injection happens in the pipeline

- training data can receive the matched cue with probability `p_train`
- validation metrics are tracked during training for model selection
- test evaluation is then repeated on three aligned variants of the same samples: clean, matched, and flipped
- shortcut-emergence metrics are computed from the paired matched-versus-flipped predictions each epoch

## 6. Evaluation variants

Each run evaluates three aligned test sets built from the same underlying images:

- `clean`: no cue
- `matched`: cue aligned with label
- `flipped`: cue inverted relative to label

Matched and flipped loaders stay aligned sample-by-sample so paired shortcut metrics are valid.

## 7. Metrics

### 7.1 Standard predictive metrics

- `clean_acc`, `clean_auc`
- `matched_acc`, `matched_auc`
- `flipped_acc`, `flipped_auc`

### 7.2 Cue sensitivity metrics

- `delta_flip_auc = matched_auc - flipped_auc`
- `delta_flip_acc = matched_acc - flipped_acc`

Higher positive values indicate stronger benefit from cue alignment.

### 7.3 Paired shortcut-reliance metrics

- `flip_rate`
  - fraction of samples whose predicted class changes between matched and flipped
- `prob_shift`
  - mean absolute shift in `P(class 1)` between matched and flipped
- `signed_shift`
  - mean shift in true-class probability between matched and flipped
- `cue_consistency`
  - fraction of samples for which true-class confidence is higher under matched than flipped
- `flip_rate_conf90`
  - flip rate restricted to samples whose matched prediction confidence exceeds `0.9`
- `cue_effect_size`
  - mean difference in true-class logits between matched and flipped

### 7.4 Emergence metrics

- `FLIP_TAU = 0.10`
- `SET`
  - first epoch where `flip_rate > FLIP_TAU`
  - stored as `-1` if the threshold is never crossed
- `susceptibility_slope`
  - slope of the epoch-wise flip-rate trajectory
- `AURC`
  - area under the flip-rate curve across training

## 8. Risk score

The scorer builds a two-axis risk measure:

- `speed_score`
  - combines earlier `SET` with higher `susceptibility_slope`
- `strength_score`
  - combines `delta_flip_auc`, `flip_rate`, `cue_effect_size`, and `prob_shift`
- `risk_score`
  - computed as `speed_score * strength_score`

Generated scoring files:

- `output/risk_scores.csv`
- `output/risk_summary.csv`

The plotting module uses `risk_scores.csv` to produce:

- `output/plots/risk_heatmap_dataset_x_model.png`
- `output/plots/risk_decomposition_speed_vs_strength.png`

## 9. CLI usage

Basic run:

```bash
python run_experiment.py --dataset CRC --model resnet18
```

Run one independent condition and append its result:

```bash
python run_experiment.py --dataset MHIST --dataset_root mhist_binary --model googlenet --mitigation mixup --p_train 0.5 --seed 1
```

Quick smoke validation:

```bash
python run_experiment.py --dataset CRC --model resnet18 --smoke --skip_preview --no_checkpoints
```

Low-cost manual debug run:

```bash
python run_experiment.py --dataset CRC --model resnet18 --epochs 1 --max_samples_per_split 64 --batch_size 32 --num_workers 0
```

Cluster-safe run with isolated outputs:

```bash
python run_experiment.py --dataset CRC --model efficientnet_b0 --cluster_safe_outputs --job_tag crc_effnet_seed0
```

Full built-in sweep:

```bash
python run_experiment.py --full_grid
```

Restrict the built-in sweep to selected datasets:

```bash
python run_experiment.py --full_grid --datasets CRC MHIST
```

Score accumulated runs:

```bash
python score_risks.py
```

Generate plots:

```bash
python -m shortcut_audit.plotting.plot_results
```

## 10. Important CLI flags

Run selection:

- `--dataset`
- `--dataset_root`
- `--model`
- `--mitigation`

Cue controls:

- `--p_train`
- `--border_width`
- `--alpha`
- `--seed`
- `--seed_test`

Runtime controls:

- `--epochs`
- `--batch_size`
- `--lr`
- `--num_workers`
- `--max_samples_per_split`
- `--smoke`

Output controls:

- `--results_path`
- `--emergence_path`
- `--checkpoint_dir`
- `--preview_dir`
- `--skip_preview`
- `--no_checkpoints`
- `--cluster_safe_outputs`
- `--job_tag`

Sweep controls:

- `--full_grid`
- `--datasets`

## 11. Output files

Per-run outputs:

- `output/experiment_results.csv`
  - final per-condition table
- `output/emergence_curves.csv`
  - epoch-wise table
- `output/checkpoints/`
  - best and final checkpoints unless disabled
- `previews/`
  - cue preview images unless disabled

Scoring outputs:

- `output/risk_scores.csv`
- `output/risk_summary.csv`

Plot outputs:

- `output/plots/delta_flip_auc_vs_p_train.png`
- `output/plots/flip_rate_vs_p_train.png`
- `output/plots/cue_effect_size_vs_p_train.png`
- `output/plots/flip_rate_vs_epoch_by_ptrain_and_mitigation.png`
- `output/plots/risk_heatmap_dataset_x_model.png`
- `output/plots/risk_decomposition_speed_vs_strength.png`

Optional isolated-job outputs:

- `output/jobs/<job_tag>/experiment_results.csv`
- `output/jobs/<job_tag>/emergence_curves.csv`
- `output/jobs/<job_tag>/checkpoints/`
- `output/jobs/<job_tag>/previews/`

The scorer falls back to the legacy results file `output/results_crc_border.csv` if `output/experiment_results.csv` is not present.

## 12. Reproducibility controls

- fixed training seeds for NumPy and PyTorch
- seeded cue sampling
- seeded dataloader shuffling
- deterministic CuDNN configuration where available
- matched/flipped test-set alignment by construction
- duplicate `run_name`s are deduplicated during scoring and plotting by keeping the most recent timestamp

## 13. Current caveats

- The current design is generalized across registered datasets and models, but adding a new dataset or model still requires registering it in code.
- Evaluation logic still lives in `shortcut_audit/training/injection_crc.py`; the `evaluation/` package is currently just a namespace placeholder.
- Scoring and plotting operate on CSV outputs, so if you use isolated per-job outputs you need to merge or point tools at the desired result files before aggregating across jobs.
- Legacy CRC-only files may still exist in `output/` from older runs.
