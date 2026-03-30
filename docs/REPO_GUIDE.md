# Repository Guide

This repository is organized around a simple flow:

1. Prepare a binary ImageFolder dataset.
2. Launch runs through `run_experiment.py`.
3. Let training append final and per-epoch metrics to CSV outputs.
4. Score accumulated runs with `score_risks.py`.
5. Plot summaries and heatmaps with `shortcut_audit.plotting.plot_results`.

## Root-level files and folders

- `README.md`
  - primary user guide
  - includes the recommended run, scoring, and heatmap workflow
- `run_experiment.py`
  - top-level experiment entry point
  - forwards to `shortcut_audit.experiments.run_experiment`
- `score_risks.py`
  - top-level scoring entry point
  - writes `output/risk_scores.csv` and `output/risk_summary.csv`
- `docs/`
  - documentation
- `shortcut_audit/`
  - main package
- `output/`
  - accumulated experiment outputs and plots
- `previews/`
  - optional cue preview images
- `.data_prep/`
  - data-preparation helpers such as MHIST conversion scripts
- `.torch-cache/`
  - local torchvision weight cache used by the model registry
- `.data_prep/scripts/`
  - convenience PowerShell scripts for common local experiment batches

## `docs/`

- `docs/PROJECT_DETAILS.md`
  - methodology, metrics, scoring, outputs, and caveats
- `docs/REPO_GUIDE.md`
  - this repository map

## `shortcut_audit/`

### `shortcut_audit/data/`

- `dataset_registry.py`
  - dataset registry and defaults
  - currently registers `CRC`, `MHIST`, and `DHMC`
  - stores dataset metadata such as root path, class names, input size, and normalization stats
  - supports optional runtime root overrides through the CLI

### `shortcut_audit/models/`

  - `model_registry.py`
  - model registry and model builder
  - currently supports `resnet18`, `efficientnet_b0`, `googlenet`, `densenet121`, and `convnext_tiny`
  - normalizes the final classifier head to binary output
  - manages local pretrained-weight caching under `.torch-cache/`

### `shortcut_audit/injectors/`

- `border_injector.py`
  - cue injection utilities
  - dataset wrapper plus border injector
  - builds matched and flipped cue variants reproducibly from a seed

### `shortcut_audit/training/`

- `injection_crc.py`
  - main training and evaluation pipeline
  - despite the filename, this now handles all registered binary datasets through the dataset registry
  - owns dataset loading, train/eval transforms, and dataloaders
  - applies cue injection during training and for matched/flipped test evaluation
  - trains the selected model and evaluates clean/matched/flipped checkpoints each epoch
  - writes `output/emergence_curves.csv` and `output/experiment_results.csv`
  - saves preview images and optional checkpoints
  - defines mitigation configurations used by both single runs and built-in sweeps
- `baseline_crc.py`
  - older baseline training script kept as reference

### `shortcut_audit/experiments/`

- `run_experiment.py`
  - CLI parser and experiment orchestrator
  - supports single independent runs and the built-in full sweep
  - resolves dataset/model/mitigation selections and runtime overrides
  - can isolate outputs per job with `--cluster_safe_outputs` and `--job_tag`
  - runs preview generation before training unless `--skip_preview` is used
  - exposes smoke mode for quick validation

### `shortcut_audit/scoring/`

- `risk_scorer.py`
  - computes `speed_score`, `strength_score`, and `risk_score`
  - deduplicates repeated `run_name`s by latest timestamp
  - aggregates both dataset-level and model-level summaries
  - writes scored tables and summaries

### `shortcut_audit/plotting/`

- `plot_results.py`
  - generates plots from experiment and scoring CSVs
  - includes the dataset x model risk heatmap and the speed-vs-strength decomposition chart
  - deduplicates repeated runs by latest timestamp before plotting
  - prefers `output/experiment_results.csv` and falls back to `output/results_crc_border.csv`

### `shortcut_audit/evaluation/`

- namespace placeholder for future metric-only modules

## `output/`

Primary generated files:

- `output/experiment_results.csv`
  - one final row per completed condition
- `output/emergence_curves.csv`
  - one row per epoch per run
- `output/risk_scores.csv`
  - scored per-run table
- `output/risk_summary.csv`
  - dataset-level and model-level risk summaries
- `output/plots/`
  - generated figures
- `output/jobs/`
  - optional per-job output roots created by `--cluster_safe_outputs`

You may still see the legacy file `output/results_crc_border.csv` from older runs. The scorer and plotter still understand it as a fallback.

## Practical usage flow

### 1. Prepare data

Put your binary dataset into ImageFolder layout:

```text
root/
  train/
  val/
  test/
```

If the dataset is not under the default registry path, pass `--dataset_root`.

### 2. Run one condition

Example:

```bash
python run_experiment.py --dataset CRC --model resnet18 --mitigation baseline --p_train 0.25
```

This is the recommended way to build the project incrementally.

What happens in one run:

- the CLI resolves the dataset config and model choice
- a preview image grid is optionally written
- the training engine trains on the selected mitigation and cue prevalence
- each epoch is evaluated on clean, matched, and flipped test variants
- per-epoch emergence metrics are appended to `output/emergence_curves.csv`
- final condition metrics are appended to `output/experiment_results.csv`

### 3. Repeat for other conditions

Run as many dataset/model/mitigation combinations as you want. Each run appends to the shared CSVs unless you override the paths.

For cluster or parallel jobs, prefer `--cluster_safe_outputs` so each job writes to `output/jobs/<job_tag>/` instead of contending for the same CSV files.

### 4. Score the accumulated runs

```bash
python score_risks.py
```

This creates:

- `output/risk_scores.csv`
- `output/risk_summary.csv`

### 5. Generate plots and heatmaps

```bash
python -m shortcut_audit.plotting.plot_results
```

Important outputs include:

- `output/plots/risk_heatmap_dataset_x_model.png`
- `output/plots/risk_decomposition_speed_vs_strength.png`

## Important CLI flags

Most useful flags for daily use:

- `--dataset`
- `--dataset_root`
- `--model`
- `--mitigation`
- `--p_train`
- `--seed`
- `--epochs`
- `--batch_size`
- `--max_samples_per_split`
- `--results_path`
- `--emergence_path`
- `--skip_preview`
- `--no_checkpoints`
- `--smoke`
- `--cluster_safe_outputs`
- `--job_tag`

Sweep-specific flags:

- `--full_grid`
- `--datasets`

## Legacy notes

- Several filenames still include `crc` because the project started as a CRC-only pipeline.
- The active path is the package-based workflow rooted at `run_experiment.py`, `score_risks.py`, and `shortcut_audit/`.
- `shortcut_audit/training/injection_crc.py` is still the active shared engine despite its legacy filename.
