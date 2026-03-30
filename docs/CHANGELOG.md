# Changelog

All notable codebase changes should be recorded here.

## 2026-03-14 (Per-Image Border Variation)

### Summary
Updated the active border cue injector so injected images keep the same shortcut semantics while varying border width and tint on a per-image basis.

### Files Changed
- `shortcut_audit/injectors/border_injector.py`
- `README.md`
- `docs/CHANGELOG.md`

### What Changed
- Updated `BorderInjector` so the configured border width `b` is now treated as the maximum width.
- Added per-image border-width sampling in the range `[50%, 100%]` of the configured width, using the injector's seeded RNG.
- Added small per-image additive RGB jitter around the base class tint for both `color0` and `color1`, clipped to `[0, 1]`.
- Documented the new variation behavior in the README.

### Why
- Preserve the original border-cue experiment while making the cue less perfectly uniform from sample to sample.

### Assumptions / Caveats
- Train/validation/test split behavior, cue probability logic, matched/flipped mapping, alpha blending, and metric computation are unchanged.
- The only supporting code changes beyond the size/color variation itself were two optional `BorderInjector` parameters to make the variation explicit:
  - `min_fraction=0.5`
  - `color_jitter=0.08`
- Existing callers do not need to change because those parameters have defaults.

## Update Rules
- Add a new dated section at the top for every meaningful change.
- Keep entries concise and implementation-focused.
- Include:
  - files changed
  - what changed
  - why it changed
  - assumptions or caveats
- Date format: `YYYY-MM-DD`.

## 2026-03-08 (Shortcut-Emergence Summary Metrics)

### Summary
Implemented formal shortcut-emergence summary metrics (SET, susceptibility slope, AURC) derived from per-epoch `flip_rate`.

### Files Changed
- `shortcut_audit/training/injection_crc.py`

### What Changed
- Added final-results CSV columns:
  - `SET`
  - `susceptibility_slope`
  - `AURC`
- In `train_one_condition(...)`:
  - started tracking epoch index history (`epoch_history`)
  - started tracking per-epoch reliance history (`flip_rate_history`)
  - computed and stored summary metrics before final CSV write:
    - `SET`: first epoch where `flip_rate > FLIP_TAU`, else `-1`
    - `susceptibility_slope`: slope from linear fit of `flip_rate` vs epoch (`np.polyfit(..., deg=1)[0]`)
    - `AURC`: trapezoidal area under reliance curve (`np.trapezoid(flip_rate_history, epoch_history)`)

### Why
- Convert epoch-level reliance measurements into compact run-level indicators for emergence timing, trend strength, and cumulative reliance.

### Assumptions / Caveats
- If fewer than 2 epochs are available, `susceptibility_slope` and `AURC` are set to `0.0`.
- `SET` is threshold-based using strict `>` against `FLIP_TAU` (consistent with existing emergence logic).
- Existing metric computation and model training behavior are unchanged.

## 2026-03-08 (Mitigation Strategies)

### Summary
Added optional mitigation strategies to the training pipeline (data augmentation, configurable weight decay, label smoothing, mixup) with baseline-preserving defaults.

### Files Changed
- `shortcut_audit/training/injection_crc.py`

### What Changed
- Added mitigation metadata fields to both CSV schemas:
  - `use_random_resized_crop`
  - `use_color_jitter`
  - `weight_decay`
  - `label_smoothing`
  - `mixup_alpha`
  - `mixup_enabled`
- Added training transform builder:
  - `build_train_x_only_tf(...)` supports optional `RandomResizedCrop` and `ColorJitter`.
- Added mixup helper:
  - `mixup_batch(x, y, alpha)` for paired-label interpolation.
- Updated loader wiring:
  - `make_loaders_border(...)` accepts optional `train_x_only_tf`.
- Updated `train_one_condition(...)` parameters:
  - `use_random_resized_crop=False`
  - `use_color_jitter=False`
  - `weight_decay=0.01`
  - `label_smoothing=0.0`
  - `mixup_alpha=0.0`
- Updated optimizer/loss training path:
  - `AdamW(..., weight_decay=weight_decay)`
  - `CrossEntropyLoss(label_smoothing=label_smoothing)`
  - mixup loss path when `mixup_alpha > 0`.
- Logged all mitigation settings in `experiment_meta`, so both per-epoch and final rows capture active strategy settings.

### Why
- Enable controlled comparison of shortcut emergence under mitigation interventions while retaining the same core training/evaluation pipeline.

### Assumptions / Caveats
- Defaults preserve existing behavior:
  - no train-time augmentation
  - no label smoothing
  - no mixup
  - AdamW default-equivalent `weight_decay=0.01`
- Validation/test transforms remain unchanged.

## 2026-03-08 (Mitigation Sweep Runner)

### Summary
Extended the experiment runner to sweep across `p_train` values and named mitigation strategies automatically.

### Files Changed
- `shortcut_audit/training/injection_crc.py`

### What Changed
- Added `mitigation` to both CSV schemas (`EMERGENCE_FIELDS`, `RESULT_FIELDS`).
- Added `mitigation` parameter to `train_one_condition(...)` with default `"baseline"`.
- Included mitigation label in:
  - experiment config printout
  - `run_name`
  - `experiment_meta`
- Added `get_mitigation_configs()` with strategies:
  - `baseline`
  - `augmentation`
  - `label_smoothing`
  - `mixup`
  - `strong_weight_decay`
- Replaced the single-loop main runner with nested sweep:
  - `for mitigation in mitigation_configs`
  - `for p_train in [0.0, 0.05, 0.1, 0.25, 0.5, 0.8, 1.0]`
  - each condition calls `train_one_condition(...)` and writes CSV rows.

### Why
- Enable direct comparison of shortcut emergence behavior across mitigation methods without manual loop edits.

### Assumptions / Caveats
- Strategy defaults used in sweep:
  - `augmentation`: `RandomResizedCrop + ColorJitter`
  - `label_smoothing`: `label_smoothing=0.1`
  - `mixup`: `mixup_alpha=0.2`
  - `strong_weight_decay`: `weight_decay=0.05`
- Existing training/evaluation pipeline behavior remains intact for baseline.

## 2026-03-08 (Robustness Checks: Seeds, Border Widths, Architectures)

### Summary
Extended experiment support to sweep over multiple random seeds, border widths, and model architectures.

### Files Changed
- `shortcut_audit/training/injection_crc.py`

### What Changed
- Added configurable model architecture to `train_one_condition(...)`:
  - `model_name="resnet18"` (default)
- Updated model factory:
  - `build_model(device, model_name)` now supports:
    - `resnet18`
    - `efficientnet_b0`
- Updated metadata/logging:
  - `model_name` in `experiment_meta` now reflects the selected architecture.
  - `run_name` now includes mitigation + model + other condition identifiers.
- Updated checkpoint naming to avoid collisions across sweeps:
  - `best_crc_<run_id>.pt`
  - `final_crc_<run_id>.pt`
- Expanded main sweep dimensions:
  - seeds: `[0, 1, 2]`
  - border widths: `[8, 16, 32]`
  - models: `["resnet18", "efficientnet_b0"]`
  - existing mitigation and `p_train` sweeps remain active.

### Why
- Enable robustness analyses of shortcut emergence under randomness, cue thickness, and architecture choice.

### Assumptions / Caveats
- `seed_test` is tied to training seed in sweep mode (`seed_test=seed`) for consistent per-seed condition control.
- Default behavior for direct function calls remains unchanged (`model_name="resnet18"`, `seed=0`, `b=16` unless overridden).

## 2026-03-08

### Summary
Implemented clean experiment metadata logging and dataset-count logging for shortcut-emergence experiments.

### Files Changed
- `shortcut_audit/training/injection_crc.py`

### What Changed
- Expanded CSV schemas:
  - `EMERGENCE_FIELDS` now includes experiment metadata + dataset counts.
  - `RESULT_FIELDS` now includes experiment metadata + dataset counts.
- Added dataset counting helpers:
  - `_resolve_non_tum_indices(class_to_idx)`
  - `_count_split(split_dir)`
  - `get_dataset_counts(data_root)`
- Added `experiment_meta` dictionary in `train_one_condition(...)` with:
  - `timestamp`, `dataset_name`, `model_name`, `run_name`
  - `p_train`, `border_width`, `alpha`, `mapping_train`
  - `seed_train`, `seed_test`, `lr`, `batch_size`, `epochs`
  - dataset counts (`n_*`, class counts per split)
- Merged metadata into:
  - each epoch row written to `output/emergence_curves.csv`
  - final row written to `output/results_crc_border.csv`
- Added optional `mapping_train` parameter to `train_one_condition(...)` (default remains `"matched"`), preserving prior behavior.

### Why
- Ensure each metric row is self-describing and reproducible across runs.
- Align logged outputs with project deliverables for experiment traceability.

### Assumptions / Caveats
- Non/tumor class identification uses class-name matching (`"non"` and `"tum"`), with fallback to indices `0` and `1`.
- Existing CSV files with old headers are not auto-migrated; new schema applies when creating new files.
- Model architecture, optimization logic, and evaluation metrics were intentionally unchanged.
