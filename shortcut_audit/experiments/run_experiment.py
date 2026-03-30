import argparse
import os
from pathlib import Path

from shortcut_audit.data.dataset_registry import DATASET_REGISTRY
from shortcut_audit.models.model_registry import SUPPORTED_MODELS


def parse_args():
    dataset_choices = list(DATASET_REGISTRY.keys())
    parser = argparse.ArgumentParser(
        description="Run shortcut-audit experiments for computational pathology."
    )
    parser.add_argument("--dataset", default="CRC", choices=dataset_choices, help="Dataset key.")
    parser.add_argument(
        "--dataset_root",
        default=None,
        help="Optional ImageFolder dataset root override. Expected splits: train/ val/ test/.",
    )
    parser.add_argument("--model", default="resnet18", choices=SUPPORTED_MODELS, help="Model name.")
    parser.add_argument("--mitigation", default="baseline", help="Mitigation strategy key.")
    parser.add_argument("--p_train", type=float, default=0.25, help="Training cue injection probability.")
    parser.add_argument("--border_width", type=int, default=16, help="Injected border width in pixels.")
    parser.add_argument("--alpha", type=float, default=0.25, help="Injection blend strength.")
    parser.add_argument("--seed", type=int, default=0, help="Training seed.")
    parser.add_argument("--seed_test", type=int, default=None, help="Test-set injection seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--num_workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument(
        "--max_samples_per_split",
        type=int,
        default=None,
        help="Optional cap per split for faster debugging while keeping class balance.",
    )
    parser.add_argument(
        "--results_path",
        default="output/experiment_results.csv",
        help="CSV path for final per-run condition summaries.",
    )
    parser.add_argument(
        "--emergence_path",
        default="output/emergence_curves.csv",
        help="CSV path for per-epoch shortcut metrics.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        default="output/checkpoints",
        help="Directory for best/final checkpoints.",
    )
    parser.add_argument(
        "--preview_dir",
        default="previews",
        help="Directory for border preview images.",
    )
    parser.add_argument(
        "--no_checkpoints",
        action="store_true",
        help="Disable writing best/final checkpoint files.",
    )
    parser.add_argument(
        "--cluster_safe_outputs",
        action="store_true",
        help="Write outputs into a per-job subdirectory to avoid concurrent CSV appends.",
    )
    parser.add_argument(
        "--job_tag",
        default=None,
        help="Optional tag used with --cluster_safe_outputs. Defaults to SLURM_JOB_ID or a local tag.",
    )
    parser.add_argument(
        "--full_grid",
        action="store_true",
        help="Run the original full experiment grid (mitigations x models x widths x seeds x p_train).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        choices=dataset_choices,
        help="Dataset keys to include with --full_grid. Defaults to all registered datasets.",
    )
    parser.add_argument(
        "--skip_preview",
        action="store_true",
        help="Skip writing border preview images.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick validation pass with 2 epochs and at most 500 images per split.",
    )
    return parser.parse_args()


def _smoke_overrides(enabled: bool):
    if not enabled:
        return {}
    return {
        "epochs": 2,
        "max_samples_per_split": 500,
        "save_checkpoints": False,
    }


def _get_training_api():
    from shortcut_audit.training.injection_crc import (
        get_mitigation_configs,
        save_border_preview,
        train_one_condition,
    )

    return get_mitigation_configs, save_border_preview, train_one_condition


def _shared_runtime_kwargs(args):
    kwargs = {
        "dataset_root": args.dataset_root,
        "results_path": args.results_path,
        "emergence_path": args.emergence_path,
        "checkpoint_dir": args.checkpoint_dir,
        "save_checkpoints": not args.no_checkpoints,
    }
    optional = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_workers": args.num_workers,
        "max_samples_per_split": args.max_samples_per_split,
    }
    for key, value in optional.items():
        if value is not None:
            kwargs[key] = value
    return kwargs


def _derive_job_tag(explicit_tag: str | None) -> str:
    if explicit_tag:
        return explicit_tag

    for env_name in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        env_value = os.environ.get(env_name)
        if env_value:
            return f"job_{env_value}"

    return "job_local"


def _isolate_output_paths(args):
    if not args.cluster_safe_outputs:
        return args

    base_dir = Path("output") / "jobs" / _derive_job_tag(args.job_tag)
    args.results_path = str(base_dir / "experiment_results.csv")
    args.emergence_path = str(base_dir / "emergence_curves.csv")
    args.checkpoint_dir = str(base_dir / "checkpoints")
    args.preview_dir = str(base_dir / "previews")
    return args


def run_full_grid(args):
    get_mitigation_configs, _, train_one_condition = _get_training_api()
    p_train_values = [0.0, 0.05, 0.1, 0.25, 0.5, 0.8, 1.0]
    seed_values = [0, 1, 2]
    border_width_values = [8, 16, 32]
    dataset_names = args.datasets or list(DATASET_REGISTRY.keys())
    model_values = SUPPORTED_MODELS
    mitigation_configs = get_mitigation_configs()
    smoke_kwargs = _smoke_overrides(args.smoke)
    shared_kwargs = _shared_runtime_kwargs(args)
    runtime_kwargs = {**shared_kwargs, **smoke_kwargs}

    results = []
    for dataset_name in dataset_names:
        for mitigation_name, mitigation_kwargs in mitigation_configs.items():
            for model_name in model_values:
                for border_width in border_width_values:
                    for seed in seed_values:
                        for p_train in p_train_values:
                            results.append(
                                train_one_condition(
                                    dataset_name=dataset_name,
                                    p_train=p_train,
                                    b=border_width,
                                    alpha=0.25,
                                    seed=seed,
                                    seed_test=seed,
                                    model_name=model_name,
                                    mitigation=mitigation_name,
                                    **runtime_kwargs,
                                    **mitigation_kwargs,
                                )
                            )
    return results


def run_single(args):
    get_mitigation_configs, _, train_one_condition = _get_training_api()
    mitigation_configs = get_mitigation_configs()
    if args.mitigation not in mitigation_configs:
        valid = ", ".join(sorted(mitigation_configs.keys()))
        raise ValueError(f"Unknown mitigation '{args.mitigation}'. Valid options: {valid}")

    seed_test = args.seed if args.seed_test is None else args.seed_test
    smoke_kwargs = _smoke_overrides(args.smoke)
    shared_kwargs = _shared_runtime_kwargs(args)
    runtime_kwargs = {**shared_kwargs, **smoke_kwargs}
    return train_one_condition(
        dataset_name=args.dataset,
        p_train=args.p_train,
        b=args.border_width,
        alpha=args.alpha,
        seed=args.seed,
        seed_test=seed_test,
        model_name=args.model,
        mitigation=args.mitigation,
        **runtime_kwargs,
        **mitigation_configs[args.mitigation],
    )


def main():
    args = _isolate_output_paths(parse_args())
    _, save_border_preview, _ = _get_training_api()

    if not args.skip_preview:
        save_border_preview(
            dataset_name=args.dataset,
            dataset_root=args.dataset_root,
            out_dir=args.preview_dir,
            n=16,
            b=args.border_width,
            alpha=args.alpha,
            seed_test=123,
        )

    if args.full_grid:
        run_full_grid(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
