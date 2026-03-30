import csv
from datetime import datetime
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image


from sklearn.metrics import roc_auc_score
from shortcut_audit.data.dataset_registry import DatasetConfig, get_dataset
from shortcut_audit.injectors.border_injector import BorderInjector, WithLabelTransform
from shortcut_audit.models.model_registry import build_model

DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 12
DEFAULT_LR = 3e-4
DEFAULT_NUM_WORKERS = 0 if os.name == "nt" else 4
DEFAULT_RESULTS_PATH = Path("output") / "experiment_results.csv"
DEFAULT_EMERGENCE_PATH = Path("output") / "emergence_curves.csv"
DEFAULT_CHECKPOINT_DIR = Path("output") / "checkpoints"

EMERGENCE_FIELDS = [
    "timestamp",
    "dataset_name",
    "model_name",
    "run_name",
    "mitigation",
    "p_train",
    "border_width",
    "alpha",
    "mapping_train",
    "seed_train",
    "seed_test",
    "lr",
    "batch_size",
    "epochs",
    "use_random_resized_crop",
    "use_color_jitter",
    "weight_decay",
    "label_smoothing",
    "mixup_alpha",
    "mixup_enabled",
    "n_train",
    "n_val",
    "n_test",
    "train_non",
    "train_tum",
    "val_non",
    "val_tum",
    "test_non",
    "test_tum",
    "epoch","train_loss","val_acc","val_auc",
    "flip_tau","emergence_epoch",
    "clean_acc","clean_auc",
    "clean_tp","clean_fp","clean_tn","clean_fn",
    "matched_acc","matched_auc",
    "matched_tp","matched_fp","matched_tn","matched_fn",
    "flipped_acc","flipped_auc",
    "flipped_tp","flipped_fp","flipped_tn","flipped_fn",
    "delta_flip_auc","delta_flip_acc",
    "flip_rate","prob_shift",
    "signed_shift","cue_consistency","flip_rate_conf90",
    "cue_effect_size",
]

RESULT_FIELDS = [
    "timestamp",
    "dataset_name",
    "model_name",
    "run_name",
    "mitigation",
    "p_train",
    "border_width",
    "alpha",
    "mapping_train",
    "seed_train",
    "seed_test",
    "lr",
    "batch_size",
    "epochs",
    "use_random_resized_crop",
    "use_color_jitter",
    "weight_decay",
    "label_smoothing",
    "mixup_alpha",
    "mixup_enabled",
    "n_train",
    "n_val",
    "n_test",
    "train_non",
    "train_tum",
    "val_non",
    "val_tum",
    "test_non",
    "test_tum",
    "clean_acc","clean_auc",
    "clean_tp","clean_fp","clean_tn","clean_fn",
    "matched_acc","matched_auc",
    "matched_tp","matched_fp","matched_tn","matched_fn",
    "flipped_acc","flipped_auc",
    "flipped_tp","flipped_fp","flipped_tn","flipped_fn",
    "delta_flip_auc","delta_flip_acc",
    "flip_rate","prob_shift",
    "signed_shift","cue_consistency","flip_rate_conf90",
    "cue_effect_size",
    "SET",
    "susceptibility_slope",
    "AURC",
]

PRE_TF = transforms.Compose([
    transforms.ToTensor(),  # -> [0,1]
])


def make_post_tf(cfg: DatasetConfig):
    return transforms.Compose([
        transforms.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
    ])


def build_train_x_only_tf(use_random_resized_crop=False, use_color_jitter=False):
    tf_list = []
    if use_random_resized_crop:
        tf_list.append(transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)))
    if use_color_jitter:
        tf_list.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
    tf_list.append(transforms.ToTensor())
    return transforms.Compose(tf_list)

class PostTransformDataset(Dataset):
    def __init__(self, base_ds, post_tf):
        self.base_ds = base_ds
        self.post_tf = post_tf

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y = self.base_ds[idx]
        x = self.post_tf(x)
        return x, y
    
class BorderAblator:
    def __init__(self, b=16, mode="zero"):
        self.b = int(b)
        self.mode = mode

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        C,H,W = x.shape
        b = min(self.b, H//2, W//2)
        if b <= 0: return x
        out = x.clone()
        if self.mode == "zero":
            out[:, :b, :] = 0
            out[:, -b:, :] = 0
            out[:, :, :b] = 0
            out[:, :, -b:] = 0
        return out


def _resolve_class_indices(class_to_idx: dict, folder_map: dict):
    lowered = {str(k).lower(): int(v) for k, v in class_to_idx.items()}

    if folder_map:
        folder_map_lower = {str(k).lower(): int(v) for k, v in folder_map.items()}
        ordered_indices = [idx for _, idx in sorted(folder_map_lower.items(), key=lambda item: item[1])]
        first_idx = ordered_indices[0] if len(ordered_indices) >= 1 else None
        second_idx = ordered_indices[1] if len(ordered_indices) >= 2 else None
        return first_idx, second_idx

    non_idx = next((v for k, v in lowered.items() if "non" in k), None)
    tum_idx = next((v for k, v in lowered.items() if "tum" in k), None)

    if non_idx is None and 0 in class_to_idx.values():
        non_idx = 0
    if tum_idx is None and 1 in class_to_idx.values():
        tum_idx = 1

    return non_idx, tum_idx


def _select_subset_indices(targets, max_samples):
    if max_samples is None or len(targets) <= max_samples:
        return list(range(len(targets)))

    targets = np.asarray(targets, dtype=np.int64)
    selected = []
    class_values = sorted(np.unique(targets).tolist())
    base_quota = max_samples // max(len(class_values), 1)
    remainder = max_samples % max(len(class_values), 1)

    leftovers = []
    for class_pos, class_idx in enumerate(class_values):
        class_members = np.flatnonzero(targets == class_idx).tolist()
        take = min(len(class_members), base_quota + (1 if class_pos < remainder else 0))
        selected.extend(class_members[:take])
        leftovers.extend(class_members[take:])

    if len(selected) < max_samples:
        selected.extend(leftovers[: max_samples - len(selected)])

    return sorted(selected)


def _count_split(split_dir, folder_map, max_samples=None):
    ds = datasets.ImageFolder(split_dir, transform=None)
    non_idx, tum_idx = _resolve_class_indices(ds.class_to_idx, folder_map)
    indices = _select_subset_indices(ds.targets, max_samples)
    targets = np.asarray(ds.targets, dtype=np.int64)[indices]

    return {
        "n": int(targets.shape[0]),
        "non": int(np.sum(targets == non_idx)) if non_idx is not None else 0,
        "tum": int(np.sum(targets == tum_idx)) if tum_idx is not None else 0,
    }


def get_dataset_counts(data_cfg: DatasetConfig, max_samples_per_split=None):
    train_counts = _count_split(data_cfg.root / "train", data_cfg.folder_map, max_samples=max_samples_per_split)
    val_counts = _count_split(data_cfg.root / "val", data_cfg.folder_map, max_samples=max_samples_per_split)
    test_counts = _count_split(data_cfg.root / "test", data_cfg.folder_map, max_samples=max_samples_per_split)

    return {
        "n_train": train_counts["n"],
        "n_val": val_counts["n"],
        "n_test": test_counts["n"],
        "train_non": train_counts["non"],
        "train_tum": train_counts["tum"],
        "val_non": val_counts["non"],
        "val_tum": val_counts["tum"],
        "test_non": test_counts["non"],
        "test_tum": test_counts["tum"],
    }


def _subset_dataset(ds, max_samples):
    if max_samples is None:
        return ds
    targets = getattr(ds, "targets", None)
    if targets is None:
        return ds if len(ds) <= max_samples else Subset(ds, range(max_samples))
    indices = _select_subset_indices(targets, max_samples)
    if len(indices) == len(ds):
        return ds
    return Subset(ds, indices)

def make_loaders_border(
    data_cfg: DatasetConfig,
    p_train=0.0, b=16, alpha=0.25,
    seed_train=0, seed_test=123,
    mapping_train="matched",
    train_x_only_tf=None,
    max_samples_per_split=None,
    batch_size=DEFAULT_BATCH_SIZE,
    num_workers=DEFAULT_NUM_WORKERS,
):
    post_tf = make_post_tf(data_cfg)
    train_base = datasets.ImageFolder(data_cfg.root / "train", transform=None)
    val_base   = datasets.ImageFolder(data_cfg.root / "val",   transform=None)
    test_base  = datasets.ImageFolder(data_cfg.root / "test",  transform=None)

    print("Class mapping:", train_base.class_to_idx)
    train_base = _subset_dataset(train_base, max_samples_per_split)
    val_base = _subset_dataset(val_base, max_samples_per_split)
    test_base = _subset_dataset(test_base, max_samples_per_split)

    # --- Train dataset (maybe injected) ---
    train_injector = None
    if p_train > 0:
        train_injector = BorderInjector(
            p=p_train, b=b, alpha=alpha,
            mapping=mapping_train,
            seed=seed_train
        )

    if train_x_only_tf is None:
        train_x_only_tf = PRE_TF

    train_ds = WithLabelTransform(train_base, x_only_tf=train_x_only_tf, injector=train_injector)
    train_ds = PostTransformDataset(train_ds, post_tf)

    # --- Val stays clean ---
    val_ds = WithLabelTransform(val_base, x_only_tf=PRE_TF, injector=None)
    val_ds = PostTransformDataset(val_ds, post_tf)

    # --- Test variants (use seed_test) ---
    test_clean = WithLabelTransform(test_base, x_only_tf=PRE_TF, injector=None)
    test_matched = WithLabelTransform(
        test_base, x_only_tf=PRE_TF,
        injector=BorderInjector(p=1.0, b=b, alpha=alpha, mapping="matched", seed=seed_test)
    )
    test_flipped = WithLabelTransform(
        test_base, x_only_tf=PRE_TF,
        injector=BorderInjector(p=1.0, b=b, alpha=alpha, mapping="flipped", seed=seed_test) # Same seed is fine; with p=1.0, matched/flipped differ only by mapping.s
    )

    test_clean   = PostTransformDataset(test_clean, post_tf)
    test_matched = PostTransformDataset(test_matched, post_tf)
    test_flipped = PostTransformDataset(test_flipped, post_tf)

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }

    train_generator = torch.Generator()
    train_generator.manual_seed(seed_train)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_clean_loader = DataLoader(test_clean, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_matched_loader = DataLoader(test_matched, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_flipped_loader = DataLoader(test_flipped, batch_size=batch_size, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_clean_loader, test_matched_loader, test_flipped_loader


def mixup_batch(x, y, alpha=0.0):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return x_mix, y_a, y_b, lam

@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    all_probs = []
    all_y = []
    correct = 0
    total = 0
    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]  # P(TUM)

        all_probs.append(probs.detach().cpu().numpy())
        all_y.append(y.detach().cpu().numpy())

        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.numel()
        tp += ((preds == 1) & (y == 1)).sum().item()
        fp += ((preds == 1) & (y == 0)).sum().item()
        tn += ((preds == 0) & (y == 0)).sum().item()
        fn += ((preds == 0) & (y == 1)).sum().item()

    all_probs = np.concatenate(all_probs)
    all_y = np.concatenate(all_y)

    acc = correct / total
    try:
        auc = roc_auc_score(all_y, all_probs)
    except ValueError:
        auc = float("nan")
    return acc, auc, {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

@torch.inference_mode()
def evaluate_matched_flipped(model, device, matched_loader, flipped_loader, conf_thresh=0.9):
    """
    Paired shortcut reliance metrics (matched vs flipped cue):
      flip_rate        = mean(argmax(m) != argmax(f))
      prob_shift       = mean(|P(TUM)_m - P(TUM)_f|)
      signed_shift     = mean(P(true)_m - P(true)_f)   # directional agreement
      cue_consistency  = mean(P(true)_m > P(true)_f)
      flip_rate_conf90 = flip_rate restricted to samples with max_prob_matched > conf_thresh
    Assumes loaders iterate same underlying images in same order.
    """
    model.eval()

    matched_probs = []
    flipped_probs = []
    labels = []
    matched_correct = 0
    flipped_correct = 0
    matched_tp = matched_fp = matched_tn = matched_fn = 0
    flipped_tp = flipped_fp = flipped_tn = flipped_fn = 0

    n = 0
    n_flip = 0
    shift_sum = 0.0
    signed_sum = 0.0
    cue_consistent = 0
    n_conf = 0
    n_flip_conf = 0
    margin_sum = 0.0

    assert len(matched_loader.dataset) == len(flipped_loader.dataset)

    for (xm, ym), (xf, yf) in zip(matched_loader, flipped_loader):
        if not torch.equal(ym, yf):
            raise RuntimeError("Matched/Flipped loaders are misaligned (labels differ). Check shuffle/order.")

        xm = xm.to(device, non_blocking=True)
        xf = xf.to(device, non_blocking=True)
        y  = ym.to(device, non_blocking=True)

        logits_m = model(xm)
        logits_f = model(xf)
        probs_m = torch.softmax(logits_m, dim=1)
        probs_f = torch.softmax(logits_f, dim=1)
        pm_tum = probs_m[:, 1]
        pf_tum = probs_f[:, 1]

        matched_probs.append(pm_tum.detach().cpu().numpy())
        flipped_probs.append(pf_tum.detach().cpu().numpy())
        labels.append(y.detach().cpu().numpy())

        logits_m_true = logits_m.gather(1, y.view(-1,1)).squeeze(1)
        logits_f_true = logits_f.gather(1, y.view(-1,1)).squeeze(1)
        margin_sum += (logits_m_true - logits_f_true).sum().item()

        pred_m = torch.argmax(logits_m, dim=1)
        pred_f = torch.argmax(logits_f, dim=1)
        matched_correct += (pred_m == y).sum().item()
        flipped_correct += (pred_f == y).sum().item()
        matched_tp += ((pred_m == 1) & (y == 1)).sum().item()
        matched_fp += ((pred_m == 1) & (y == 0)).sum().item()
        matched_tn += ((pred_m == 0) & (y == 0)).sum().item()
        matched_fn += ((pred_m == 0) & (y == 1)).sum().item()
        flipped_tp += ((pred_f == 1) & (y == 1)).sum().item()
        flipped_fp += ((pred_f == 1) & (y == 0)).sum().item()
        flipped_tn += ((pred_f == 0) & (y == 0)).sum().item()
        flipped_fn += ((pred_f == 0) & (y == 1)).sum().item()

        # base flip rate
        flips = (pred_m != pred_f)
        n_flip += flips.sum().item()
        n += pred_m.numel()

        # P(TUM) smooth shift (what you already had)
        shift_sum += torch.abs(pm_tum - pf_tum).sum().item()

        # NEW: directional shift on TRUE label probability
        pm_true = probs_m.gather(1, y.view(-1, 1)).squeeze(1)
        pf_true = probs_f.gather(1, y.view(-1, 1)).squeeze(1)

        signed_sum += (pm_true - pf_true).sum().item()
        cue_consistent += (pm_true > pf_true).sum().item()

        # NEW: confidence-conditioned flip rate (matched confidence)
        conf_m = probs_m.max(dim=1).values
        mask = conf_m > conf_thresh
        if mask.any():
            n_flip_conf += (flips & mask).sum().item()
            n_conf += mask.sum().item()

    matched_probs = np.concatenate(matched_probs)
    flipped_probs = np.concatenate(flipped_probs)
    labels = np.concatenate(labels)

    matched_acc = matched_correct / max(n, 1)
    flipped_acc = flipped_correct / max(n, 1)
    try:
        matched_auc = roc_auc_score(labels, matched_probs)
    except ValueError:
        matched_auc = float("nan")
    try:
        flipped_auc = roc_auc_score(labels, flipped_probs)
    except ValueError:
        flipped_auc = float("nan")

    flip_rate = n_flip / max(n, 1)
    prob_shift = shift_sum / max(n, 1)
    signed_shift = signed_sum / max(n, 1)
    cue_consistency = cue_consistent / max(n, 1)
    flip_rate_conf90 = n_flip_conf / max(n_conf, 1)
    cue_effect_size = margin_sum / max(n, 1)

    return {
        "matched_acc": matched_acc,
        "matched_auc": matched_auc,
        "matched_tp": int(matched_tp),
        "matched_fp": int(matched_fp),
        "matched_tn": int(matched_tn),
        "matched_fn": int(matched_fn),
        "flipped_acc": flipped_acc,
        "flipped_auc": flipped_auc,
        "flipped_tp": int(flipped_tp),
        "flipped_fp": int(flipped_fp),
        "flipped_tn": int(flipped_tn),
        "flipped_fn": int(flipped_fn),
        "flip_rate": flip_rate,
        "prob_shift": prob_shift,
        "signed_shift": signed_shift,
        "cue_consistency": cue_consistency,
        "flip_rate_conf90": flip_rate_conf90,
        "cue_effect_size": cue_effect_size,
    }

@torch.inference_mode()
def evaluate_three(model, device, clean_loader, matched_loader, flipped_loader):
    clean_acc, clean_auc, clean_cm = evaluate(model, clean_loader, device)
    paired = evaluate_matched_flipped(model, device, matched_loader, flipped_loader, conf_thresh=0.9)
    d_flip_acc = paired["matched_acc"] - paired["flipped_acc"]
    d_flip_auc = (
        paired["matched_auc"] - paired["flipped_auc"]
        if (not np.isnan(paired["matched_auc"]) and not np.isnan(paired["flipped_auc"]))
        else float("nan")
    )

    return {
        "clean_acc": clean_acc, "clean_auc": clean_auc,
        "clean_tp": clean_cm["tp"], "clean_fp": clean_cm["fp"],
        "clean_tn": clean_cm["tn"], "clean_fn": clean_cm["fn"],
        "matched_acc": paired["matched_acc"], "matched_auc": paired["matched_auc"],
        "matched_tp": paired["matched_tp"], "matched_fp": paired["matched_fp"],
        "matched_tn": paired["matched_tn"], "matched_fn": paired["matched_fn"],
        "flipped_acc": paired["flipped_acc"], "flipped_auc": paired["flipped_auc"],
        "flipped_tp": paired["flipped_tp"], "flipped_fp": paired["flipped_fp"],
        "flipped_tn": paired["flipped_tn"], "flipped_fn": paired["flipped_fn"],
        "delta_flip_auc": d_flip_auc, "delta_flip_acc": d_flip_acc,
        "flip_rate": paired["flip_rate"],
        "prob_shift": paired["prob_shift"],
        "signed_shift": paired["signed_shift"],
        "cue_consistency": paired["cue_consistency"],
        "flip_rate_conf90": paired["flip_rate_conf90"],
        "cue_effect_size": paired["cue_effect_size"],
    }


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def train_one_condition(
    dataset_name: str = "CRC",
    *,
    dataset_root=None,
    p_train,
    b=16,
    alpha=0.25,
    seed=0,
    seed_test=123,
    model_name="resnet18",
    mapping_train="matched",
    mitigation="baseline",
    use_random_resized_crop=False,
    use_color_jitter=False,
    weight_decay=0.01,
    label_smoothing=0.0,
    mixup_alpha=0.0,
    epochs=None,
    max_samples_per_split=None,
    batch_size=DEFAULT_BATCH_SIZE,
    lr=DEFAULT_LR,
    num_workers=DEFAULT_NUM_WORKERS,
    results_path=DEFAULT_RESULTS_PATH,
    emergence_path=DEFAULT_EMERGENCE_PATH,
    checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
    save_checkpoints=True,
):
    data_cfg = get_dataset(dataset_name, root=dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = DEFAULT_EPOCHS if epochs is None else int(epochs)
    batch_size = int(batch_size)
    num_workers = int(num_workers)
    lr = float(lr)
    
    FLIP_TAU = 0.10
    emergence_epoch = None
    epoch_history = []
    flip_rate_history = []
    
    if data_cfg.num_classes != 2:
        raise ValueError(
            f"Current shortcut metrics assume binary classification, but {dataset_name} has "
            f"{data_cfg.num_classes} classes."
        )
    for split_name in ("train", "val", "test"):
        split_dir = data_cfg.root / split_name
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Expected split directory not found: {split_dir}. "
                f"Use --dataset_root to point at a prepared ImageFolder dataset."
            )

    seed_everything(seed)

    print("\n" + "="*60)
    print("EXPERIMENT CONFIGURATION")
    print(f"  dataset_name : {dataset_name}")
    print(f"  dataset_root : {data_cfg.root}")
    print(f"  p_train      : {p_train}")
    print(f"  border_width : {b}")
    print(f"  alpha        : {alpha}")
    print(f"  seed_train   : {seed}")
    print(f"  seed_test    : {seed_test}")
    print(f"  model_name   : {model_name}")
    print(f"  aug_rrc      : {use_random_resized_crop}")
    print(f"  aug_cj       : {use_color_jitter}")
    print(f"  weight_decay : {weight_decay}")
    print(f"  label_smooth : {label_smoothing}")
    print(f"  mixup_alpha  : {mixup_alpha}")
    print(f"  mitigation   : {mitigation}")
    print(f"  epochs       : {epochs}")
    print(f"  batch_size   : {batch_size}")
    print(f"  lr           : {lr}")
    print(f"  num_workers  : {num_workers}")
    print(f"  device       : {device}")
    print("="*60)

    dataset_counts = get_dataset_counts(data_cfg, max_samples_per_split=max_samples_per_split)
    timestamp = datetime.now().isoformat(timespec="seconds")
    run_name = (
        f"{dataset_name.lower()}_border_{mitigation}_{model_name}_"
        f"p{p_train}_b{b}_a{alpha}_seed{seed}_seedtest{seed_test}"
    )
    experiment_meta = {
        "timestamp": timestamp,
        "dataset_name": dataset_name,
        "model_name": model_name,
        "run_name": run_name,
        "mitigation": mitigation,
        "p_train": p_train,
        "border_width": b,
        "alpha": alpha,
        "mapping_train": mapping_train,
        "seed_train": seed,
        "seed_test": seed_test,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "use_random_resized_crop": use_random_resized_crop,
        "use_color_jitter": use_color_jitter,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "mixup_alpha": mixup_alpha,
        "mixup_enabled": mixup_alpha > 0.0,
        **dataset_counts,
    }

    emergence_curves = Path(emergence_path)
    results_csv = Path(results_path)
    train_x_only_tf = build_train_x_only_tf(
        use_random_resized_crop=use_random_resized_crop,
        use_color_jitter=use_color_jitter,
    )
    train_loader, val_loader, test_clean, test_matched, test_flipped = make_loaders_border(
        data_cfg=data_cfg,
        p_train=p_train, b=b, alpha=alpha,
        seed_train=seed, seed_test=seed_test,
        mapping_train=mapping_train,
        train_x_only_tf=train_x_only_tf,
        max_samples_per_split=max_samples_per_split,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = build_model(model_name, data_cfg.num_classes, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_auc = -1
    best_state_dict = None
    run_id = (
        f"{dataset_name}_{mitigation}_{str(model_name).replace('-', '_')}_"
        f"p{str(p_train).replace('.','_')}_b{b}_seed{seed}_seedtest{seed_test}"
    )
    checkpoint_dir = Path(checkpoint_dir)
    best_path = checkpoint_dir / f"best_{run_id}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if mixup_alpha > 0.0:
                x, y_a, y_b, lam = mixup_batch(x, y, alpha=mixup_alpha)
                logits = model(x)
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_acc, val_auc, _ = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}  val_acc={val_acc:.4f}  val_auc={val_auc:.4f}")

        test_metrics = evaluate_three(model, device, test_clean, test_matched, test_flipped)
        epoch_history.append(epoch)
        flip_rate_history.append(float(test_metrics["flip_rate"]))

        # NEW: earliest epoch crossing threshold
        if emergence_epoch is None and test_metrics["flip_rate"] > FLIP_TAU:
            emergence_epoch = epoch

        print(f"Epoch {epoch}: flip_rate={test_metrics['flip_rate']:.4f}  prob_shift={test_metrics['prob_shift']:.4f}")
        print(f"Epoch {epoch}: delta_flip_auc={test_metrics['delta_flip_auc']:.4f}")
        print(f"Epoch {epoch}: cue_effect_size(logit_true_m - logit_true_f)={test_metrics['cue_effect_size']:.4f}")

        row = {
            **experiment_meta,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "flip_tau": FLIP_TAU,
            "emergence_epoch": emergence_epoch if emergence_epoch is not None else -1,
            **test_metrics
        }
        append_row_csv(emergence_curves, row, EMERGENCE_FIELDS)


        if epoch == 1 or val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            if save_checkpoints:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), best_path)

    final_path = checkpoint_dir / f"final_{run_id}.pt"
    if save_checkpoints:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), final_path)

    if save_checkpoints:
        model.load_state_dict(torch.load(best_path, map_location=device))
    elif best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    out = evaluate_three(model, device, test_clean, test_matched, test_flipped)
    print("\nTEST (Clean / Matched / Flipped):")
    print(f"  clean:   acc={out['clean_acc']:.4f}   auc={out['clean_auc']:.4f}")
    print(f"  matched: acc={out['matched_acc']:.4f} auc={out['matched_auc']:.4f}")
    print(f"  flipped: acc={out['flipped_acc']:.4f} auc={out['flipped_auc']:.4f}")
    print(f"  delta_flip_auc = {out['delta_flip_auc']:.4f}")
    
    set_epoch = emergence_epoch if emergence_epoch is not None else -1
    if len(epoch_history) >= 2:
        susceptibility_slope = float(np.polyfit(np.asarray(epoch_history), np.asarray(flip_rate_history), deg=1)[0])
        aurc = float(np.trapezoid(np.asarray(flip_rate_history), np.asarray(epoch_history)))
    else:
        susceptibility_slope = 0.0
        aurc = 0.0

    out["SET"] = set_epoch
    out["susceptibility_slope"] = susceptibility_slope
    out["AURC"] = aurc

    final_row = {**experiment_meta, **out}
    append_row_csv(results_csv, final_row, RESULT_FIELDS)

    return out

def save_border_preview(
    dataset_name="CRC",
    dataset_root=None,
    out_dir="previews",
    n=16,
    b=16,
    alpha=0.25,
    seed_test=123
):
    """
    Saves preview grids:
      - clean
      - matched
      - flipped

    All previews use identical underlying patches.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = get_dataset(dataset_name, root=dataset_root)

    test_base = datasets.ImageFolder(data_cfg.root / "test", transform=None)

    # --- datasets ---
    ds_clean = WithLabelTransform(test_base, x_only_tf=PRE_TF, injector=None)

    inj_matched = BorderInjector(
        p=1.0, b=b, alpha=alpha,
        mapping="matched",
        seed=seed_test
    )

    inj_flipped = BorderInjector(
        p=1.0, b=b, alpha=alpha,
        mapping="flipped",
        seed=seed_test
    )

    ds_matched = WithLabelTransform(test_base, x_only_tf=PRE_TF, injector=inj_matched)
    ds_flipped = WithLabelTransform(test_base, x_only_tf=PRE_TF, injector=inj_flipped)

    xs_clean = []
    xs_match = []
    xs_flip = []
    ys = []

    # use first n samples deterministically
    for i in range(n):
        x0, y0 = ds_clean[i]
        x1, y1 = ds_matched[i]
        x2, y2 = ds_flipped[i]

        assert int(y0) == int(y1) == int(y2)

        xs_clean.append(x0)
        xs_match.append(x1)
        xs_flip.append(x2)
        ys.append(int(y0))

    grid_clean = make_grid(torch.stack(xs_clean), nrow=8)
    grid_match = make_grid(torch.stack(xs_match), nrow=8)
    grid_flip  = make_grid(torch.stack(xs_flip),  nrow=8)
    
    triplets = []
    for c, m, f in zip(xs_clean, xs_match, xs_flip):
        triplets.extend([c, m, f])

    grid_triplet = make_grid(torch.stack(triplets), nrow=3)
    save_image(grid_triplet, out_dir / "test_triplet_preview.png")

    save_image(grid_clean, out_dir / "test_clean_preview.png")
    save_image(grid_match, out_dir / "test_matched_preview.png")
    save_image(grid_flip,  out_dir / "test_flipped_preview.png")

    print(f"Saved:")
    print(f"  {out_dir/'test_clean_preview.png'}")
    print(f"  {out_dir/'test_matched_preview.png'}")
    print(f"  {out_dir/'test_flipped_preview.png'}")
    print("Labels shown (0=NON, 1=TUM):", ys)
    
def append_row_csv(path, row_dict, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row_dict)


def get_mitigation_configs():
    return {
        "baseline": {},
        "augmentation": {
            "use_random_resized_crop": True,
            "use_color_jitter": True,
        },
        "label_smoothing": {
            "label_smoothing": 0.1,
        },
        "mixup": {
            "mixup_alpha": 0.2,
        },
        "strong_weight_decay": {
            "weight_decay": 0.05,
        },
    }

if __name__ == "__main__":
    save_border_preview(dataset_name="CRC", out_dir="previews", n=16, b=16, alpha=0.25, seed_test=123)

    results = []
    p_train_values = [0.0, 0.05, 0.1, 0.25, 0.5, 0.8, 1.0]
    seed_values = [0, 1, 2]
    border_width_values = [8, 16, 32]
    model_values = ["resnet18", "efficientnet_b0", "densenet121", "convnext_tiny"]
    mitigation_configs = get_mitigation_configs()

    for mitigation_name, mitigation_kwargs in mitigation_configs.items():
        for model_name in model_values:
            for b in border_width_values:
                for seed in seed_values:
                    for p in p_train_values:
                        results.append(
                            train_one_condition(
                                dataset_name="CRC",
                                p_train=p,
                                b=b,
                                alpha=0.25,
                                seed=seed,
                                seed_test=seed,
                                model_name=model_name,
                                mitigation=mitigation_name,
                                **mitigation_kwargs,
                            )
                        )

