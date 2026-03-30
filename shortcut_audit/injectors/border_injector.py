import torch
from torch.utils.data import Dataset

class WithLabelTransform(Dataset):
    def __init__(self, base_ds, x_only_tf=None, injector=None):
        self.base_ds = base_ds
        self.x_only_tf = x_only_tf
        self.injector = injector

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        img, y = self.base_ds[idx]  # img is PIL by default
        if self.x_only_tf is not None:
            x = self.x_only_tf(img)  # tensor [0,1] (before Normalize)
        else:
            x = img
        if self.injector is not None:
            x = self.injector(x, int(y))
        return x, y


class BorderInjector:
    """
    Injects a class-correlated color tint into a border band of width b pixels.

    - p: probability to inject (per image)
    - b: maximum border width in pixels; actual width is sampled in [50%, 100%] of b
    - alpha: strength of tint (0..1)
    - mapping: "matched" uses y->tint; "flipped" uses (1-y)->tint
    - colors: base tensors for class 0 and class 1 tints (RGB, values in [0,1])
    - min_fraction: lower bound for sampled border width as a fraction of b
    - color_jitter: per-channel additive color jitter applied to the base tint
    """
    def __init__(self, p=1.0, b=16, alpha=0.25, mapping="matched",
                 color0=(0.2, 0.2, 1.0), color1=(1.0, 0.2, 0.2),
                 min_fraction=0.5, color_jitter=0.55, seed=0):
        self.p = float(p)
        self.b = int(b)
        self.alpha = float(alpha)
        self.mapping = mapping
        self.color0 = torch.tensor(color0).view(3, 1, 1)  # NON
        self.color1 = torch.tensor(color1).view(3, 1, 1)  # TUM
        self.min_fraction = float(min_fraction)
        self.color_jitter = float(color_jitter)
        self.rng = torch.Generator()
        self.rng.manual_seed(seed)

    def _sample_border_width(self, height: int, width: int) -> int:
        max_b = min(self.b, height // 2, width // 2)
        if max_b <= 0:
            return 0

        min_b = max(1, int(round(max_b * self.min_fraction)))
        min_b = min(min_b, max_b)
        if min_b == max_b:
            return max_b

        return int(torch.randint(min_b, max_b + 1, (), generator=self.rng).item())

    def _sample_tint(self, tint: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        tint = tint.to(dtype=x.dtype, device=x.device)
        if self.color_jitter <= 0:
            return tint

        jitter = torch.rand(tint.shape, generator=self.rng, dtype=x.dtype)
        jitter = (jitter * 2.0 - 1.0) * self.color_jitter
        jitter = jitter.to(device=x.device)
        return (tint + jitter).clamp(0, 1)

    def __call__(self, x: torch.Tensor, y: int) -> torch.Tensor:
        # x: (C,H,W) float tensor in [0,1]
        if self.p <= 0:
            return x
        if self.p < 1.0:
            if torch.rand((), generator=self.rng).item() > self.p:
                return x

        y_eff = y
        if self.mapping == "flipped":
            y_eff = 1 - int(y)

        tint = self.color1 if y_eff == 1 else self.color0
        tint = self._sample_tint(tint, x)

        C, H, W = x.shape
        b = self._sample_border_width(H, W)
        if b <= 0:
            return x

        # Create a border mask
        mask = torch.zeros((1, H, W), dtype=x.dtype, device=x.device)
        mask[:, :b, :] = 1
        mask[:, -b:, :] = 1
        mask[:, :, :b] = 1
        mask[:, :, -b:] = 1

        # Alpha blend only on the border
        out = x * (1 - mask * self.alpha) + tint * (mask * self.alpha)
        return out.clamp(0, 1)

FIELDNAMES = [
    # config
    "timestamp",
    "model_name",
    "p_train", "border_width", "alpha",
    "mapping_train",
    "seed_train", "seed_test",
    "lr", "batch_size", "epochs",

    # dataset sizes + class counts
    "n_train", "n_val", "n_test",
    "train_non", "train_tum",
    "val_non", "val_tum",
    "test_non", "test_tum",

    # per-epoch core metrics
    "epoch",
    "train_loss",
    "val_acc", "val_auc",

    # test metrics
    "clean_acc", "clean_auc",
    "matched_acc", "matched_auc",
    "flipped_acc", "flipped_auc",
    "ablated_acc", "ablated_auc",
    "delta_flip_auc", "delta_flip_acc",
    "delta_ablate_auc", "delta_ablate_acc",
]
