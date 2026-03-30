from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path.cwd()
EPOCH_PATH = ROOT / "output" / "emergence_curves.csv"
PLOTS_DIR = ROOT / "output" / "plots"
TARGET_P = 0.1


def load_epoch_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input CSV: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    return df


def prepare_subset(df: pd.DataFrame, p_train: float) -> pd.DataFrame:
    needed = ["mitigation", "epoch", "p_train", "flip_rate"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    tmp = df.copy()
    tmp["p_train"] = pd.to_numeric(tmp["p_train"], errors="coerce")
    tmp["epoch"] = pd.to_numeric(tmp["epoch"], errors="coerce")
    tmp["flip_rate"] = pd.to_numeric(tmp["flip_rate"], errors="coerce")
    tmp["mitigation"] = tmp["mitigation"].astype(str)
    tmp = tmp.dropna(subset=["mitigation", "epoch", "p_train", "flip_rate"])
    tmp = tmp[tmp["p_train"].round(8) == round(float(p_train), 8)]

    if tmp.empty:
        raise ValueError(f"No rows found for p_train={p_train}")

    return tmp


def summarize_by_epoch(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["mitigation", "epoch"], as_index=False)["flip_rate"]
        .mean()
        .sort_values(["mitigation", "epoch"])
    )
    return summary


def plot_mixup_vs_others(summary: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    mitigations = sorted(summary["mitigation"].unique())
    for mitigation in mitigations:
        sub = summary[summary["mitigation"] == mitigation].sort_values("epoch")
        x = sub["epoch"].to_numpy(dtype=float)
        y = sub["flip_rate"].to_numpy(dtype=float)

        if mitigation == "mixup":
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=3.0,
                color="#d62728",
                label="mixup",
                zorder=3,
            )
        else:
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=1.6,
                alpha=0.8,
                label=mitigation,
                zorder=2,
            )

    ax.set_title("Epoch-wise flip rate at p_train = 0.1: mixup vs other mitigations")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean flip rate")
    ax.set_ylim(0.0, 1.05)
    ax.legend(title="Mitigation", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load_epoch_csv(EPOCH_PATH)
    subset = prepare_subset(df, TARGET_P)
    summary = summarize_by_epoch(subset)

    out_path = PLOTS_DIR / "temp_mixup_vs_others_p01_fliprate_by_epoch.png"
    plot_mixup_vs_others(summary, out_path)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
