from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid")
matplotlib.rcParams.update({
    "figure.dpi": 140,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.title_fontsize": 10,
})

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
DIR_OUTPUT = Path.cwd() / "output"
FINAL_PATH = DIR_OUTPUT / "experiment_results.csv"
LEGACY_FINAL_PATH = DIR_OUTPUT / "results_crc_border.csv"
EPOCH_PATH = DIR_OUTPUT / "emergence_curves.csv"
PLOTS_DIR = DIR_OUTPUT / "plots"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"SKIP: missing file {path}")
        return pd.DataFrame()

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    return df


def dedupe_final_runs(df: pd.DataFrame) -> pd.DataFrame:
    if "run_name" not in df.columns:
        return df
    tmp = df.copy()
    if "timestamp" in tmp.columns:
        tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
        tmp = tmp.sort_values(["run_name", "timestamp"], na_position="last")
    return tmp.drop_duplicates(subset=["run_name"], keep="last")


def first_existing(df: pd.DataFrame, candidates):
    existing = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in existing:
            return existing[name.lower()]
    return None


def get_numeric(df: pd.DataFrame, candidates):
    col = first_existing(df, candidates)
    if col is None:
        return None, None
    return col, pd.to_numeric(df[col], errors="coerce")


def ci_multiplier(level=0.90):
    # Normal approximation multipliers.
    # Good enough here for small seed counts when you want a simple plotting CI.
    if level == 0.90:
        return 1.645
    if level == 0.95:
        return 1.96
    raise ValueError("Only 0.90 or 0.95 supported in this helper.")


def grouped_summary(df: pd.DataFrame, group_cols, value_col, ci_level=0.90):
    tmp = df[group_cols + [value_col]].copy()
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce")
    tmp = tmp.dropna()

    if tmp.empty:
        return pd.DataFrame()

    agg = (
        tmp.groupby(group_cols, as_index=False)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    z = ci_multiplier(ci_level)
    agg["sem"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))
    agg["ci"] = z * agg["sem"]
    return agg


def save_figure(filename: str):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {out_path}")


def clean_mitigation_order(df: pd.DataFrame):
    if "mitigation" not in df.columns:
        return []
    preferred = [
        "baseline",
        "augmentation",
        "label_smoothing",
        "mixup",
        "strong_weight_decay",
    ]
    present = list(df["mitigation"].astype(str).dropna().unique())
    ordered = [m for m in preferred if m in present]
    extras = sorted([m for m in present if m not in ordered])
    return ordered + extras


def sorted_ptrain_values(df: pd.DataFrame):
    if "p_train" not in df.columns:
        return []
    vals = pd.to_numeric(df["p_train"], errors="coerce").dropna().unique()
    return sorted(vals)


def preprocess_set_column(df: pd.DataFrame, set_candidates=("SET", "set", "emergence_epoch")):
    col = first_existing(df, set_candidates)
    if col is None:
        return None, None
    s = pd.to_numeric(df[col], errors="coerce")
    # Treat SET = -1 as "did not emerge" rather than a real epoch.
    s = s.mask(s < 0, np.nan)
    return col, s


def compute_continuous_set_from_epochs(df_epoch: pd.DataFrame, default_tau=0.10) -> pd.DataFrame:
    """
    Reconstruct a smoother SET directly from epoch curves.

    We linearly interpolate the threshold crossing time between epochs.
    If the very first logged epoch already crosses tau, we interpolate from
    an assumed epoch 0 with flip_rate 0.0 so fast-emerging runs can still be
    separated instead of all collapsing to SET = 1.
    """
    if df_epoch.empty or "run_name" not in df_epoch.columns:
        return pd.DataFrame(columns=["run_name", "SET"])

    tmp = df_epoch.copy()
    tmp["epoch"] = pd.to_numeric(tmp.get("epoch"), errors="coerce")
    tmp["flip_rate"] = pd.to_numeric(tmp.get("flip_rate"), errors="coerce")

    tau_col = first_existing(tmp, ["flip_tau"])
    if tau_col is None:
        tmp["_flip_tau"] = float(default_tau)
        tau_col = "_flip_tau"
    else:
        tmp[tau_col] = pd.to_numeric(tmp[tau_col], errors="coerce").fillna(float(default_tau))

    tmp = tmp.dropna(subset=["run_name", "epoch", "flip_rate"])
    if tmp.empty:
        return pd.DataFrame(columns=["run_name", "SET"])

    rows = []
    for run_name, group in tmp.groupby("run_name", sort=False):
        group = group.sort_values("epoch")
        epochs = group["epoch"].to_numpy(dtype=float)
        flip_rates = group["flip_rate"].to_numpy(dtype=float)
        taus = group[tau_col].to_numpy(dtype=float)

        set_value = np.nan
        prev_epoch = 0.0
        prev_flip = 0.0
        prev_tau = float(taus[0]) if len(taus) else float(default_tau)

        for epoch, flip_rate, tau in zip(epochs, flip_rates, taus):
            tau = float(tau) if np.isfinite(tau) else prev_tau
            crossed = flip_rate >= tau
            if crossed:
                denom = flip_rate - prev_flip
                if denom > 0:
                    frac = (tau - prev_flip) / denom
                    frac = float(np.clip(frac, 0.0, 1.0))
                    set_value = prev_epoch + frac * (epoch - prev_epoch)
                else:
                    set_value = epoch
                break
            prev_epoch = epoch
            prev_flip = flip_rate
            prev_tau = tau

        rows.append({"run_name": run_name, "SET": set_value})

    return pd.DataFrame(rows)


def merge_recomputed_set(df_final: pd.DataFrame, df_epoch: pd.DataFrame) -> pd.DataFrame:
    """
    Prefer a continuous, epoch-curve-derived SET when emergence curves exist.
    Falls back to the stored final-table SET if a run cannot be reconstructed.
    """
    if df_final.empty or df_epoch.empty or "run_name" not in df_final.columns:
        return df_final

    set_from_epochs = compute_continuous_set_from_epochs(df_epoch)
    if set_from_epochs.empty:
        return df_final

    merged = df_final.copy()
    legacy_set_col = first_existing(merged, ["SET", "set", "emergence_epoch"])
    if legacy_set_col is not None and legacy_set_col != "SET":
        merged["SET"] = pd.to_numeric(merged[legacy_set_col], errors="coerce")
    elif legacy_set_col is not None:
        merged["SET"] = pd.to_numeric(merged["SET"], errors="coerce")

    merged = merged.merge(
        set_from_epochs.rename(columns={"SET": "SET_recomputed"}),
        on="run_name",
        how="left",
    )
    merged["SET_legacy"] = merged.get("SET")
    merged["SET"] = merged["SET_recomputed"].combine_first(merged["SET"])
    recomputed_count = int(merged["SET_recomputed"].notna().sum())
    merged = merged.drop(columns=["SET_recomputed"])
    if recomputed_count:
        print(f"Using recomputed interpolated SET for {recomputed_count} run(s) based on emergence_curves.csv")
    return merged


def maybe_use_existing_conf90(df: pd.DataFrame, group_cols):
    """
    If a flip_rate_conf90 column already exists and is meaningful, aggregate it.
    Otherwise caller can compute CI from seeds.
    """
    conf_col = first_existing(df, ["flip_rate_conf90"])
    if conf_col is None:
        return pd.DataFrame()

    tmp = df[group_cols + [conf_col]].copy()
    tmp[conf_col] = pd.to_numeric(tmp[conf_col], errors="coerce")
    tmp = tmp.dropna()
    if tmp.empty:
        return pd.DataFrame()

    agg = (
        tmp.groupby(group_cols, as_index=False)[conf_col]
        .mean()
        .rename(columns={conf_col: "ci"})
    )
    return agg


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25)


def format_metric_label(ylabel, ci_level):
    return f"{ylabel} (mean +/- {int(ci_level * 100)}% CI)"


def grouped_metric_summary(df: pd.DataFrame, group_cols, value_candidates, ci_level=0.90):
    value_col, value = get_numeric(df, value_candidates)
    if value_col is None:
        return None, pd.DataFrame()

    tmp = df.copy()
    tmp["_metric_value"] = value
    tmp = tmp.dropna(subset=group_cols + ["_metric_value"])
    if tmp.empty:
        return value_col, pd.DataFrame()

    summary = grouped_summary(tmp, group_cols, "_metric_value", ci_level=ci_level)
    return value_col, summary


def plot_metric_vs_ptrain(
    df: pd.DataFrame,
    metric_candidates,
    title,
    ylabel,
    filename,
    ci_level=0.90,
    ylim=None,
    hline_zero=False,
):
    needed = ["p_train"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        print(f"SKIP ({filename}): missing {missing}")
        return

    tmp = df.copy()
    tmp["p_train"] = pd.to_numeric(tmp["p_train"], errors="coerce")

    hue_col = None
    if "mitigation" in tmp.columns and tmp["mitigation"].dropna().nunique() > 1:
        hue_col = "mitigation"
        tmp["mitigation"] = tmp["mitigation"].astype(str)

    group_cols = ["p_train"] + ([hue_col] if hue_col else [])
    _, summary = grouped_metric_summary(tmp, group_cols, metric_candidates, ci_level=ci_level)
    if summary.empty:
        print(f"SKIP ({filename}): no valid rows for {metric_candidates}")
        return

    summary = summary.sort_values(group_cols)
    plt.figure(figsize=(9, 6))
    ax = plt.gca()

    if hue_col:
        for mitigation in clean_mitigation_order(tmp):
            sub = summary[summary[hue_col] == mitigation].sort_values("p_train")
            if sub.empty:
                continue
            x = sub["p_train"].to_numpy(dtype=float)
            y = sub["mean"].to_numpy(dtype=float)
            ci = sub["ci"].fillna(0.0).to_numpy(dtype=float)
            ax.plot(x, y, marker="o", linewidth=2, label=mitigation)
            ax.fill_between(x, y - ci, y + ci, alpha=0.18)
        ax.legend(title="Mitigation", frameon=True)
    else:
        x = summary["p_train"].to_numpy(dtype=float)
        y = summary["mean"].to_numpy(dtype=float)
        ci = summary["ci"].fillna(0.0).to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.2, color="#1f77b4")
        ax.fill_between(x, y - ci, y + ci, alpha=0.18, color="#1f77b4")

    if hline_zero:
        ax.axhline(0.0, linestyle="--", linewidth=1, color="black", alpha=0.6)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_title(title)
    ax.set_xlabel("Training injection probability (p_train)")
    ax.set_ylabel(format_metric_label(ylabel, ci_level))
    style_axes(ax)
    save_figure(filename)


def plot_fliprate_vs_epoch_grouped_by_ptrain(df_epoch: pd.DataFrame, ci_level=0.90):
    needed = ["epoch", "p_train", "flip_rate"]
    missing = [col for col in needed if col not in df_epoch.columns]
    if missing:
        print(f"SKIP (flip_rate_vs_epoch_grouped_by_p_train.png): missing {missing}")
        return

    tmp = df_epoch.copy()
    tmp["epoch"] = pd.to_numeric(tmp["epoch"], errors="coerce")
    tmp["p_train"] = pd.to_numeric(tmp["p_train"], errors="coerce")
    tmp["flip_rate"] = pd.to_numeric(tmp["flip_rate"], errors="coerce")
    tmp = tmp.dropna(subset=["epoch", "p_train", "flip_rate"])
    if tmp.empty:
        print("SKIP (flip_rate_vs_epoch_grouped_by_p_train.png): no valid rows")
        return

    summary = grouped_summary(tmp, ["p_train", "epoch"], "flip_rate", ci_level=ci_level)
    if summary.empty:
        print("SKIP (flip_rate_vs_epoch_grouped_by_p_train.png): no aggregate rows")
        return

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    cmap = plt.get_cmap("viridis")
    p_values = sorted(summary["p_train"].dropna().unique())

    for idx, p_value in enumerate(p_values):
        sub = summary[summary["p_train"] == p_value].sort_values("epoch")
        x = sub["epoch"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        ci = sub["ci"].fillna(0.0).to_numpy(dtype=float)
        color = cmap(idx / max(len(p_values) - 1, 1))
        ax.plot(x, y, marker="o", linewidth=2, label=f"p_train = {p_value:g}", color=color)
        ax.fill_between(x, y - ci, y + ci, alpha=0.16, color=color)

    ax.set_title("Shortcut emergence over training epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(format_metric_label("Flip rate", ci_level))
    ax.set_ylim(0.0, 1.05)
    ax.legend(title="Training injection", ncol=2, frameon=True)
    style_axes(ax)
    save_figure("flip_rate_vs_epoch_grouped_by_p_train.png")


def plot_metric_vs_mitigation(
    df: pd.DataFrame,
    metric_candidates,
    title,
    ylabel,
    filename,
    ci_level=0.90,
    treat_negative_as_nan=False,
):
    if "mitigation" not in df.columns:
        print(f"SKIP ({filename}): missing ['mitigation']")
        return

    tmp = df.copy()
    tmp["mitigation"] = tmp["mitigation"].astype(str)
    metric_col, metric = get_numeric(tmp, metric_candidates)
    if metric_col is None:
        print(f"SKIP ({filename}): missing {metric_candidates}")
        return

    tmp["_metric_value"] = metric
    if treat_negative_as_nan:
        tmp.loc[tmp["_metric_value"] < 0, "_metric_value"] = np.nan
    tmp = tmp.dropna(subset=["mitigation", "_metric_value"])
    if tmp.empty:
        print(f"SKIP ({filename}): no valid rows")
        return

    summary = grouped_summary(tmp, ["mitigation"], "_metric_value", ci_level=ci_level)
    if summary.empty:
        print(f"SKIP ({filename}): no aggregate rows")
        return

    mit_order = clean_mitigation_order(tmp)
    summary["mitigation"] = pd.Categorical(summary["mitigation"], categories=mit_order, ordered=True)
    summary = summary.sort_values("mitigation")

    plt.figure(figsize=(9, 6))
    ax = plt.gca()
    x = np.arange(len(summary))
    y = summary["mean"].to_numpy(dtype=float)
    ci = summary["ci"].fillna(0.0).to_numpy(dtype=float)

    bars = ax.bar(x, y, yerr=ci, capsize=4, width=0.72, color="#4C78A8", edgecolor="black", linewidth=0.5)
    for bar in bars:
        bar.set_alpha(0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(summary["mitigation"], rotation=20, ha="right")
    ax.set_title(title)
    ax.set_xlabel("Mitigation strategy")
    ax.set_ylabel(format_metric_label(ylabel, ci_level))
    style_axes(ax)
    save_figure(filename)


# -----------------------------------------------------------------------------
# Original-style overview plots (kept, but improved)
# -----------------------------------------------------------------------------
def plot_metric_vs_ptrain_overview(
    df: pd.DataFrame,
    metric_candidates,
    title,
    ylabel,
    filename,
    ylim=None,
    hline_zero=False,
    ci_level=0.90,
):
    p_col, p = get_numeric(df, ["p_train"])
    metric_col, y = get_numeric(df, metric_candidates)

    if p_col is None or metric_col is None:
        print(f"SKIP ({filename}): missing p_train or {metric_candidates}")
        return

    tmp = pd.DataFrame({"p_train": p, "metric": y}).dropna()
    if tmp.empty:
        print(f"SKIP ({filename}): no valid rows")
        return

    agg = grouped_summary(tmp, ["p_train"], "metric", ci_level=ci_level)
    if agg.empty:
        print(f"SKIP ({filename}): no aggregate rows")
        return

    agg = agg.sort_values("p_train")

    plt.figure(figsize=(9, 6))
    plt.errorbar(
        agg["p_train"],
        agg["mean"],
        yerr=agg["ci"],
        marker="o",
        linewidth=2,
        capsize=4,
    )

    if hline_zero:
        plt.axhline(0.0, linestyle="--", linewidth=1)

    if ylim is not None:
        plt.ylim(*ylim)

    plt.title(title)
    plt.xlabel("Training injection probability (p_train)")
    plt.ylabel(f"{ylabel} (mean ± {int(ci_level * 100)}% CI)")
    save_figure(filename)


# -----------------------------------------------------------------------------
# Main project-aligned plots
# -----------------------------------------------------------------------------
def plot_fliprate_vs_epoch_by_ptrain_and_mitigation(df_epoch: pd.DataFrame, ci_level=0.90):
    needed = ["mitigation", "p_train", "epoch", "flip_rate"]
    missing = [c for c in needed if c not in df_epoch.columns]
    if missing:
        print(f"SKIP (flip_rate_vs_epoch_by_ptrain_and_mitigation.png): missing {missing}")
        return

    tmp = df_epoch.copy()
    tmp["p_train"] = pd.to_numeric(tmp["p_train"], errors="coerce")
    tmp["epoch"] = pd.to_numeric(tmp["epoch"], errors="coerce")
    tmp["flip_rate"] = pd.to_numeric(tmp["flip_rate"], errors="coerce")
    tmp["mitigation"] = tmp["mitigation"].astype(str)
    tmp = tmp.dropna(subset=["p_train", "epoch", "flip_rate", "mitigation"])

    if tmp.empty:
        print("SKIP (flip_rate_vs_epoch_by_ptrain_and_mitigation.png): no valid rows")
        return

    summary = grouped_summary(
        tmp,
        ["p_train", "mitigation", "epoch"],
        "flip_rate",
        ci_level=ci_level,
    )

    # If provided flip_rate_conf90 seems available, use its grouped mean as the band.
    existing_conf = maybe_use_existing_conf90(tmp, ["p_train", "mitigation", "epoch"])
    if not existing_conf.empty:
        summary = summary.drop(columns=["ci"], errors="ignore").merge(
            existing_conf,
            on=["p_train", "mitigation", "epoch"],
            how="left"
        )
        summary["ci"] = summary["ci"].fillna(0.0)

    p_vals = sorted_ptrain_values(tmp)
    mit_order = clean_mitigation_order(tmp)

    if not p_vals or not mit_order:
        print("SKIP (flip_rate_vs_epoch_by_ptrain_and_mitigation.png): insufficient groups")
        return

    n_panels = len(p_vals)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(6 * n_panels, 5),
        sharey=True
    )

    if n_panels == 1:
        axes = [axes]

    for ax, p_val in zip(axes, p_vals):
        sub_p = summary[summary["p_train"] == p_val].sort_values(["mitigation", "epoch"])
        for mit in mit_order:
            sub = sub_p[sub_p["mitigation"] == mit].sort_values("epoch")
            if sub.empty:
                continue

            x = sub["epoch"].to_numpy(dtype=float)
            y = sub["mean"].to_numpy(dtype=float)
            ci = sub["ci"].fillna(0.0).to_numpy(dtype=float)

            ax.plot(x, y, marker="o", linewidth=1.8, label=mit)
            ax.fill_between(x, y - ci, y + ci, alpha=0.18)

        ax.set_title(f"p_train = {p_val:g}")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(f"Flip rate (mean ± {int(ci_level * 100)}% CI)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, title="Mitigation", loc="upper center", ncol=min(len(labels), 5))
    fig.suptitle("Shortcut Emergence Curves by p_train and Mitigation", y=1.03)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "flip_rate_vs_epoch_by_ptrain_and_mitigation.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {PLOTS_DIR / 'flip_rate_vs_epoch_by_ptrain_and_mitigation.png'}")


def plot_metric_vs_mitigation_by_ptrain(
    df: pd.DataFrame,
    metric_candidates,
    title,
    ylabel,
    filename,
    ci_level=0.90,
    hline_zero=False,
    ylim=None,
    treat_negative_as_nan=False,
):
    mit_col = first_existing(df, ["mitigation"])
    p_col, p = get_numeric(df, ["p_train"])
    metric_col, metric = get_numeric(df, metric_candidates)

    if mit_col is None or p_col is None or metric_col is None:
        print(f"SKIP ({filename}): missing mitigation, p_train, or {metric_candidates}")
        return

    tmp = pd.DataFrame({
        "mitigation": df[mit_col].astype(str),
        "p_train": p,
        "metric": metric,
    }).dropna()

    if treat_negative_as_nan:
        tmp.loc[tmp["metric"] < 0, "metric"] = np.nan
        tmp = tmp.dropna()

    if tmp.empty:
        print(f"SKIP ({filename}): no valid rows")
        return

    summary = grouped_summary(tmp, ["p_train", "mitigation"], "metric", ci_level=ci_level)
    if summary.empty:
        print(f"SKIP ({filename}): no aggregate rows")
        return

    p_vals = sorted(summary["p_train"].unique())
    mit_order = clean_mitigation_order(tmp)

    n_panels = len(p_vals)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(6 * n_panels, 5),
        sharey=True
    )

    if n_panels == 1:
        axes = [axes]

    for ax, p_val in zip(axes, p_vals):
        sub = summary[summary["p_train"] == p_val].copy()
        sub["mitigation"] = pd.Categorical(sub["mitigation"], categories=mit_order, ordered=True)
        sub = sub.sort_values("mitigation")

        x = np.arange(len(sub))
        y = sub["mean"].to_numpy(dtype=float)
        ci = sub["ci"].fillna(0.0).to_numpy(dtype=float)

        ax.bar(x, y, yerr=ci, capsize=4, width=0.75)
        if hline_zero:
            ax.axhline(0.0, linestyle="--", linewidth=1)

        if ylim is not None:
            ax.set_ylim(*ylim)

        ax.set_title(f"p_train = {p_val:g}")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["mitigation"], rotation=30, ha="right")
        ax.set_xlabel("Mitigation")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel(f"{ylabel} (mean ± {int(ci_level * 100)}% CI)")
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {PLOTS_DIR / filename}")


def plot_heatmap_metric_by_mitigation_and_ptrain(
    df: pd.DataFrame,
    metric_candidates,
    title,
    cbar_label,
    filename,
    treat_negative_as_nan=False,
):
    mit_col = first_existing(df, ["mitigation"])
    p_col, p = get_numeric(df, ["p_train"])
    metric_col, metric = get_numeric(df, metric_candidates)

    if mit_col is None or p_col is None or metric_col is None:
        print(f"SKIP ({filename}): missing mitigation, p_train, or {metric_candidates}")
        return

    tmp = pd.DataFrame({
        "mitigation": df[mit_col].astype(str),
        "p_train": p,
        "metric": metric,
    }).dropna()

    if treat_negative_as_nan:
        tmp.loc[tmp["metric"] < 0, "metric"] = np.nan
        tmp = tmp.dropna()

    if tmp.empty:
        print(f"SKIP ({filename}): no valid rows")
        return

    pivot = tmp.pivot_table(
        values="metric",
        index="mitigation",
        columns="p_train",
        aggfunc="mean"
    )

    mit_order = clean_mitigation_order(tmp)
    p_vals = sorted(pivot.columns.tolist())

    pivot = pivot.reindex(index=[m for m in mit_order if m in pivot.index], columns=p_vals)

    plt.figure(figsize=(8, 6))
    im = plt.imshow(pivot.to_numpy(dtype=float), aspect="auto")
    plt.colorbar(im, label=cbar_label)

    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), [f"{v:g}" for v in pivot.columns])

    plt.xlabel("p_train")
    plt.ylabel("Mitigation")
    plt.title(title)
    save_figure(filename)


def plot_tradeoff_clean_auc_vs_reliance(
    df: pd.DataFrame,
    reliance_metric_candidates,
    title,
    ylabel,
    filename,
):
    mit_col = first_existing(df, ["mitigation"])
    p_col, p = get_numeric(df, ["p_train"])
    auc_col, clean_auc = get_numeric(df, ["clean_auc"])
    rel_col, reliance = get_numeric(df, reliance_metric_candidates)

    if mit_col is None or p_col is None or auc_col is None or rel_col is None:
        print(f"SKIP ({filename}): missing mitigation, p_train, clean_auc, or {reliance_metric_candidates}")
        return

    tmp = pd.DataFrame({
        "mitigation": df[mit_col].astype(str),
        "p_train": p,
        "clean_auc": clean_auc,
        "reliance": reliance,
    }).dropna()

    if tmp.empty:
        print(f"SKIP ({filename}): no valid rows")
        return

    summary = (
        tmp.groupby(["mitigation", "p_train"], as_index=False)
        .agg(clean_auc=("clean_auc", "mean"), reliance=("reliance", "mean"))
    )

    plt.figure(figsize=(8, 6))
    for _, row in summary.iterrows():
        plt.scatter(row["clean_auc"], row["reliance"], s=90)
        plt.annotate(
            f"{row['mitigation']}\np={row['p_train']:g}",
            (row["clean_auc"], row["reliance"]),
            textcoords="offset points",
            xytext=(5, 5),
        )

    plt.xlabel("Clean AUC")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    save_figure(filename)


def plot_risk_heatmap(df_scored: pd.DataFrame):
    required = ["dataset_name", "model_name", "risk_score"]
    missing = [col for col in required if col not in df_scored.columns]
    if missing:
        print(f"SKIP (risk_heatmap_dataset_x_model.png): missing {missing}")
        return

    tmp = df_scored.copy()
    tmp["risk_score"] = pd.to_numeric(tmp["risk_score"], errors="coerce")
    tmp["dataset_name"] = tmp["dataset_name"].astype(str)
    tmp["model_name"] = tmp["model_name"].astype(str)
    tmp = tmp.dropna(subset=["dataset_name", "model_name", "risk_score"])
    if tmp.empty:
        print("SKIP (risk_heatmap_dataset_x_model.png): no valid rows")
        return

    pivot = tmp.pivot_table(
        index="dataset_name",
        columns="model_name",
        values="risk_score",
        aggfunc="mean",
    ).sort_index(axis=0).sort_index(axis=1)

    if pivot.empty:
        print("SKIP (risk_heatmap_dataset_x_model.png): no aggregate rows")
        return

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(pivot.columns)), max(4, 1.2 * len(pivot.index))))
    image = ax.imshow(pivot.to_numpy(dtype=float), vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Mean risk score")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Shortcut risk score by dataset and model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset")

    values = pivot.to_numpy(dtype=float)
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            ax.text(
                col_idx,
                row_idx,
                f"{values[row_idx, col_idx]:.2f}",
                ha="center",
                va="center",
                color="black",
            )

    save_figure("risk_heatmap_dataset_x_model.png")


def plot_risk_decomposition(df_scored: pd.DataFrame):
    required = ["dataset_name", "model_name", "speed_score", "strength_score"]
    missing = [col for col in required if col not in df_scored.columns]
    if missing:
        print(f"SKIP (risk_decomposition_speed_vs_strength.png): missing {missing}")
        return

    tmp = df_scored.copy()
    tmp["speed_score"] = pd.to_numeric(tmp["speed_score"], errors="coerce")
    tmp["strength_score"] = pd.to_numeric(tmp["strength_score"], errors="coerce")
    tmp["dataset_name"] = tmp["dataset_name"].astype(str)
    tmp["model_name"] = tmp["model_name"].astype(str)
    tmp = tmp.dropna(subset=["dataset_name", "model_name", "speed_score", "strength_score"])
    if tmp.empty:
        print("SKIP (risk_decomposition_speed_vs_strength.png): no valid rows")
        return

    summary = (
        tmp.groupby(["dataset_name", "model_name"], as_index=False)[["speed_score", "strength_score"]]
        .mean()
        .sort_values(["dataset_name", "model_name"])
    )
    if summary.empty:
        print("SKIP (risk_decomposition_speed_vs_strength.png): no aggregate rows")
        return

    labels = [f"{row.dataset_name}\n{row.model_name}" for row in summary.itertuples(index=False)]
    x = np.arange(len(summary))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(summary)), 6))
    ax.bar(x - width / 2, summary["speed_score"].to_numpy(dtype=float), width=width, color="#d62728", label="Speed")
    ax.bar(x + width / 2, summary["strength_score"].to_numpy(dtype=float), width=width, color="#1f77b4", label="Strength")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score component")
    ax.set_title("Risk score decomposition: adoption speed vs dependence strength")
    ax.legend(frameon=True)
    style_axes(ax)
    save_figure("risk_decomposition_speed_vs_strength.png")


# -----------------------------------------------------------------------------
# Secondary plots kept from your original intent
# -----------------------------------------------------------------------------
def plot_fliprate_vs_epoch_pooled_by_ptrain(df_epoch: pd.DataFrame, ci_level=0.90):
    p_col, p = get_numeric(df_epoch, ["p_train"])
    e_col, epoch = get_numeric(df_epoch, ["epoch"])
    f_col, flip_rate = get_numeric(df_epoch, ["flip_rate"])

    if p_col is None or e_col is None or f_col is None:
        print("SKIP (flip_rate_vs_epoch_by_p_train_pooled.png): missing p_train/epoch/flip_rate")
        return

    tmp = pd.DataFrame({"p_train": p, "epoch": epoch, "flip_rate": flip_rate}).dropna()
    if tmp.empty:
        print("SKIP (flip_rate_vs_epoch_by_p_train_pooled.png): no valid rows")
        return

    agg = grouped_summary(tmp, ["p_train", "epoch"], "flip_rate", ci_level=ci_level)
    if agg.empty:
        print("SKIP (flip_rate_vs_epoch_by_p_train_pooled.png): no aggregate rows")
        return

    plt.figure(figsize=(10, 6))
    for p_val in sorted(agg["p_train"].unique()):
        sub = agg[agg["p_train"] == p_val].sort_values("epoch")
        x = sub["epoch"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        ci = sub["ci"].fillna(0.0).to_numpy(dtype=float)

        plt.plot(x, y, marker="o", linewidth=1.8, label=f"p_train={p_val:g}")
        plt.fill_between(x, y - ci, y + ci, alpha=0.18)

    plt.title("Flip Rate vs Epoch (Pooled Across Mitigations)")
    plt.xlabel("Epoch")
    plt.ylabel(f"Flip rate (mean ± {int(ci_level * 100)}% CI)")
    plt.ylim(0.0, 1.05)
    plt.legend(title="Condition", ncol=2, fontsize=9)
    save_figure("flip_rate_vs_epoch_by_p_train_pooled.png")


def plot_fliprate_epoch_by_mitigation_pooled(df_epoch: pd.DataFrame, ci_level=0.90):
    needed = ["mitigation", "epoch", "flip_rate"]
    missing = [c for c in needed if c not in df_epoch.columns]
    if missing:
        print(f"SKIP (fliprate_epoch_by_mitigation_pooled.png): missing {missing}")
        return

    tmp = df_epoch.copy()
    tmp["epoch"] = pd.to_numeric(tmp["epoch"], errors="coerce")
    tmp["flip_rate"] = pd.to_numeric(tmp["flip_rate"], errors="coerce")
    tmp["mitigation"] = tmp["mitigation"].astype(str)
    tmp = tmp.dropna(subset=["epoch", "flip_rate", "mitigation"])

    if tmp.empty:
        print("SKIP (fliprate_epoch_by_mitigation_pooled.png): no valid rows")
        return

    agg = grouped_summary(tmp, ["mitigation", "epoch"], "flip_rate", ci_level=ci_level)
    mit_order = clean_mitigation_order(tmp)

    plt.figure(figsize=(10, 6))
    for mit in mit_order:
        sub = agg[agg["mitigation"] == mit].sort_values("epoch")
        if sub.empty:
            continue
        x = sub["epoch"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        ci = sub["ci"].fillna(0.0).to_numpy(dtype=float)

        plt.plot(x, y, marker="o", linewidth=1.8, label=mit)
        plt.fill_between(x, y - ci, y + ci, alpha=0.18)

    plt.xlabel("Epoch")
    plt.ylabel(f"Flip rate (mean ± {int(ci_level * 100)}% CI)")
    plt.title("Shortcut Emergence by Mitigation Strategy (Pooled Across p_train)")
    plt.ylim(0.0, 1.05)
    plt.legend()
    save_figure("fliprate_epoch_by_mitigation_pooled.png")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    final_path = FINAL_PATH if FINAL_PATH.exists() else LEGACY_FINAL_PATH
    df_final = dedupe_final_runs(load_csv(final_path))
    df_epoch = load_csv(EPOCH_PATH)
    df_final = merge_recomputed_set(df_final, df_epoch)

    if df_final.empty and df_epoch.empty:
        print("No input CSV files found. Nothing to plot.")
        return

    if not df_final.empty:
        # Core p_train plots with mitigation-aware grouping when available.
        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["delta_flip_auc", "d_flip_auc"],
            title="Shortcut sensitivity measured by delta flip AUC",
            ylabel="Delta flip AUC (matched - flipped)",
            filename="delta_flip_auc_vs_p_train.png",
            hline_zero=True,
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["flip_rate"],
            title="Shortcut reliance vs training injection probability",
            ylabel="Flip rate",
            filename="flip_rate_vs_p_train.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["cue_effect_size"],
            title="Cue effect size vs training injection probability",
            ylabel="Cue effect size",
            filename="cue_effect_size_vs_p_train.png",
            hline_zero=True,
        )

        plot_metric_vs_mitigation(
            df=df_final,
            metric_candidates=["SET", "set", "emergence_epoch"],
            title="Shortcut emergence time across mitigation strategies",
            ylabel="SET (interpolated epoch)",
            filename="set_vs_mitigation_strategy.png",
            treat_negative_as_nan=True,
        )

        plot_metric_vs_mitigation(
            df=df_final,
            metric_candidates=["AURC", "aurc"],
            title="Cumulative shortcut reliance across mitigation strategies",
            ylabel="AURC",
            filename="aurc_vs_mitigation_strategy.png",
        )

        # Additional shortcut-reliance summaries already supported by the data.
        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["prob_shift"],
            title="Probability shift vs training injection probability",
            ylabel="Probability shift",
            filename="prob_shift_vs_p_train.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["signed_shift"],
            title="Signed true-class confidence shift vs training injection probability",
            ylabel="Signed shift",
            filename="signed_shift_vs_p_train.png",
            hline_zero=True,
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["cue_consistency"],
            title="Cue consistency vs training injection probability",
            ylabel="Cue consistency",
            filename="cue_consistency_vs_p_train.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["clean_auc"],
            title="Clean AUC vs training injection probability",
            ylabel="Clean AUC",
            filename="clean_auc_vs_p_train.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["matched_auc"],
            title="Matched-cue AUC vs training injection probability",
            ylabel="Matched AUC",
            filename="matched_auc_vs_p_train.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_ptrain(
            df=df_final,
            metric_candidates=["flipped_auc"],
            title="Flipped-cue AUC vs training injection probability",
            ylabel="Flipped AUC",
            filename="flipped_auc_vs_p_train.png",
            ylim=(0.0, 1.05),
        )

        # Original pooled-over-mitigation views.
        plot_metric_vs_ptrain_overview(
            df=df_final,
            metric_candidates=["delta_flip_auc", "d_flip_auc"],
            title="Pooled delta flip AUC vs training injection probability",
            ylabel="Delta flip AUC (matched - flipped)",
            filename="delta_flip_auc_vs_p_train_overview.png",
            hline_zero=True,
        )

        plot_metric_vs_ptrain_overview(
            df=df_final,
            metric_candidates=["flip_rate"],
            title="Pooled flip rate vs training injection probability",
            ylabel="Flip rate",
            filename="flip_rate_vs_p_train_overview.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_ptrain_overview(
            df=df_final,
            metric_candidates=["cue_effect_size"],
            title="Pooled cue effect size vs training injection probability",
            ylabel="Cue effect size",
            filename="cue_effect_size_vs_p_train_overview.png",
            hline_zero=True,
        )

        # Mitigation comparisons within each p_train.
        plot_metric_vs_mitigation_by_ptrain(
            df=df_final,
            metric_candidates=["delta_flip_auc", "d_flip_auc"],
            title="Delta flip AUC by mitigation within each p_train",
            ylabel="Delta flip AUC (matched - flipped)",
            filename="delta_flip_auc_vs_mitigation_by_ptrain.png",
            hline_zero=True,
        )

        plot_metric_vs_mitigation_by_ptrain(
            df=df_final,
            metric_candidates=["flip_rate"],
            title="Flip rate by mitigation within each p_train",
            ylabel="Flip rate",
            filename="flip_rate_vs_mitigation_by_ptrain.png",
            ylim=(0.0, 1.05),
        )

        plot_metric_vs_mitigation_by_ptrain(
            df=df_final,
            metric_candidates=["cue_effect_size"],
            title="Cue effect size by mitigation within each p_train",
            ylabel="Cue effect size",
            filename="cue_effect_size_vs_mitigation_by_ptrain.png",
            hline_zero=True,
        )

        plot_metric_vs_mitigation_by_ptrain(
            df=df_final,
            metric_candidates=["SET", "set", "emergence_epoch"],
            title="SET by mitigation within each p_train",
            ylabel="SET (interpolated epoch)",
            filename="set_vs_mitigation_by_ptrain.png",
            treat_negative_as_nan=True,
        )

        plot_metric_vs_mitigation_by_ptrain(
            df=df_final,
            metric_candidates=["AURC", "aurc"],
            title="AURC by mitigation within each p_train",
            ylabel="AURC",
            filename="aurc_vs_mitigation_by_ptrain.png",
        )

        # Heatmaps for quick condition-level scanning.
        plot_heatmap_metric_by_mitigation_and_ptrain(
            df=df_final,
            metric_candidates=["delta_flip_auc", "d_flip_auc"],
            title="Heatmap of delta flip AUC by mitigation and p_train",
            cbar_label="Delta flip AUC",
            filename="heatmap_delta_flip_auc_by_mitigation_and_ptrain.png",
        )

        plot_heatmap_metric_by_mitigation_and_ptrain(
            df=df_final,
            metric_candidates=["flip_rate"],
            title="Heatmap of flip rate by mitigation and p_train",
            cbar_label="Flip rate",
            filename="heatmap_flip_rate_by_mitigation_and_ptrain.png",
        )

        plot_heatmap_metric_by_mitigation_and_ptrain(
            df=df_final,
            metric_candidates=["cue_effect_size"],
            title="Heatmap of cue effect size by mitigation and p_train",
            cbar_label="Cue effect size",
            filename="heatmap_cue_effect_size_by_mitigation_and_ptrain.png",
        )

        plot_heatmap_metric_by_mitigation_and_ptrain(
            df=df_final,
            metric_candidates=["SET", "set", "emergence_epoch"],
            title="Heatmap of SET by mitigation and p_train",
            cbar_label="SET (interpolated epoch)",
            filename="heatmap_set_by_mitigation_and_ptrain.png",
            treat_negative_as_nan=True,
        )

        plot_heatmap_metric_by_mitigation_and_ptrain(
            df=df_final,
            metric_candidates=["AURC", "aurc"],
            title="Heatmap of AURC by mitigation and p_train",
            cbar_label="AURC",
            filename="heatmap_aurc_by_mitigation_and_ptrain.png",
        )

        # Performance vs shortcut-reliance tradeoff views.
        plot_tradeoff_clean_auc_vs_reliance(
            df=df_final,
            reliance_metric_candidates=["flip_rate"],
            title="Tradeoff between clean performance and flip-rate shortcut reliance",
            ylabel="Flip rate",
            filename="tradeoff_clean_auc_vs_flip_rate.png",
        )

        plot_tradeoff_clean_auc_vs_reliance(
            df=df_final,
            reliance_metric_candidates=["delta_flip_auc", "d_flip_auc"],
            title="Tradeoff between clean performance and delta flip AUC",
            ylabel="Delta flip AUC",
            filename="tradeoff_clean_auc_vs_delta_flip_auc.png",
        )

        plot_tradeoff_clean_auc_vs_reliance(
            df=df_final,
            reliance_metric_candidates=["cue_effect_size"],
            title="Tradeoff between clean performance and cue effect size",
            ylabel="Cue effect size",
            filename="tradeoff_clean_auc_vs_cue_effect_size.png",
        )

    if not df_epoch.empty:
        plot_fliprate_vs_epoch_grouped_by_ptrain(df_epoch)
        plot_fliprate_vs_epoch_by_ptrain_and_mitigation(df_epoch)
        plot_fliprate_vs_epoch_pooled_by_ptrain(df_epoch)
        plot_fliprate_epoch_by_mitigation_pooled(df_epoch)
    else:
        print("SKIP epoch plots: emergence_curves.csv not found or empty")

    risk_scores_path = DIR_OUTPUT / "risk_scores.csv"
    if risk_scores_path.exists():
        df_risk = load_csv(risk_scores_path)
        if not df_risk.empty:
            plot_risk_heatmap(df_risk)
            plot_risk_decomposition(df_risk)
    else:
        print("SKIP risk plots: run score_risks.py first")

    print("Done.")


if __name__ == "__main__":
    main()
