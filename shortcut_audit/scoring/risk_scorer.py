from pathlib import Path

import pandas as pd


EPOCHS = 12
W1 = 0.5
W2 = 0.5
V1 = 0.25
V2 = 0.25
V3 = 0.25
V4 = 0.25


def _safe_norm(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    max_value = float(series.max()) if len(series) else 0.0
    if max_value <= 0:
        return pd.Series(0.0, index=series.index, dtype=float)
    return series / max_value


def compute_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    numeric_cols = [
        "SET",
        "susceptibility_slope",
        "delta_flip_auc",
        "flip_rate",
        "cue_effect_size",
        "prob_shift",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    set_norm = (df["SET"].where(df["SET"] > 0, 1.0) / EPOCHS).clip(0, 1)
    slope_norm = _safe_norm(df["susceptibility_slope"].clip(lower=0))
    df["speed_score"] = (W1 * (1 - set_norm) + W2 * slope_norm).clip(0, 1)

    delta_flip_auc = df["delta_flip_auc"].fillna(0).clip(0, 1)
    flip_rate = df["flip_rate"].fillna(0).clip(0, 1)
    cue_effect_size_norm = _safe_norm(df["cue_effect_size"].fillna(0).clip(lower=0))
    prob_shift_norm = _safe_norm(df["prob_shift"].fillna(0).clip(lower=0))
    df["strength_score"] = (
        V1 * delta_flip_auc
        + V2 * flip_rate
        + V3 * cue_effect_size_norm
        + V4 * prob_shift_norm
    ).clip(0, 1)

    df["risk_score"] = (df["speed_score"] * df["strength_score"]).clip(0, 1)
    return df


def aggregate_risk(df: pd.DataFrame) -> dict:
    score_cols = ["speed_score", "strength_score", "risk_score"]
    dataset_risk = df.groupby("dataset_name")[score_cols].agg(["mean", "std", "count"])
    model_risk = df.groupby("model_name")[score_cols].agg(["mean", "std", "count"])
    return {
        "dataset_risk": dataset_risk,
        "model_risk": model_risk,
    }


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.columns = [
        "_".join(str(part) for part in col if str(part))
        if isinstance(col, tuple)
        else str(col)
        for col in out.columns
    ]
    return out.reset_index()


def _dedupe_final_runs(df: pd.DataFrame) -> pd.DataFrame:
    if "run_name" not in df.columns:
        return df
    tmp = df.copy()
    if "timestamp" in tmp.columns:
        tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
        tmp = tmp.sort_values(["run_name", "timestamp"], na_position="last")
    return tmp.drop_duplicates(subset=["run_name"], keep="last")


def run_scorer(
    results_path="output/experiment_results.csv",
    out_path="output/risk_scores.csv",
    summary_path="output/risk_summary.csv",
):
    results_path = Path(results_path)
    out_path = Path(out_path)
    summary_path = Path(summary_path)
    legacy_results_path = Path("output/results_crc_border.csv")

    if not results_path.exists() and legacy_results_path.exists():
        results_path = legacy_results_path
    if not results_path.exists():
        print(f"No results CSV found at {results_path} or {legacy_results_path}. Nothing to score.")
        return

    try:
        df = pd.read_csv(results_path)
    except pd.errors.ParserError:
        df = pd.read_csv(results_path, on_bad_lines="skip")

    if df.empty:
        raise ValueError(f"No valid rows could be read from {results_path}.")

    total_lines = sum(1 for _ in results_path.open("r", encoding="utf-8")) - 1
    skipped_rows = max(total_lines - len(df), 0)
    df = _dedupe_final_runs(df)
    scored = compute_risk_scores(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_path, index=False)

    summary = aggregate_risk(scored)
    dataset_summary = _flatten_columns(summary["dataset_risk"])
    dataset_summary.insert(0, "group_type", "dataset")
    model_summary = _flatten_columns(summary["model_risk"])
    model_summary.insert(0, "group_type", "model")
    combined_summary = pd.concat([dataset_summary, model_summary], ignore_index=True, sort=False)
    combined_summary.to_csv(summary_path, index=False)

    print("dataset_risk")
    print(dataset_summary.to_string(index=False))
    print()
    print("model_risk")
    print(model_summary.to_string(index=False))
    if skipped_rows:
        print()
        print(f"Skipped {skipped_rows} malformed row(s) while reading {results_path}.")


if __name__ == "__main__":
    run_scorer()
