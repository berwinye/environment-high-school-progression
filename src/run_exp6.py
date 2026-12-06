from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


EXP6_DIR = Path(__file__).resolve().parent
EXP3_DIR = EXP6_DIR
EXP5_DIR = EXP6_DIR
sys.path.insert(0, str(EXP3_DIR))

import run_exp3  # noqa: E402


MAIN_TARGETS = ["LevelZ", "FutureLevel2Z", "PctDeltaZ"]
MASK_RATES = [0.1, 0.2, 0.3, 0.5]
SEEDS_STAGE_D = list(range(2026062300, 2026062305))
BASE_SEED = 2026062500

REGRESSION_SPECS = [
    ("RawLevel", "OutcomeValue", False),
    ("LevelZ", "OutcomeValue", True),
    ("RawDelta", "Delta", False),
    ("DeltaZ", "Delta", True),
    ("PctDelta", "PctDelta", False),
    ("PctDeltaZ", "PctDelta", True),
    ("CumulativeDelta3", "CumulativeDelta3", False),
    ("CumulativeDelta3Z", "CumulativeDelta3", True),
    ("FutureLevel2", "FutureLevel2", False),
    ("FutureLevel2Z", "FutureLevel2", True),
    ("FutureDelta2", "FutureDelta2", False),
    ("FutureDelta2Z", "FutureDelta2", True),
]
CLASSIFICATION_SPECS = [
    ("TrendUp", "TrendUp"),
    ("MultiClassTrend", "MultiClassTrend"),
    ("TrendMagnitude", "TrendMagnitude"),
]
TARGET_ORDER = [name for name, _, _ in REGRESSION_SPECS] + [name for name, _ in CLASSIFICATION_SPECS]


def read_designs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    windows = pd.read_csv(EXP6_DIR / "window_design.csv")
    inertia = pd.read_csv(EXP6_DIR / "inertia_design.csv").fillna("")
    rec = pd.read_csv(EXP6_DIR / "recommended_combinations.csv")
    return windows, inertia, rec


def ensure_dirs() -> None:
    for name in ["outputs_stage_a", "outputs_stage_b", "outputs_stage_c", "outputs_stage_d"]:
        (EXP6_DIR / name).mkdir(parents=True, exist_ok=True)


def add_inertia_features(outcomes: pd.DataFrame) -> pd.DataFrame:
    df = run_exp3.sort_region_rows(outcomes.copy(), ["Country", "Region", "OutcomeName", "Year"])
    group = df.groupby(["Country", "Region", "OutcomeName"], sort=False)
    for lag in [1, 2, 3]:
        if f"Y_lag{lag}" not in df.columns:
            df[f"Y_lag{lag}"] = group["OutcomeValue"].shift(lag)
        df[f"Delta_lag{lag}"] = group["Delta"].shift(lag)
    df["Y_mean_lag1_3"] = df[["Y_lag1", "Y_lag2", "Y_lag3"]].mean(axis=1, skipna=True)
    df["Delta_mean_lag1_3"] = df[["Delta_lag1", "Delta_lag2", "Delta_lag3"]].mean(axis=1, skipna=True)
    df["TrendUp_lag1"] = group["TrendUp"].shift(1)
    return df.reset_index(drop=True)


def window_feature_lookup(windows: pd.DataFrame) -> dict[str, dict[str, str]]:
    return windows.set_index("window_name")[["econ_feature", "edu_feature", "env_feature"]].to_dict("index")


def inertia_feature_lookup(inertia: pd.DataFrame) -> dict[str, list[str]]:
    result = {}
    for _, row in inertia.iterrows():
        features = [x for x in str(row["features"]).split(";") if x]
        result[row["inertia_name"]] = features
    return result


def all_window_combinations(windows: pd.DataFrame) -> pd.DataFrame:
    names = windows["window_name"].tolist()
    rows = []
    for econ, edu, env in itertools.product(names, names, names):
        rows.append(
            {
                "combination_name": f"econ={econ}|edu={edu}|env={env}",
                "econ_window": econ,
                "edu_window": edu,
                "env_window": env,
            }
        )
    return pd.DataFrame(rows)


def current_combination(inertia_name: str) -> dict:
    return {
        "combination_name": f"all_current_{inertia_name}",
        "econ_window": "current",
        "edu_window": "current",
        "env_window": "current",
        "inertia_design": inertia_name,
    }


def prepare_panel(masked_features: pd.DataFrame, outcomes: pd.DataFrame, test_year: int) -> pd.DataFrame:
    train_years = set(range(int(masked_features["Year"].min()), int(test_year)))
    comp = run_exp3.add_dynamic_features(run_exp3.build_composites(masked_features, train_years))
    return outcomes.merge(comp, on=["Country", "Region", "Year"], how="left")


def assign_selected_windows(panel: pd.DataFrame, combo: dict, windows: dict[str, dict[str, str]]) -> pd.DataFrame:
    df = panel.copy()
    df["Econ_selected"] = df[windows[combo["econ_window"]]["econ_feature"]]
    df["Edu_selected"] = df[windows[combo["edu_window"]]["edu_feature"]]
    df["Env_selected"] = df[windows[combo["env_window"]]["env_feature"]]
    return df


def metric_row(
    base: dict,
    group: pd.DataFrame,
    actual_col: str,
    predicted: np.ndarray,
    target_type: str,
) -> dict:
    row = base.copy()
    row["n"] = int(len(group))
    if target_type in {"TrendUp", "MultiClassTrend", "TrendMagnitude"}:
        row["accuracy"] = float(accuracy_score(group[actual_col].astype(int), np.asarray(predicted).astype(int)))
        row["rmse"] = np.nan
        row["mae"] = np.nan
        row["corr"] = np.nan
    else:
        metrics = run_exp3.regression_metrics(group[actual_col], predicted)
        row.update(metrics)
        row["accuracy"] = np.nan
    return row


def split_group_metrics(
    base: dict,
    test: pd.DataFrame,
    actual_col: str,
    pred: np.ndarray,
    target_type: str,
) -> list[dict]:
    tmp = test[["Country", "Region", "OutcomeName", "Year"]].copy().reset_index(drop=True)
    tmp["_actual"] = test[actual_col].reset_index(drop=True)
    tmp["_pred"] = np.asarray(pred).reshape(-1)
    rows = []
    for (country, outcome), group in tmp.groupby(["Country", "OutcomeName"], dropna=False):
        rows.append(
            metric_row(
                {
                    **base,
                    "Country": country,
                    "OutcomeName": outcome,
                },
                group,
                "_actual",
                group["_pred"].to_numpy(),
                target_type,
            )
        )
    return rows


def split_prediction_rows(
    base: dict,
    test: pd.DataFrame,
    actual_col: str,
    pred: np.ndarray,
) -> list[dict]:
    rows = []
    pred_arr = np.asarray(pred).reshape(-1)
    for idx, (_, row) in enumerate(test.reset_index(drop=True).iterrows()):
        rows.append(
            {
                **base,
                "Country": row["Country"],
                "Region": row["Region"],
                "Year": int(row["Year"]),
                "OutcomeName": row["OutcomeName"],
                "Actual": float(row[actual_col]),
                "Predicted": float(pred_arr[idx]),
                "OutcomeValue": float(row["OutcomeValue"]) if pd.notna(row["OutcomeValue"]) else np.nan,
                "Delta": float(row["Delta"]) if pd.notna(row["Delta"]) else np.nan,
            }
        )
    return rows


def run_combo_fold(
    panel: pd.DataFrame,
    combo: dict,
    windows: dict[str, dict[str, str]],
    inertia_features: list[str],
    test_year: int,
    mask_rate: float,
    seed: int,
    target_filter: set[str] | None = None,
    collect_predictions: bool = False,
) -> tuple[list[dict], list[dict], list[dict]]:
    panel = assign_selected_windows(panel, combo, windows)
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    feature_cols = ["Year", "Econ_selected", "Edu_selected", "Env_selected", "Econ_n", "Edu_n", "Env_n"]
    feature_cols += [c for c in inertia_features if c in panel.columns]

    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    skips: list[dict] = []

    regressors = run_exp3.regression_model_specs(seed)
    classifiers_cache: dict[int, dict] = {}

    for target_type, value_col, standardize in REGRESSION_SPECS:
        if target_filter and target_type not in target_filter:
            continue
        train = train_base.dropna(subset=[value_col]).copy()
        test = test_base.dropna(subset=[value_col]).copy()
        target_col = value_col
        if standardize:
            train, test = run_exp3.standardize_target(train, test, value_col)
            target_col = "_target_z"
        if len(train) < 30 or len(test) == 0:
            skips.append(skip_row(combo, mask_rate, seed, test_year, target_type, "All", "insufficient regression rows"))
            continue
        for model_name, (model, scale, fixed_effects) in regressors.items():
            base = base_row(combo, mask_rate, seed, test_year, target_type, model_name)
            try:
                x_train, x_test = run_exp3.make_design(train, test, feature_cols, fixed_effects=fixed_effects)
                pred = run_exp3.fit_predict(model_name, model, scale, x_train, train[target_col], x_test)
            except Exception as exc:
                skips.append(skip_row(combo, mask_rate, seed, test_year, target_type, model_name, repr(exc)))
                continue
            metric_rows.extend(split_group_metrics(base, test, target_col, pred, target_type))
            if collect_predictions:
                prediction_rows.extend(split_prediction_rows(base, test, target_col, pred))

    for target_type, value_col in CLASSIFICATION_SPECS:
        if target_filter and target_type not in target_filter:
            continue
        train = train_base.dropna(subset=[value_col]).copy()
        test = test_base.dropna(subset=[value_col]).copy()
        if len(train) < 30 or len(test) == 0 or train[value_col].nunique() < 2:
            skips.append(skip_row(combo, mask_rate, seed, test_year, target_type, "All", "insufficient class variation"))
            continue
        class_values = sorted(train[value_col].dropna().astype(int).unique())
        remap = {value: idx for idx, value in enumerate(class_values)}
        train_y = train[value_col].astype(int).map(remap)
        test_y = test[value_col].astype(int).map(remap)
        valid_test = test_y.notna()
        test = test.loc[valid_test].copy()
        test["_target_class"] = test_y.loc[valid_test].astype(int).to_numpy()
        if len(test) == 0:
            skips.append(skip_row(combo, mask_rate, seed, test_year, target_type, "All", "test classes unseen in train"))
            continue
        classifiers = classifiers_cache.setdefault(len(class_values), run_exp3.classifier_model_specs(seed, len(class_values)))
        for model_name, (model, scale, fixed_effects) in classifiers.items():
            base = base_row(combo, mask_rate, seed, test_year, target_type, model_name)
            try:
                x_train, x_test = run_exp3.make_design(train, test, feature_cols, fixed_effects=fixed_effects)
                pred = run_exp3.fit_predict(model_name, model, scale, x_train, train_y, x_test)
            except Exception as exc:
                skips.append(skip_row(combo, mask_rate, seed, test_year, target_type, model_name, repr(exc)))
                continue
            metric_rows.extend(split_group_metrics(base, test, "_target_class", pred, target_type))
            if collect_predictions:
                prediction_rows.extend(split_prediction_rows(base, test, "_target_class", pred))

    return metric_rows, prediction_rows, skips


def base_row(combo: dict, mask_rate: float, seed: int, test_year: int, target_type: str, model_name: str) -> dict:
    return {
        "combination_name": combo["combination_name"],
        "econ_window": combo["econ_window"],
        "edu_window": combo["edu_window"],
        "env_window": combo["env_window"],
        "inertia_design": combo["inertia_design"],
        "mask_rate": mask_rate,
        "seed": seed,
        "test_year": int(test_year),
        "target_type": target_type,
        "model": model_name,
    }


def skip_row(combo: dict, mask_rate: float, seed: int, test_year: int, target_type: str, model_name: str, reason: str) -> dict:
    return {
        **base_row(combo, mask_rate, seed, test_year, target_type, model_name),
        "reason": reason,
    }


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    group_cols = [
        "combination_name",
        "econ_window",
        "edu_window",
        "env_window",
        "inertia_design",
        "mask_rate",
        "Country",
        "OutcomeName",
        "target_type",
        "model",
    ]
    rows = []
    for keys, group in metrics.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["seed_n"] = int(group["seed"].nunique())
        row["fold_n"] = int(group["test_year"].nunique())
        row["prediction_n"] = int(group["n"].sum())
        for col in ["rmse", "mae", "corr", "accuracy"]:
            row[f"{col}_mean"] = group[col].mean(skipna=True)
            row[f"{col}_std"] = group[col].std(skipna=True)
        rows.append(row)
    return pd.DataFrame(rows)


def add_score_column(summary: pd.DataFrame) -> pd.DataFrame:
    df = summary.copy()
    df["selection_score"] = np.where(
        df["target_type"].isin(["TrendUp", "MultiClassTrend", "TrendMagnitude"]),
        -df["accuracy_mean"],
        df["rmse_mean"],
    )
    return df


def best_by(summary: pd.DataFrame, group_cols: list[str], choice_cols: list[str]) -> pd.DataFrame:
    if summary.empty:
        return summary
    df = add_score_column(summary)
    keys = group_cols + choice_cols
    compact = (
        df.groupby(keys, dropna=False)
        .agg(
            rmse_mean=("rmse_mean", "mean"),
            accuracy_mean=("accuracy_mean", "mean"),
            corr_mean=("corr_mean", "mean"),
            prediction_n=("prediction_n", "sum"),
            selection_score=("selection_score", "mean"),
        )
        .reset_index()
    )
    rows = []
    for _, group in compact.groupby(group_cols, dropna=False):
        rows.append(group.sort_values("selection_score", ascending=True).iloc[0])
    return pd.DataFrame(rows).drop(columns=["selection_score"])


def run_combo_set(
    combos: pd.DataFrame,
    stage_name: str,
    out_dir: Path,
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    inertia_lookup: dict[str, list[str]],
    mask_rate: float,
    seeds: list[int],
    target_filter: set[str] | None = None,
    collect_predictions: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_years = [int(year) for year in sorted(outcomes["Year"].unique()) if int(year) >= 2018]
    metric_chunks: list[pd.DataFrame] = []
    prediction_chunks: list[pd.DataFrame] = []
    skip_chunks: list[pd.DataFrame] = []

    for seed in seeds:
        masked, _ = run_exp3.apply_random_mask(features, mask_rate, seed) if mask_rate > 0 else (features, pd.DataFrame())
        for test_year in test_years:
            panel = prepare_panel(masked, outcomes, test_year)
            for idx, combo_row in combos.iterrows():
                combo = combo_row.to_dict()
                inertia_features = inertia_lookup[combo["inertia_design"]]
                metrics, preds, skips = run_combo_fold(
                    panel,
                    combo,
                    windows,
                    inertia_features,
                    test_year,
                    mask_rate,
                    seed,
                    target_filter=target_filter,
                    collect_predictions=collect_predictions,
                )
                if metrics:
                    metric_chunks.append(pd.DataFrame(metrics))
                if preds:
                    prediction_chunks.append(pd.DataFrame(preds))
                if skips:
                    skip_chunks.append(pd.DataFrame(skips))
                if (idx + 1) % 25 == 0:
                    print(f"{stage_name}: seed={seed} year={test_year} combos={idx + 1}/{len(combos)}", flush=True)

    metrics_df = pd.concat(metric_chunks, ignore_index=True) if metric_chunks else pd.DataFrame()
    predictions_df = pd.concat(prediction_chunks, ignore_index=True) if prediction_chunks else pd.DataFrame()
    skips_df = pd.concat(skip_chunks, ignore_index=True) if skip_chunks else pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_dir / f"{stage_name}_fold_metrics.csv", index=False)
    skips_df.to_csv(out_dir / f"{stage_name}_skip_log.csv", index=False)
    if collect_predictions:
        predictions_df.to_csv(out_dir / f"{stage_name}_predictions.csv", index=False)
    return metrics_df, predictions_df, skips_df


def write_md(path: Path, lines: list[str]) -> None:
    # Keep legacy call signatures without generating additional Markdown files.
    # Numerical results are already saved as CSV; documentation lives in the root README.md.
    return None


def markdown_table(df: pd.DataFrame, limit: int = 30) -> str:
    return run_exp3.markdown_table(df.head(limit))


def run_stage_a(features: pd.DataFrame, outcomes: pd.DataFrame, windows: dict, inertia_lookup: dict) -> pd.DataFrame:
    out_dir = EXP6_DIR / "outputs_stage_a"
    combos = pd.DataFrame([current_combination(name) for name in inertia_lookup])
    metrics, _, skips = run_combo_set(
        combos,
        "stage_a",
        out_dir,
        features,
        outcomes,
        windows,
        inertia_lookup,
        mask_rate=0.0,
        seeds=[BASE_SEED],
    )
    summary = aggregate_metrics(metrics)
    summary.to_csv(out_dir / "inertia_metrics.csv", index=False)
    best = best_by(summary, ["Country", "OutcomeName", "target_type"], ["inertia_design"])
    best.to_csv(out_dir / "best_inertia_by_target.csv", index=False)
    report_cols = ["Country", "OutcomeName", "target_type", "inertia_design", "rmse_mean", "accuracy_mean", "prediction_n"]
    write_md(
        out_dir / "report_stage_a.md",
        [
            "# Stage A report",
            "",
            "Stage A fixes Econ/Edu/Env to current windows and compares outcome-inertia designs.",
            "",
            f"- Fold metric rows: {len(metrics)}",
            f"- Aggregated rows: {len(summary)}",
            f"- Skipped fits: {len(skips)}",
            "",
            "## Best inertia by country, outcome, and target",
            "",
            markdown_table(best[report_cols] if not best.empty else best, 80),
        ],
    )
    return best


def target_best_inertia_map(best_stage_a: pd.DataFrame) -> dict[str, str]:
    if best_stage_a.empty:
        return {target: "full_inertia" for target in TARGET_ORDER}
    rows = []
    for target, group in best_stage_a.groupby("target_type"):
        counts = group["inertia_design"].value_counts()
        rows.append((target, counts.index[0]))
    result = dict(rows)
    for target in TARGET_ORDER:
        result.setdefault(target, "full_inertia")
    return result


def expand_stage_b_combos(windows_df: pd.DataFrame, best_stage_a: pd.DataFrame) -> pd.DataFrame:
    base = all_window_combinations(windows_df)
    inertia_map = target_best_inertia_map(best_stage_a)
    rows = []
    for target in TARGET_ORDER:
        inertia = inertia_map[target]
        for _, row in base.iterrows():
            combo = row.to_dict()
            combo["target_type_limit"] = target
            combo["inertia_design"] = inertia
            combo["combination_name"] = f"{combo['combination_name']}|inertia={inertia}|target={target}"
            rows.append(combo)
    return pd.DataFrame(rows)


def run_stage_b(features: pd.DataFrame, outcomes: pd.DataFrame, windows: dict, windows_df: pd.DataFrame, inertia_lookup: dict, best_stage_a: pd.DataFrame) -> pd.DataFrame:
    out_dir = EXP6_DIR / "outputs_stage_b"
    combos = expand_stage_b_combos(windows_df, best_stage_a)
    metric_chunks = []
    skip_chunks = []
    for target, target_combos in combos.groupby("target_type_limit"):
        print(f"Stage B target={target}, combos={len(target_combos)}", flush=True)
        metrics, _, skips = run_combo_set(
            target_combos.drop(columns=["target_type_limit"]),
            f"stage_b_{target}",
            out_dir,
            features,
            outcomes,
            windows,
            inertia_lookup,
            mask_rate=0.0,
            seeds=[BASE_SEED],
            target_filter={target},
        )
        metric_chunks.append(metrics)
        skip_chunks.append(skips)
    metrics = pd.concat(metric_chunks, ignore_index=True) if metric_chunks else pd.DataFrame()
    skips = pd.concat(skip_chunks, ignore_index=True) if skip_chunks else pd.DataFrame()
    metrics.to_csv(out_dir / "stage_b_fold_metrics.csv", index=False)
    skips.to_csv(out_dir / "stage_b_skip_log.csv", index=False)
    summary = aggregate_metrics(metrics)
    summary.to_csv(out_dir / "window_combination_metrics.csv", index=False)

    best_combo = best_by(
        summary,
        ["Country", "OutcomeName", "target_type"],
        ["combination_name", "econ_window", "edu_window", "env_window", "inertia_design"],
    )
    best_combo.to_csv(out_dir / "best_combinations_by_target.csv", index=False)

    domain_rows = []
    for domain, col in [("Econ", "econ_window"), ("Edu", "edu_window"), ("Env", "env_window")]:
        best_domain = best_by(summary, ["Country", "OutcomeName", "target_type"], [col])
        best_domain.insert(0, "domain", domain)
        best_domain = best_domain.rename(columns={col: "best_window"})
        domain_rows.append(best_domain)
    best_windows = pd.concat(domain_rows, ignore_index=True) if domain_rows else pd.DataFrame()
    best_windows.to_csv(out_dir / "best_windows_by_domain.csv", index=False)

    single_summary = (
        summary.groupby(["target_type", "econ_window", "edu_window", "env_window"], dropna=False)
        .agg(rmse_mean=("rmse_mean", "mean"), accuracy_mean=("accuracy_mean", "mean"), prediction_n=("prediction_n", "sum"))
        .reset_index()
    )
    single_summary.to_csv(out_dir / "single_domain_window_summary.csv", index=False)

    report_cols = ["Country", "OutcomeName", "target_type", "econ_window", "edu_window", "env_window", "inertia_design", "rmse_mean", "accuracy_mean"]
    write_md(
        out_dir / "report_stage_b.md",
        [
            "# Stage B report",
            "",
            "Stage B searches Econ window x Edu window x Env window. Each target uses its Stage-A modal best inertia design.",
            "",
            f"- Fold metric rows: {len(metrics)}",
            f"- Aggregated rows: {len(summary)}",
            f"- Skipped fits: {len(skips)}",
            "",
            "## Best combinations",
            "",
            markdown_table(best_combo[report_cols] if not best_combo.empty else best_combo, 80),
            "",
            "## Best windows by domain",
            "",
            markdown_table(best_windows.head(120), 120),
        ],
    )
    return best_combo


def stage_b_winners_for_main_targets(best_stage_b: pd.DataFrame) -> pd.DataFrame:
    if best_stage_b.empty:
        return pd.DataFrame()
    winners = best_stage_b[best_stage_b["target_type"].isin(MAIN_TARGETS)].copy()
    if winners.empty:
        return winners
    cols = ["combination_name", "econ_window", "edu_window", "env_window", "inertia_design", "target_type"]
    winners = winners[cols].drop_duplicates()
    winners["combination_name"] = "stage_b_best_" + winners["target_type"] + "_" + winners["combination_name"].astype(str)
    return winners.drop(columns=["target_type"]).drop_duplicates()


def run_stage_c(features: pd.DataFrame, outcomes: pd.DataFrame, windows: dict, inertia_lookup: dict, rec: pd.DataFrame, best_stage_b: pd.DataFrame) -> pd.DataFrame:
    out_dir = EXP6_DIR / "outputs_stage_c"
    rec_combos = rec[["combination_name", "econ_window", "edu_window", "env_window", "inertia_design"]].copy()
    winner_combos = stage_b_winners_for_main_targets(best_stage_b)
    combos = pd.concat([rec_combos, winner_combos], ignore_index=True).drop_duplicates()
    metrics, _, skips = run_combo_set(
        combos,
        "stage_c",
        out_dir,
        features,
        outcomes,
        windows,
        inertia_lookup,
        mask_rate=0.0,
        seeds=[BASE_SEED],
    )
    summary = aggregate_metrics(metrics)
    summary.to_csv(out_dir / "candidate_combination_metrics.csv", index=False)

    task5_path = EXP5_DIR / "outputs_aligned" / "main_targets_best_models.csv"
    comparison = []
    if task5_path.exists() and not summary.empty:
        task5 = pd.read_csv(task5_path)
        task5 = task5[task5["condition"].eq("mask0") & task5["target_type"].isin(MAIN_TARGETS)].copy()
        task6_best = best_by(
            summary[summary["target_type"].isin(MAIN_TARGETS)],
            ["target_type"],
            ["combination_name", "model"],
        )
        for _, row in task6_best.iterrows():
            t5 = task5[task5["target_type"].eq(row["target_type"])].sort_values(
                "accuracy_mean" if row["target_type"] == "TrendUp" else "rmse_mean",
                ascending=False if row["target_type"] == "TrendUp" else True,
            )
            t5_row = t5.iloc[0].to_dict() if not t5.empty else {}
            comparison.append(
                {
                    "target_type": row["target_type"],
                    "task6_combination": row["combination_name"],
                    "task6_model": row["model"],
                    "task6_rmse_mean": row.get("rmse_mean", np.nan),
                    "task6_accuracy_mean": row.get("accuracy_mean", np.nan),
                    "task5_full_window_model": t5_row.get("model", ""),
                    "task5_full_window_rmse_mean": t5_row.get("rmse_mean", np.nan),
                    "task5_full_window_accuracy_mean": t5_row.get("accuracy_mean", np.nan),
                }
            )
    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(out_dir / "candidate_vs_full_window.csv", index=False)

    report_cols = ["Country", "OutcomeName", "target_type", "combination_name", "model", "rmse_mean", "accuracy_mean", "prediction_n"]
    best_candidate = best_by(summary, ["Country", "OutcomeName", "target_type"], ["combination_name", "model"])
    write_md(
        out_dir / "report_stage_c.md",
        [
            "# Stage C report",
            "",
            "Stage C compares predefined interpretable candidates and Stage-B winners.",
            "",
            f"- Candidate combinations: {len(combos)}",
            f"- Fold metric rows: {len(metrics)}",
            f"- Aggregated rows: {len(summary)}",
            f"- Skipped fits: {len(skips)}",
            "",
            "## Best candidate rows",
            "",
            markdown_table(best_candidate[report_cols] if not best_candidate.empty else best_candidate, 100),
            "",
            "## Compact comparison with Task 5 full-window model",
            "",
            markdown_table(comparison_df, 40),
        ],
    )
    return combos


def run_stage_d(features: pd.DataFrame, outcomes: pd.DataFrame, windows: dict, inertia_lookup: dict, combos: pd.DataFrame) -> None:
    out_dir = EXP6_DIR / "outputs_stage_d"
    if combos.empty:
        return
    combo_limit = combos.drop_duplicates().head(10).copy()
    combo_limit.to_csv(out_dir / "selected_stage_d_combinations.csv", index=False)
    metric_chunks = []
    prediction_chunks = []
    skip_chunks = []
    for mask_rate in MASK_RATES:
        metrics, preds, skips = run_combo_set(
            combo_limit,
            f"stage_d_mask_{str(mask_rate).replace('.', '_')}",
            out_dir,
            features,
            outcomes,
            windows,
            inertia_lookup,
            mask_rate=mask_rate,
            seeds=SEEDS_STAGE_D,
            target_filter=set(MAIN_TARGETS),
            collect_predictions=True,
        )
        metric_chunks.append(metrics)
        prediction_chunks.append(preds)
        skip_chunks.append(skips)
    metrics = pd.concat(metric_chunks, ignore_index=True) if metric_chunks else pd.DataFrame()
    predictions = pd.concat(prediction_chunks, ignore_index=True) if prediction_chunks else pd.DataFrame()
    skips = pd.concat(skip_chunks, ignore_index=True) if skip_chunks else pd.DataFrame()
    metrics.to_csv(out_dir / "stage_d_fold_metrics.csv", index=False)
    predictions.to_csv(out_dir / "predictions_selected_random_masked.csv", index=False)
    skips.to_csv(out_dir / "stage_d_skip_log.csv", index=False)
    summary = aggregate_metrics(metrics)
    summary.to_csv(out_dir / "mask_sensitivity_selected_combinations.csv", index=False)

    compact = (
        summary.groupby(["mask_rate", "target_type"], dropna=False)
        .agg(rmse_mean=("rmse_mean", "mean"), accuracy_mean=("accuracy_mean", "mean"), prediction_n=("prediction_n", "sum"))
        .reset_index()
    )
    write_md(
        out_dir / "report_stage_d.md",
        [
            "# Stage D report",
            "",
            "Stage D applies additional random masks to selected interpretable combinations.",
            "",
            f"- Combinations tested: {len(combo_limit)}",
            f"- Seeds per mask rate: {len(SEEDS_STAGE_D)}",
            f"- Fold metric rows: {len(metrics)}",
            f"- Prediction rows: {len(predictions)}",
            f"- Skipped fits: {len(skips)}",
            "",
            "## Mask-rate compact summary",
            "",
            markdown_table(compact, 80),
        ],
    )


def write_final_report() -> None:
    stage_a = pd.read_csv(EXP6_DIR / "outputs_stage_a" / "best_inertia_by_target.csv") if (EXP6_DIR / "outputs_stage_a" / "best_inertia_by_target.csv").exists() else pd.DataFrame()
    stage_b = pd.read_csv(EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv") if (EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv").exists() else pd.DataFrame()
    stage_c = pd.read_csv(EXP6_DIR / "outputs_stage_c" / "candidate_vs_full_window.csv") if (EXP6_DIR / "outputs_stage_c" / "candidate_vs_full_window.csv").exists() else pd.DataFrame()
    stage_d = pd.read_csv(EXP6_DIR / "outputs_stage_d" / "mask_sensitivity_selected_combinations.csv") if (EXP6_DIR / "outputs_stage_d" / "mask_sensitivity_selected_combinations.csv").exists() else pd.DataFrame()

    lines = [
        "# Task 6 final report",
        "",
        "Task 6 decomposes Task 5's full-window model into interpretable external-condition windows and outcome-inertia designs.",
        "",
        "## Stage A: outcome inertia",
        "",
        markdown_table(stage_a[["Country", "OutcomeName", "target_type", "inertia_design", "rmse_mean", "accuracy_mean"]] if not stage_a.empty else stage_a, 80),
        "",
        "## Stage B: external-condition windows",
        "",
        markdown_table(stage_b[["Country", "OutcomeName", "target_type", "econ_window", "edu_window", "env_window", "inertia_design", "rmse_mean", "accuracy_mean"]] if not stage_b.empty else stage_b, 80),
        "",
        "## Stage C: candidate versus Task 5 full-window model",
        "",
        markdown_table(stage_c, 60),
        "",
        "## Stage D: random-mask sensitivity",
        "",
    ]
    if not stage_d.empty:
        compact = (
            stage_d.groupby(["mask_rate", "target_type"], dropna=False)
            .agg(rmse_mean=("rmse_mean", "mean"), accuracy_mean=("accuracy_mean", "mean"), prediction_n=("prediction_n", "sum"))
            .reset_index()
        )
        lines.append(markdown_table(compact, 80))
    else:
        lines.append("_Stage D output is not available._")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Task 6 should be interpreted as predictive timing evidence, not causal lag evidence.",
            "- Strong inertia designs indicate that education outcomes have substantial persistence.",
            "- External economic, education, and environmental composites should be described as incremental predictive information after controlling for outcome history.",
            "- China and U.S. rows should be reported separately because the outcome definitions differ.",
        ]
    )
    write_md(EXP6_DIR / "report.md", lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "stage_a", "stage_b", "stage_c", "stage_d", "report"], default="all")
    args = parser.parse_args()

    ensure_dirs()
    windows_df, inertia_df, rec = read_designs()
    windows = window_feature_lookup(windows_df)
    inertia_lookup = inertia_feature_lookup(inertia_df)
    features = run_exp3.load_feature_panel()
    outcomes = add_inertia_features(run_exp3.load_outcomes())

    best_stage_a = pd.DataFrame()
    best_stage_b = pd.DataFrame()
    stage_c_combos = pd.DataFrame()

    if args.stage in {"all", "stage_a"}:
        best_stage_a = run_stage_a(features, outcomes, windows, inertia_lookup)
    elif (EXP6_DIR / "outputs_stage_a" / "best_inertia_by_target.csv").exists():
        best_stage_a = pd.read_csv(EXP6_DIR / "outputs_stage_a" / "best_inertia_by_target.csv")

    if args.stage in {"all", "stage_b"}:
        if best_stage_a.empty and (EXP6_DIR / "outputs_stage_a" / "best_inertia_by_target.csv").exists():
            best_stage_a = pd.read_csv(EXP6_DIR / "outputs_stage_a" / "best_inertia_by_target.csv")
        best_stage_b = run_stage_b(features, outcomes, windows, windows_df, inertia_lookup, best_stage_a)
    elif (EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv").exists():
        best_stage_b = pd.read_csv(EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv")

    if args.stage in {"all", "stage_c"}:
        if best_stage_b.empty and (EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv").exists():
            best_stage_b = pd.read_csv(EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv")
        stage_c_combos = run_stage_c(features, outcomes, windows, inertia_lookup, rec, best_stage_b)
    elif rec is not None:
        stage_c_combos = rec[["combination_name", "econ_window", "edu_window", "env_window", "inertia_design"]].copy()

    if args.stage in {"all", "stage_d"}:
        if stage_c_combos.empty:
            stage_c_combos = rec[["combination_name", "econ_window", "edu_window", "env_window", "inertia_design"]].copy()
        if best_stage_b.empty and (EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv").exists():
            best_stage_b = pd.read_csv(EXP6_DIR / "outputs_stage_b" / "best_combinations_by_target.csv")
        if not best_stage_b.empty:
            winners = stage_b_winners_for_main_targets(best_stage_b)
            stage_c_combos = pd.concat([stage_c_combos, winners], ignore_index=True).drop_duplicates()
        run_stage_d(features, outcomes, windows, inertia_lookup, stage_c_combos)

    if args.stage in {"all", "report"}:
        write_final_report()


if __name__ == "__main__":
    main()
