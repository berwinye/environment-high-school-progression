from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore")

SOURCE_DIR = Path(__file__).resolve().parent
EXP24_DIR = SOURCE_DIR.parent / "results"
EXP_DIR = SOURCE_DIR
EXP3_DIR = SOURCE_DIR
EXP6_DIR = SOURCE_DIR
sys.path.insert(0, str(EXP3_DIR))
sys.path.insert(0, str(EXP6_DIR))

import run_exp3  # noqa: E402
import run_exp6  # noqa: E402


BASE_SEED = 2026070201
OUTCOME_FILTER = {"CN": ["ErbenRate"], "US": ["GraduationRate"]}
SCOPE = "Mixed"
MIN_TRAIN_ROWS = 30
ENV_WINDOW = "cumulative_0_14"
FIXED_INERTIA = "level_lag1"
CONTINUOUS_MODELS = ["Ridge", "ElasticNet", "RidgeRegionYearFE", "MLPRegressor"]
LINEAR_MODELS = {"Ridge", "ElasticNet", "RidgeRegionYearFE"}
BASE_FEATURE_COLS = ["Year", "Econ_selected", "Edu_selected", "Env_selected", "Econ_n", "Edu_n", "Env_n", "Y_lag1"]
INTERACTION_COLS = ["Econ_x_Edu", "Econ_x_Env", "Edu_x_Env"]
EXTRA_REGRESSION_SPECS = [
    ("FutureLevel3", "FutureLevel3", False),
    ("FutureLevel3Z", "FutureLevel3", True),
]


def add_future3_targets(outcomes: pd.DataFrame) -> pd.DataFrame:
    df = run_exp3.sort_region_rows(outcomes, ["Country", "Region", "OutcomeName", "Year"]).copy()
    group = df.groupby(["Country", "Region", "OutcomeName"], sort=False)
    df["FutureLevel3"] = group["OutcomeValue"].shift(-3)
    return df


def regression_specs() -> list[tuple[str, str, bool]]:
    existing = {name for name, _, _ in run_exp6.REGRESSION_SPECS}
    extras = [spec for spec in EXTRA_REGRESSION_SPECS if spec[0] not in existing]
    return list(run_exp6.REGRESSION_SPECS) + extras


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    windows_df = pd.read_csv(EXP6_DIR / "window_design.csv")
    features = run_exp3.load_feature_panel()
    outcomes = add_future3_targets(run_exp6.add_inertia_features(run_exp3.load_outcomes()))
    outcome_mask = (
        outcomes["Country"].eq("CN") & outcomes["OutcomeName"].isin(OUTCOME_FILTER["CN"])
    ) | (
        outcomes["Country"].eq("US") & outcomes["OutcomeName"].isin(OUTCOME_FILTER["US"])
    )
    return windows_df, features, outcomes[outcome_mask].copy()


def window_lookup(windows_df: pd.DataFrame) -> dict[str, dict[str, str]]:
    return windows_df.set_index("window_name")[["econ_feature", "edu_feature", "env_feature"]].to_dict("index")


def selected_combos(window_names: list[str]) -> list[dict]:
    rows = []
    for econ in window_names:
        for edu in window_names:
            rows.append(
                {
                    "combination_name": f"inertia={FIXED_INERTIA}|econ={econ}|edu={edu}|env={ENV_WINDOW}",
                    "econ_window": econ,
                    "edu_window": edu,
                    "env_window": ENV_WINDOW,
                    "inertia_design": FIXED_INERTIA,
                }
            )
    return rows


def build_common_scale_panel(features_all: pd.DataFrame, outcomes_all: pd.DataFrame, test_year: int) -> pd.DataFrame:
    train_years = set(range(int(features_all["Year"].min()), int(test_year)))
    comp = run_exp3.add_dynamic_features(run_exp3.build_composites(features_all, train_years))
    return outcomes_all.merge(comp, on=["Country", "Region", "Year"], how="left")


def assign_windows(panel: pd.DataFrame, combo: dict, windows: dict[str, dict[str, str]]) -> pd.DataFrame:
    df = panel.copy()
    df["Econ_selected"] = df[windows[combo["econ_window"]]["econ_feature"]]
    df["Edu_selected"] = df[windows[combo["edu_window"]]["edu_feature"]]
    df["Env_selected"] = df[windows[combo["env_window"]]["env_feature"]]
    df["Econ_x_Edu"] = df["Econ_selected"] * df["Edu_selected"]
    df["Econ_x_Env"] = df["Econ_selected"] * df["Env_selected"]
    df["Edu_x_Env"] = df["Edu_selected"] * df["Env_selected"]
    return df


def pooled_target_stats(panel: pd.DataFrame, test_year: int, value_col: str) -> tuple[float, float]:
    pooled_train = panel[(panel["Year"] < test_year) & panel[value_col].notna()]
    mean = pooled_train[value_col].mean(skipna=True)
    std = pooled_train[value_col].std(skipna=True)
    return float(mean), float(std)


def apply_pooled_target_standardization(
    train: pd.DataFrame, test: pd.DataFrame, value_col: str, mean: float, std: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pd.isna(mean) or pd.isna(std) or std == 0:
        return train.iloc[0:0].copy(), test.iloc[0:0].copy()
    train2 = train.copy()
    test2 = test.copy()
    train2["_target"] = (train2[value_col] - mean) / std
    test2["_target"] = (test2[value_col] - mean) / std
    return train2.dropna(subset=["_target"]), test2.dropna(subset=["_target"])


def split_metrics(base: dict, test: pd.DataFrame, actual_col: str, pred: np.ndarray, include_total: bool = True) -> list[dict]:
    tmp = test[["Country", "Region", "OutcomeName", "Year"]].copy().reset_index(drop=True)
    tmp["_actual"] = test[actual_col].reset_index(drop=True)
    tmp["_pred"] = np.asarray(pred).reshape(-1)
    rows = []
    for (country, outcome), group in tmp.groupby(["Country", "OutcomeName"], dropna=False):
        row = {**base, "Country": country, "OutcomeName": outcome, "n": int(len(group))}
        row.update(run_exp3.regression_metrics(group["_actual"], group["_pred"].to_numpy()))
        rows.append(row)
    if include_total:
        row = {**base, "Country": "MixedTotal", "OutcomeName": "CN_ErbenRate__US_GraduationRate", "n": int(len(tmp))}
        row.update(run_exp3.regression_metrics(tmp["_actual"], tmp["_pred"].to_numpy()))
        rows.append(row)
    return rows


def run_fold(
    common_panel: pd.DataFrame,
    combo: dict,
    windows: dict[str, dict[str, str]],
    test_year: int,
) -> tuple[list[dict], list[dict]]:
    panel = assign_windows(common_panel, combo, windows)
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    metrics: list[dict] = []
    skips: list[dict] = []
    regressors = run_exp3.regression_model_specs(BASE_SEED)
    regressors = {name: spec for name, spec in regressors.items() if name in CONTINUOUS_MODELS}
    base_common = {
        "scope": SCOPE,
        "combination_name": combo["combination_name"],
        "econ_window": combo["econ_window"],
        "edu_window": combo["edu_window"],
        "env_window": combo["env_window"],
        "inertia_design": FIXED_INERTIA,
        "seed": BASE_SEED,
        "test_year": int(test_year),
        "feature_standardization": "pooled_CN_US",
        "target_standardization": "pooled_CN_US_for_Z_targets",
    }

    for target_type, value_col, standardize in regression_specs():
        train = train_base.dropna(subset=[value_col]).copy()
        test = test_base.dropna(subset=[value_col]).copy()
        target_col = value_col
        if standardize:
            target_mean, target_std = pooled_target_stats(panel, test_year, value_col)
            train, test = apply_pooled_target_standardization(train, test, value_col, target_mean, target_std)
            target_col = "_target"
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0:
            skips.append({**base_common, "target_type": target_type, "model": "All", "reason": "insufficient regression rows"})
            continue
        for model_name, (model, scale, fixed_effects) in regressors.items():
            feature_cols = BASE_FEATURE_COLS + (INTERACTION_COLS if model_name in LINEAR_MODELS else [])
            base = {
                **base_common,
                "target_type": target_type,
                "target_value_col": value_col,
                "model": model_name,
                "linear_interactions": model_name in LINEAR_MODELS,
            }
            try:
                x_train, x_test = run_exp3.make_design(train, test, feature_cols, fixed_effects=fixed_effects)
                pred = run_exp3.fit_predict(model_name, model, scale, x_train, train[target_col], x_test)
            except Exception as exc:
                skips.append({**base, "reason": repr(exc)})
                continue
            metrics.extend(split_metrics(base, test, target_col, pred, include_total=True))
    return metrics, skips


def aggregate(metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "scope",
        "combination_name",
        "econ_window",
        "edu_window",
        "env_window",
        "inertia_design",
        "Country",
        "OutcomeName",
        "target_type",
        "target_value_col",
        "model",
        "linear_interactions",
        "feature_standardization",
        "target_standardization",
    ]
    rows = []
    for keys, group in metrics.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["fold_n"] = int(group["test_year"].nunique())
        row["prediction_n"] = int(group["n"].sum())
        for col in ["rmse", "mae", "corr"]:
            row[f"{col}_mean"] = group[col].mean(skipna=True)
            row[f"{col}_std"] = group[col].std(skipna=True)
        rows.append(row)
    return pd.DataFrame(rows)


def rank_combo(summary: pd.DataFrame) -> pd.DataFrame:
    real = summary[~summary["Country"].eq("MixedTotal")].copy()
    group_cols = [
        "scope",
        "combination_name",
        "econ_window",
        "edu_window",
        "env_window",
        "inertia_design",
        "target_type",
        "target_value_col",
        "model",
        "linear_interactions",
        "feature_standardization",
        "target_standardization",
    ]
    return (
        real.groupby(group_cols, dropna=False)
        .agg(
            outcome_groups=("rmse_mean", "size"),
            mean_rmse=("rmse_mean", "mean"),
            max_rmse=("rmse_mean", "max"),
            mean_mae=("mae_mean", "mean"),
            mean_corr=("corr_mean", "mean"),
            min_corr=("corr_mean", "min"),
            prediction_n=("prediction_n", "sum"),
        )
        .reset_index()
        .sort_values(["target_type", "mean_rmse", "max_rmse"], na_position="last")
    )


def write_report(out_dir: Path, ranking: pd.DataFrame) -> None:
    standardized = ranking[ranking["target_type"].str.endswith("Z")].copy()
    lines = [
        "# Experiment 24: Mixed Continuous Models, All Regression Targets, Cumulative Environment",
        "",
        "Scope: Mixed only. Outcomes: CN ErbenRate and US GraduationRate.",
        "Feature composites use pooled CN+US z-score parameters within each rolling fold.",
        "Environment window is fixed to cumulative_0_14. Econ and Edu windows are enumerated.",
        "Inertia is fixed to Y_lag1. Linear models include Econ x Edu, Econ x Env, and Edu x Env.",
        "Models are continuous regression models only: Ridge, ElasticNet, RidgeRegionYearFE, MLPRegressor.",
        "",
        "## Best Standardized Targets",
        "",
        run_exp3.markdown_table(
            standardized.sort_values(["mean_rmse", "max_rmse"]).groupby("target_type", as_index=False, group_keys=False).head(5)
        ),
        "",
        "## Best Rows by Target",
        "",
        run_exp3.markdown_table(ranking.groupby("target_type", as_index=False, group_keys=False).head(5)),
    ]
    # Documentation is centralized in the package-root README.md; CSV outputs remain unchanged.


def main() -> None:
    out_dir = EXP24_DIR / "outputs"
    shard_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    windows_df, features_all, outcomes_all = load_inputs()
    windows = window_lookup(windows_df)
    combos = selected_combos(windows_df["window_name"].tolist())
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]

    for test_year in test_years:
        metric_path = shard_dir / f"metrics_{test_year}_Mixed.csv"
        skip_path = shard_dir / f"skips_{test_year}_Mixed.csv"
        if metric_path.exists():
            print(f"skip existing test_year={test_year}", flush=True)
            continue
        common_panel = build_common_scale_panel(features_all, outcomes_all, test_year)
        fold_metrics: list[dict] = []
        fold_skips: list[dict] = []
        for combo in combos:
            metrics, skips = run_fold(common_panel, combo, windows, test_year)
            fold_metrics.extend(metrics)
            fold_skips.extend(skips)
        if fold_metrics:
            pd.DataFrame(fold_metrics).to_csv(metric_path, index=False)
        if fold_skips:
            pd.DataFrame(fold_skips).to_csv(skip_path, index=False)
        print(f"done test_year={test_year} metrics={len(fold_metrics)} skips={len(fold_skips)}", flush=True)

    metric_files = sorted(shard_dir.glob("metrics_*.csv"))
    skip_files = sorted(shard_dir.glob("skips_*.csv"))
    metrics_df = pd.concat([pd.read_csv(path) for path in metric_files], ignore_index=True)
    skips_df = pd.concat([pd.read_csv(path) for path in skip_files], ignore_index=True) if skip_files else pd.DataFrame()
    summary = aggregate(metrics_df)
    ranking = rank_combo(summary)
    metrics_df.to_csv(out_dir / "fold_metrics.csv", index=False)
    skips_df.to_csv(out_dir / "skip_log.csv", index=False)
    summary.to_csv(out_dir / "summary_by_scope_country_outcome.csv", index=False)
    ranking.to_csv(out_dir / "combo_model_target_ranking.csv", index=False)
    write_report(out_dir, ranking)
    print(ranking.head(40).to_string(index=False))


if __name__ == "__main__":
    main()
