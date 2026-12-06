from __future__ import annotations

from pathlib import Path

import pandas as pd

import run_exp24
import run_exp3
import run_step12_domain_threeway as threeway


OUT_DIR = run_exp24.EXP24_DIR / "outputs_cum0_14_educurrent_prediction_and_mask"
MODEL_NAME = "RidgeRegionYearFE"
TARGET_TYPE = "FutureLevel3Z"
TARGET_VALUE_COL = "FutureLevel3"
MASK_RATES = [0.0, 0.1, 0.2, 0.3]
SEEDS = list(range(2026070700, 2026070720))

STEPS = [
    {
        "step": "0",
        "step_label_en": "Current-year model without inertia: current-year economy/education/environment",
        "econ_window": "current",
        "edu_window": "current",
        "env_window": "current",
        "use_ylag": False,
    },
    {
        "step": "1",
        "step_label_en": "Current-year model with inertia: current-year economy/education/environment + previous-year value",
        "econ_window": "current",
        "edu_window": "current",
        "env_window": "current",
        "use_ylag": True,
    },
    {
        "step": "2_cum0_14",
        "step_label_en": "Cumulative-window model with inertia: economy/environment accumulated from the current year to 14 years earlier + current-year education + previous-year value",
        "econ_window": "cumulative_0_14",
        "edu_window": "current",
        "env_window": "cumulative_0_14",
        "use_ylag": True,
    },
]


NO_ENV_STEP = {
    "step": "2_cum0_14_no_env",
    "step_label_en": "Comparison model without an environmental window: economy accumulated from the current year to 14 years earlier + current-year education + previous-year value",
    "econ_window": "cumulative_0_14",
    "edu_window": "current",
    "env_window": "excluded",
    "use_ylag": True,
}


def add_cum0_14_dynamic_features(comp: pd.DataFrame) -> pd.DataFrame:
    return run_exp3.add_dynamic_features(comp)


def build_common_scale_panel_cum0_14(features_all: pd.DataFrame, outcomes_all: pd.DataFrame, test_year: int) -> pd.DataFrame:
    train_years = set(range(int(features_all["Year"].min()), int(test_year)))
    comp = add_cum0_14_dynamic_features(run_exp3.build_composites(features_all, train_years))
    return outcomes_all.merge(comp, on=["Country", "Region", "Year"], how="left")


def add_cum0_14_window(windows: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    out = dict(windows)
    out["cumulative_0_14"] = {
        "econ_feature": "Econ_cum0_14",
        "edu_feature": "Edu_cum0_14",
        "env_feature": "Env_cum0_14",
    }
    return out


def combo_for(step: dict) -> dict:
    return {
        "combination_name": (
            f"cum0_variant|econ={step['econ_window']}|edu={step['edu_window']}"
            f"|env={step['env_window']}|inertia={'level_lag1' if step['use_ylag'] else 'none'}"
        ),
        "econ_window": step["econ_window"],
        "edu_window": step["edu_window"],
        "env_window": step["env_window"],
        "inertia_design": "level_lag1" if step["use_ylag"] else "none",
    }


def feature_cols(step: dict) -> list[str]:
    cols = list(run_exp24.BASE_FEATURE_COLS)
    if not step["use_ylag"]:
        cols = [col for col in cols if col != "Y_lag1"]
    return cols + list(run_exp24.INTERACTION_COLS) + ["Econ_x_Edu_x_Env"]


def no_env_feature_cols() -> list[str]:
    return ["Year", "Econ_selected", "Edu_selected", "Econ_n", "Edu_n", "Y_lag1", "Econ_x_Edu"]


def run_fold(
    common_panel: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    test_year: int,
    step: dict,
) -> list[dict]:
    panel = threeway.add_domain_threeway(run_exp24.assign_windows(common_panel, combo_for(step), windows))
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    train = train_base.dropna(subset=[TARGET_VALUE_COL]).copy()
    test = test_base.dropna(subset=[TARGET_VALUE_COL]).copy()
    mean, std = run_exp24.pooled_target_stats(panel, test_year, TARGET_VALUE_COL)
    train, test = run_exp24.apply_pooled_target_standardization(train, test, TARGET_VALUE_COL, mean, std)
    cols = feature_cols(step)
    train = train.dropna(subset=cols + ["_target"]).copy()
    test = test.dropna(subset=cols + ["_target"]).copy()
    if len(train) < run_exp24.MIN_TRAIN_ROWS or len(test) == 0:
        return []
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[MODEL_NAME]
    x_train, x_test = run_exp3.make_design(train, test, cols, fixed_effects=fixed_effects)
    pred = run_exp3.fit_predict(MODEL_NAME, model, scale, x_train, train["_target"], x_test)
    base = {
        "scope": run_exp24.SCOPE,
        "step": step["step"],
        "step_label_en": step["step_label_en"],
        "econ_window": step["econ_window"],
        "edu_window": step["edu_window"],
        "env_window": step["env_window"],
        "uses_domain_cross": True,
        "uses_domain_threeway": True,
        "ylag_extra_terms": "none" if step["use_ylag"] else "no_Y_lag1",
        "seed": run_exp24.BASE_SEED,
        "test_year": int(test_year),
        "feature_standardization": "pooled_CN_US",
        "target_standardization": "pooled_CN_US_for_Z_targets",
        "target_type": TARGET_TYPE,
        "target_value_col": TARGET_VALUE_COL,
        "model": MODEL_NAME,
    }
    return run_exp24.split_metrics(base, test, "_target", pred, include_total=True)


def run_prediction_table() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = add_cum0_14_window(run_exp24.window_lookup(windows_df))
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]
    rows: list[dict] = []
    for step in STEPS:
        for test_year in test_years:
            common_panel = build_common_scale_panel_cum0_14(features_all, outcomes_all, test_year)
            fold_rows = run_fold(common_panel, windows, test_year, step)
            rows.extend(fold_rows)
            print(f"prediction done step={step['step']} year={test_year} rows={len(fold_rows)}", flush=True)
    for test_year in test_years:
        common_panel = build_common_scale_panel_cum0_14(features_all, outcomes_all, test_year)
        fold_rows = run_no_env_fold(common_panel, windows, test_year)
        rows.extend(fold_rows)
        print(f"prediction done step={NO_ENV_STEP['step']} year={test_year} rows={len(fold_rows)}", flush=True)
    metrics = pd.DataFrame(rows)
    summary = threeway.aggregate(metrics)
    ranking = threeway.rank_results(summary)
    return metrics, summary, ranking


def build_common_scale_panel_from_features(masked_features: pd.DataFrame, outcomes_all: pd.DataFrame, test_year: int) -> pd.DataFrame:
    train_years = set(range(int(masked_features["Year"].min()), int(test_year)))
    comp = add_cum0_14_dynamic_features(run_exp3.build_composites(masked_features, train_years))
    return outcomes_all.merge(comp, on=["Country", "Region", "Year"], how="left")


def run_no_env_fold(
    common_panel: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    test_year: int,
) -> list[dict]:
    combo = {
        "combination_name": "no_env_cum0_14|econ=cumulative_0_14|edu=current|env=excluded|inertia=level_lag1",
        "econ_window": NO_ENV_STEP["econ_window"],
        "edu_window": NO_ENV_STEP["edu_window"],
        "env_window": NO_ENV_STEP["econ_window"],
        "inertia_design": "level_lag1",
    }
    panel = run_exp24.assign_windows(common_panel, combo, windows)
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    train = train_base.dropna(subset=[TARGET_VALUE_COL]).copy()
    test = test_base.dropna(subset=[TARGET_VALUE_COL]).copy()
    mean, std = run_exp24.pooled_target_stats(panel, test_year, TARGET_VALUE_COL)
    train, test = run_exp24.apply_pooled_target_standardization(train, test, TARGET_VALUE_COL, mean, std)
    cols = no_env_feature_cols()
    train = train.dropna(subset=cols + ["_target"]).copy()
    test = test.dropna(subset=cols + ["_target"]).copy()
    if len(train) < run_exp24.MIN_TRAIN_ROWS or len(test) == 0:
        return []
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[MODEL_NAME]
    x_train, x_test = run_exp3.make_design(train, test, cols, fixed_effects=fixed_effects)
    pred = run_exp3.fit_predict(MODEL_NAME, model, scale, x_train, train["_target"], x_test)
    base = {
        "scope": run_exp24.SCOPE,
        "step": NO_ENV_STEP["step"],
        "step_label_en": NO_ENV_STEP["step_label_en"],
        "econ_window": NO_ENV_STEP["econ_window"],
        "edu_window": NO_ENV_STEP["edu_window"],
        "env_window": "excluded",
        "uses_domain_cross": True,
        "uses_domain_threeway": False,
        "ylag_extra_terms": "none",
        "seed": run_exp24.BASE_SEED,
        "test_year": int(test_year),
        "feature_standardization": "pooled_CN_US",
        "target_standardization": "pooled_CN_US_for_Z_targets",
        "target_type": TARGET_TYPE,
        "target_value_col": TARGET_VALUE_COL,
        "model": MODEL_NAME,
    }
    return run_exp24.split_metrics(base, test, "_target", pred, include_total=True)


def run_mask_fold(
    masked_features: pd.DataFrame,
    outcomes_all: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    test_year: int,
    mask_rate: float,
    seed: int,
) -> list[dict]:
    step = STEPS[-1]
    common_panel = build_common_scale_panel_from_features(masked_features, outcomes_all, test_year)
    panel = threeway.add_domain_threeway(run_exp24.assign_windows(common_panel, combo_for(step), windows))
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    train = train_base.dropna(subset=[TARGET_VALUE_COL]).copy()
    test = test_base.dropna(subset=[TARGET_VALUE_COL]).copy()
    mean, std = run_exp24.pooled_target_stats(panel, test_year, TARGET_VALUE_COL)
    train, test = run_exp24.apply_pooled_target_standardization(train, test, TARGET_VALUE_COL, mean, std)
    cols = feature_cols(step)
    train = train.dropna(subset=cols + ["_target"]).copy()
    test = test.dropna(subset=cols + ["_target"]).copy()
    if len(train) < run_exp24.MIN_TRAIN_ROWS or len(test) == 0:
        return []
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[MODEL_NAME]
    x_train, x_test = run_exp3.make_design(train, test, cols, fixed_effects=fixed_effects)
    pred = run_exp3.fit_predict(MODEL_NAME, model, scale, x_train, train["_target"], x_test)
    base = {
        "scope": run_exp24.SCOPE,
        "mask_rate": mask_rate,
        "seed": seed,
        "test_year": int(test_year),
        "step": step["step"],
        "step_label_en": step["step_label_en"],
        "econ_window": step["econ_window"],
        "edu_window": step["edu_window"],
        "env_window": step["env_window"],
        "uses_domain_cross": True,
        "uses_domain_threeway": True,
        "ylag_extra_terms": "none",
        "feature_standardization": "pooled_CN_US",
        "target_standardization": "pooled_CN_US_for_Z_targets",
        "target_type": TARGET_TYPE,
        "target_value_col": TARGET_VALUE_COL,
        "model": MODEL_NAME,
    }
    return run_exp24.split_metrics(base, test, "_target", pred, include_total=True)


def aggregate_mask_by_seed(metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["mask_rate", "seed", "Country", "OutcomeName", "target_type", "model"]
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


def aggregate_mask_by_rate(by_seed: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["mask_rate", "Country", "OutcomeName", "target_type", "model"]
    rows = []
    for keys, group in by_seed.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["seed_n"] = int(group["seed"].nunique())
        row["prediction_n_mean"] = group["prediction_n"].mean()
        for col in ["rmse_mean", "mae_mean", "corr_mean"]:
            row[col] = group[col].mean(skipna=True)
            row[col.replace("_mean", "_sd_across_seeds")] = group[col].std(skipna=True)
        rows.append(row)
    return pd.DataFrame(rows)


def run_mask_table() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = add_cum0_14_window(run_exp24.window_lookup(windows_df))
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]
    all_rows: list[dict] = []
    for mask_rate in MASK_RATES:
        for seed in SEEDS:
            if mask_rate == 0:
                masked = features_all.copy()
            else:
                masked, _ = run_exp3.apply_random_mask(features_all, mask_rate, seed)
            for test_year in test_years:
                rows = run_mask_fold(masked, outcomes_all, windows, test_year, mask_rate, seed)
                all_rows.extend(rows)
                print(f"mask done rate={mask_rate} seed={seed} year={test_year} rows={len(rows)}", flush=True)
    metrics = pd.DataFrame(all_rows)
    by_seed = aggregate_mask_by_seed(metrics)
    by_rate = aggregate_mask_by_rate(by_seed)
    return metrics, by_seed, by_rate


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_metrics, pred_summary, pred_ranking = run_prediction_table()
    pred_metrics.to_csv(OUT_DIR / "prediction_fold_metrics.csv", index=False)
    pred_summary.to_csv(OUT_DIR / "prediction_summary_by_scope_country_outcome.csv", index=False)
    pred_ranking.to_csv(OUT_DIR / "prediction_ranking_big_table.csv", index=False)
    print("PREDICTION RANKING")
    print(
        pred_ranking[
            ["step", "step_label_en", "target_type", "mean_rmse", "max_rmse", "mean_mae", "mean_corr", "prediction_n"]
        ].to_string(index=False)
    )

    mask_metrics, mask_by_seed, mask_by_rate = run_mask_table()
    mask_metrics.to_csv(OUT_DIR / "mask_fold_metrics.csv", index=False)
    mask_by_seed.to_csv(OUT_DIR / "mask_metrics_by_seed.csv", index=False)
    mask_by_rate.to_csv(OUT_DIR / "mask_metrics_by_mask_rate.csv", index=False)
    print("MASK BY RATE")
    print(
        mask_by_rate[
            ["mask_rate", "Country", "OutcomeName", "seed_n", "rmse_mean", "mae_mean", "corr_mean"]
        ].to_string(index=False)
    )
    print("saved", OUT_DIR)


if __name__ == "__main__":
    main()
