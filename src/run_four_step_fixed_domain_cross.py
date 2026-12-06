from __future__ import annotations

from pathlib import Path

import pandas as pd

import run_exp24
import run_exp3
import run_inertia_cross_ablation as old


OUT_DIR = run_exp24.EXP24_DIR / "outputs_four_step_fixed_domain_cross"
MODEL_NAME = "RidgeRegionYearFE"
TARGET_SPECS = [("FutureLevel2Z", "FutureLevel2"), ("FutureLevel3Z", "FutureLevel3")]

STEPS = [
    {
        "step": "1",
        "step_label_en": "1 Baseline: current-year window + interactions among the three factors + previous-year value",
        "econ_window": "current",
        "edu_window": "current",
        "env_window": "current",
        "extra_cols": [],
    },
    {
        "step": "2",
        "step_label_en": "2 Cumulative window: fully cumulative economy/environment + current-year education + interactions among the three factors + previous-year value",
        "econ_window": "cumulative_0_14",
        "edu_window": "current",
        "env_window": "cumulative_0_14",
        "extra_cols": [],
    },
    {
        "step": "3",
        "step_label_en": "3 Add previous-year value × each of the three factors",
        "econ_window": "cumulative_0_14",
        "edu_window": "current",
        "env_window": "cumulative_0_14",
        "extra_cols": ["Ylag1_x_Econ", "Ylag1_x_Edu", "Ylag1_x_Env"],
    },
    {
        "step": "4",
        "step_label_en": "4 Add previous-year value × each of the three factors + previous-year value × pairs of factors",
        "econ_window": "cumulative_0_14",
        "edu_window": "current",
        "env_window": "cumulative_0_14",
        "extra_cols": [
            "Ylag1_x_Econ",
            "Ylag1_x_Edu",
            "Ylag1_x_Env",
            "Ylag1_x_Econ_x_Edu",
            "Ylag1_x_Econ_x_Env",
            "Ylag1_x_Edu_x_Env",
        ],
    },
]


def combo_for(step: dict) -> dict:
    return {
        "combination_name": f"step={step['step']}|econ={step['econ_window']}|edu={step['edu_window']}|env={step['env_window']}",
        "econ_window": step["econ_window"],
        "edu_window": step["edu_window"],
        "env_window": step["env_window"],
        "inertia_design": "level_lag1",
    }


def feature_cols(step: dict) -> list[str]:
    # All four steps keep ordinary domain interactions. Only Y_lag1-related
    # interaction terms vary across steps.
    return list(run_exp24.BASE_FEATURE_COLS) + list(run_exp24.INTERACTION_COLS) + list(step["extra_cols"])


def run_fold(
    common_panel: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    test_year: int,
    step: dict,
    target_type: str,
    value_col: str,
) -> list[dict]:
    panel = run_exp24.assign_windows(common_panel, combo_for(step), windows)
    panel = old.add_ylag_interactions(panel)
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    train = train_base.dropna(subset=[value_col]).copy()
    test = test_base.dropna(subset=[value_col]).copy()
    mean, std = run_exp24.pooled_target_stats(panel, test_year, value_col)
    train, test = run_exp24.apply_pooled_target_standardization(train, test, value_col, mean, std)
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
        "ylag_extra_terms": ",".join(step["extra_cols"]) if step["extra_cols"] else "none",
        "seed": run_exp24.BASE_SEED,
        "test_year": int(test_year),
        "feature_standardization": "pooled_CN_US",
        "target_standardization": "pooled_CN_US_for_Z_targets",
        "target_type": target_type,
        "target_value_col": value_col,
        "model": MODEL_NAME,
    }
    return run_exp24.split_metrics(base, test, "_target", pred, include_total=True)


def aggregate(metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "scope",
        "step",
        "step_label_en",
        "econ_window",
        "edu_window",
        "env_window",
        "uses_domain_cross",
        "ylag_extra_terms",
        "Country",
        "OutcomeName",
        "target_type",
        "target_value_col",
        "model",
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


def rank_results(summary: pd.DataFrame) -> pd.DataFrame:
    real = summary[~summary["Country"].eq("MixedTotal")].copy()
    group_cols = [
        "step",
        "step_label_en",
        "econ_window",
        "edu_window",
        "env_window",
        "uses_domain_cross",
        "ylag_extra_terms",
        "target_type",
        "target_value_col",
        "model",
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
        .sort_values(["target_type", "step"], na_position="last")
    )


def write_report(ranking: pd.DataFrame, summary: pd.DataFrame) -> None:
    def md_table(df: pd.DataFrame) -> str:
        x = df.copy()
        for c in x.columns:
            if pd.api.types.is_float_dtype(x[c]):
                x[c] = x[c].map(lambda v: "" if pd.isna(v) else f"{float(v):.3f}")
        x = x.fillna("")
        lines = ["| " + " | ".join(x.columns) + " |", "| " + " | ".join(["---"] * len(x.columns)) + " |"]
        for _, r in x.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in x.columns) + " |")
        return "\n".join(lines)

    check_rows = []
    for target, g in ranking.groupby("target_type"):
        vals = {str(r["step"]): float(r["mean_rmse"]) for _, r in g.iterrows()}
        check_rows.append(
            {
                "target_type": target,
                "step1_rmse": vals.get("1"),
                "step2_rmse": vals.get("2"),
                "step3_rmse": vals.get("3"),
                "step4_rmse": vals.get("4"),
                "any_234_better_than_1": any(vals.get(s, 999) < vals.get("1", -999) for s in ["2", "3", "4"]),
                "any_34_better_than_2": any(vals.get(s, 999) < vals.get("2", -999) for s in ["3", "4"]),
            }
        )
    check = pd.DataFrame(check_rows)
    check.to_csv(OUT_DIR / "four_step_condition_check.csv", index=False)
    lines = [
        "# Revised four-step model results",
        "",
        "Revision: all four specifications include the ordinary interactions among the three factors, `Econ×Edu`, `Econ×Env`, and `Edu×Env`; only the windows and interactions involving the previous-year value vary.",
        "",
        "## Overall summary table",
        "",
        md_table(
            ranking[
                [
                    "step",
                    "step_label_en",
                    "target_type",
                    "mean_rmse",
                    "max_rmse",
                    "mean_corr",
                    "min_corr",
                    "prediction_n",
                ]
            ]
        ),
        "",
        "## Condition screening",
        "",
        md_table(check),
        "",
    ]
    # Documentation is centralized in the package-root README.md; CSV outputs remain unchanged.


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = run_exp24.window_lookup(windows_df)
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]
    rows: list[dict] = []
    for step in STEPS:
        for target_type, value_col in TARGET_SPECS:
            for test_year in test_years:
                common_panel = run_exp24.build_common_scale_panel(features_all, outcomes_all, test_year)
                fold_rows = run_fold(common_panel, windows, test_year, step, target_type, value_col)
                rows.extend(fold_rows)
                print(
                    f"done step={step['step']} target={target_type} year={test_year} rows={len(fold_rows)}",
                    flush=True,
                )
    metrics = pd.DataFrame(rows)
    summary = aggregate(metrics)
    ranking = rank_results(summary)
    metrics.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "summary_by_scope_country_outcome.csv", index=False)
    ranking.to_csv(OUT_DIR / "ranking_big_table.csv", index=False)
    write_report(ranking, summary)
    print(ranking[["step", "step_label_en", "target_type", "mean_rmse", "max_rmse", "mean_corr", "min_corr"]].to_string(index=False))


if __name__ == "__main__":
    main()
