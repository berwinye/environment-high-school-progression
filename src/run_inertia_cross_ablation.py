from __future__ import annotations

from pathlib import Path

import pandas as pd

import run_exp24
import run_exp3


EXP24_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP24_DIR / "outputs_inertia_cross_ablation"

MODEL_NAME = "RidgeRegionYearFE"
TARGET_SPECS = [
    ("FutureLevel2Z", "FutureLevel2"),
    ("FutureLevel3Z", "FutureLevel3"),
]

EXPERIMENT_SETTINGS = [
    {
        "experiment": "baseline_current_no_cross",
        "experiment_label_en": "Baseline: no interactions, current-year economy/education/environment",
        "econ_window": "current",
        "edu_window": "current",
        "env_window": "current",
        "use_domain_cross": False,
    },
    {
        "experiment": "cumulative_no_cross",
        "experiment_label_en": "No interactions: fully cumulative economy/environment, current-year education",
        "econ_window": "cumulative_0_14",
        "edu_window": "current",
        "env_window": "cumulative_0_14",
        "use_domain_cross": False,
    },
    {
        "experiment": "cumulative_with_cross",
        "experiment_label_en": "With interactions: fully cumulative economy/environment, current-year education",
        "econ_window": "cumulative_0_14",
        "edu_window": "current",
        "env_window": "cumulative_0_14",
        "use_domain_cross": True,
    },
]

INERTIA_DESIGNS = [
    {
        "inertia_design": "ylag_only",
        "inertia_label_en": "Add only the previous-year value",
        "extra_cols": [],
    },
    {
        "inertia_design": "ylag_domain_interactions",
        "inertia_label_en": "Previous-year value + previous-year value × economy/education/environment",
        "extra_cols": ["Ylag1_x_Econ", "Ylag1_x_Edu", "Ylag1_x_Env"],
    },
    {
        "inertia_design": "ylag_domain_pair_interactions",
        "inertia_label_en": "Previous-year value + previous-year value × each of the three factors + previous-year value × pairs of factors",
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


def add_ylag_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Ylag1_x_Econ"] = out["Y_lag1"] * out["Econ_selected"]
    out["Ylag1_x_Edu"] = out["Y_lag1"] * out["Edu_selected"]
    out["Ylag1_x_Env"] = out["Y_lag1"] * out["Env_selected"]
    out["Ylag1_x_Econ_x_Edu"] = out["Y_lag1"] * out["Econ_selected"] * out["Edu_selected"]
    out["Ylag1_x_Econ_x_Env"] = out["Y_lag1"] * out["Econ_selected"] * out["Env_selected"]
    out["Ylag1_x_Edu_x_Env"] = out["Y_lag1"] * out["Edu_selected"] * out["Env_selected"]
    return out


def combo_for(setting: dict) -> dict:
    return {
        "combination_name": (
            f"econ={setting['econ_window']}|edu={setting['edu_window']}|env={setting['env_window']}"
        ),
        "econ_window": setting["econ_window"],
        "edu_window": setting["edu_window"],
        "env_window": setting["env_window"],
        "inertia_design": "level_lag1",
    }


def feature_cols(setting: dict, inertia: dict) -> list[str]:
    cols = list(run_exp24.BASE_FEATURE_COLS)
    if setting["use_domain_cross"]:
        cols += run_exp24.INTERACTION_COLS
    cols += inertia["extra_cols"]
    return cols


def run_fold(
    common_panel: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    test_year: int,
    setting: dict,
    inertia: dict,
    target_type: str,
    value_col: str,
) -> list[dict]:
    panel = run_exp24.assign_windows(common_panel, combo_for(setting), windows)
    panel = add_ylag_interactions(panel)
    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()
    train = train_base.dropna(subset=[value_col]).copy()
    test = test_base.dropna(subset=[value_col]).copy()

    mean, std = run_exp24.pooled_target_stats(panel, test_year, value_col)
    train, test = run_exp24.apply_pooled_target_standardization(train, test, value_col, mean, std)
    cols = feature_cols(setting, inertia)
    train = train.dropna(subset=cols + ["_target"]).copy()
    test = test.dropna(subset=cols + ["_target"]).copy()
    if len(train) < run_exp24.MIN_TRAIN_ROWS or len(test) == 0:
        return []

    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[MODEL_NAME]
    x_train, x_test = run_exp3.make_design(train, test, cols, fixed_effects=fixed_effects)
    pred = run_exp3.fit_predict(MODEL_NAME, model, scale, x_train, train["_target"], x_test)
    base = {
        "scope": run_exp24.SCOPE,
        "experiment": setting["experiment"],
        "experiment_label_en": setting["experiment_label_en"],
        "econ_window": setting["econ_window"],
        "edu_window": setting["edu_window"],
        "env_window": setting["env_window"],
        "use_domain_cross": bool(setting["use_domain_cross"]),
        "inertia_design": inertia["inertia_design"],
        "inertia_label_en": inertia["inertia_label_en"],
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
        "experiment",
        "experiment_label_en",
        "econ_window",
        "edu_window",
        "env_window",
        "use_domain_cross",
        "inertia_design",
        "inertia_label_en",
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
        "experiment",
        "experiment_label_en",
        "econ_window",
        "edu_window",
        "env_window",
        "use_domain_cross",
        "inertia_design",
        "inertia_label_en",
        "target_type",
        "target_value_col",
        "model",
        "feature_standardization",
        "target_standardization",
    ]
    ranking = (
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
    return ranking


def write_markdown(ranking: pd.DataFrame, summary: pd.DataFrame) -> None:
    def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
        if df.empty:
            return "_No results_"
        out = df.copy()
        for col in out.columns:
            if pd.api.types.is_float_dtype(out[col]):
                out[col] = out[col].map(lambda x: "" if pd.isna(x) else format(float(x), floatfmt))
        out = out.fillna("")
        headers = [str(c) for c in out.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in out.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in out.columns) + " |")
        return "\n".join(lines)

    cols = [
        "inertia_label_en",
        "experiment_label_en",
        "target_type",
        "mean_rmse",
        "max_rmse",
        "mean_corr",
        "min_corr",
        "prediction_n",
    ]
    lines = [
        "# Inertia and interaction-term ablation results",
        "",
        "The model is fixed as `RidgeRegionYearFE`; the second-tier undergraduate admission rate is predicted for China and the progression rate for the United States; targets are Z-scores standardized using pooled Chinese and US data.",
        "",
        "Here, \"interactions\" refers to the ordinary interactions among the three factors: `economy×education`, `economy×environment`, and `education×environment`.",
        "Variables such as `previous-year value×economy×education` are included in the inertia-interaction specification itself.",
        "",
        "## Summary table: predictive performance averaged across China and the United States",
        "",
        md_table(ranking[cols]),
        "",
        "## Results by country",
        "",
        md_table(
            summary[
                [
                    "inertia_label_en",
                    "experiment_label_en",
                    "target_type",
                    "Country",
                    "OutcomeName",
                    "prediction_n",
                    "rmse_mean",
                    "mae_mean",
                    "corr_mean",
                ]
            ].sort_values(["target_type", "inertia_label_en", "experiment_label_en", "Country"])
        ),
        "",
    ]
    # Documentation is centralized in the package-root README.md; CSV outputs remain unchanged.


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = run_exp24.window_lookup(windows_df)
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]
    rows: list[dict] = []
    for setting in EXPERIMENT_SETTINGS:
        for inertia in INERTIA_DESIGNS:
            for target_type, value_col in TARGET_SPECS:
                for test_year in test_years:
                    common_panel = run_exp24.build_common_scale_panel(features_all, outcomes_all, test_year)
                    fold_rows = run_fold(common_panel, windows, test_year, setting, inertia, target_type, value_col)
                    rows.extend(fold_rows)
                    print(
                        f"done exp={setting['experiment']} inertia={inertia['inertia_design']} "
                        f"target={target_type} year={test_year} rows={len(fold_rows)}",
                        flush=True,
                    )
    metrics = pd.DataFrame(rows)
    summary = aggregate(metrics)
    ranking = rank_results(summary)
    metrics.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "summary_by_scope_country_outcome.csv", index=False)
    ranking.to_csv(OUT_DIR / "ranking_big_table.csv", index=False)
    write_markdown(ranking, summary)
    print("\nRanking:")
    print(
        ranking[
            [
                "inertia_label_en",
                "experiment_label_en",
                "target_type",
                "mean_rmse",
                "max_rmse",
                "mean_corr",
                "min_corr",
                "prediction_n",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
