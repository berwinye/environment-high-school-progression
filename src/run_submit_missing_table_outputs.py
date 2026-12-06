from __future__ import annotations

import pandas as pd

import run_cum0_14_educurrent_prediction_and_mask as cum0
import run_exp24
import run_exp3
import run_step12_domain_threeway as threeway


ECON_CUM_ENV_CURRENT_STEP = {
    "step": "econ_cum0_14_env_current",
    "step_label_en": "Economic cumulative-window comparison model: economy accumulated from the current year to 14 years earlier + current-year environment + current-year education + previous-year value",
    "econ_window": "cumulative_0_14",
    "edu_window": "current",
    "env_window": "current",
    "use_ylag": True,
}


def run_econ_cumulative_comparison() -> None:
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = cum0.add_cum0_14_window(run_exp24.window_lookup(windows_df))
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]
    rows: list[dict] = []
    for test_year in test_years:
        common_panel = cum0.build_common_scale_panel_cum0_14(features_all, outcomes_all, test_year)
        rows.extend(cum0.run_fold(common_panel, windows, test_year, ECON_CUM_ENV_CURRENT_STEP))
    metrics = pd.DataFrame(rows)
    summary = threeway.aggregate(metrics)
    ranking = threeway.rank_results(summary)
    cum0.OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(cum0.OUT_DIR / "temp_econcum_envcurrent_prediction_fold_metrics.csv", index=False)
    summary.to_csv(cum0.OUT_DIR / "temp_econcum_envcurrent_prediction_summary.csv", index=False)
    ranking.to_csv(cum0.OUT_DIR / "temp_econcum_envcurrent_prediction_ranking.csv", index=False)


def run_no_env_mask_table() -> None:
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = cum0.add_cum0_14_window(run_exp24.window_lookup(windows_df))
    test_years = [int(y) for y in sorted(outcomes_all["Year"].unique()) if int(y) >= 2018]
    rows: list[dict] = []
    for mask_rate in cum0.MASK_RATES:
        for seed in cum0.SEEDS:
            masked = features_all.copy() if mask_rate == 0 else run_exp3.apply_random_mask(features_all, mask_rate, seed)[0]
            for test_year in test_years:
                common_panel = cum0.build_common_scale_panel_from_features(masked, outcomes_all, test_year)
                fold_rows = cum0.run_no_env_fold(common_panel, windows, test_year)
                for row in fold_rows:
                    row["mask_rate"] = mask_rate
                    row["seed"] = seed
                rows.extend(fold_rows)
    metrics = pd.DataFrame(rows)
    by_seed = cum0.aggregate_mask_by_seed(metrics)
    by_rate = cum0.aggregate_mask_by_rate(by_seed)
    cum0.OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(cum0.OUT_DIR / "no_env_cum0_14_educurrent_mask_fold_metrics.csv", index=False)
    by_seed.to_csv(cum0.OUT_DIR / "no_env_cum0_14_educurrent_mask_metrics_by_seed.csv", index=False)
    by_rate.to_csv(cum0.OUT_DIR / "no_env_cum0_14_educurrent_mask_metrics_by_mask_rate.csv", index=False)


def main() -> None:
    run_econ_cumulative_comparison()
    run_no_env_mask_table()
    print("saved missing table outputs", cum0.OUT_DIR)


if __name__ == "__main__":
    main()
