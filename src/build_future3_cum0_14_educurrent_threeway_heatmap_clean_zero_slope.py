from __future__ import annotations

import pandas as pd

import build_future3_step2_threeway_heatmaps_clean_zero_slope as base_heatmap
import run_cum0_14_educurrent_prediction_and_mask as cum0
import run_exp24
import run_exp3
import run_step12_domain_threeway as threeway


OUT_DIR = cum0.OUT_DIR / "futurelevel3z_cum0_14_educurrent_clean_zero_slope_heatmap"
VALUE_COL = "FutureLevel3"
STEP = cum0.STEPS[-1]


def train_final_model(
    features_all: pd.DataFrame,
    outcomes_all: pd.DataFrame,
    windows: dict[str, dict[str, str]],
    step: dict,
):
    test_year = int(max(features_all["Year"].max(), outcomes_all["Year"].max())) + 1
    common = cum0.build_common_scale_panel_cum0_14(features_all, outcomes_all, test_year)
    panel = threeway.add_domain_threeway(run_exp24.assign_windows(common, cum0.combo_for(step), windows))
    cols = cum0.feature_cols(step)
    train = panel.dropna(subset=cols + [VALUE_COL]).copy()
    mean = train[VALUE_COL].mean(skipna=True)
    std = train[VALUE_COL].std(skipna=True)
    train["_target"] = (train[VALUE_COL] - mean) / std
    train = train.dropna(subset=["_target"]).copy()
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[cum0.MODEL_NAME]
    x_train, _ = run_exp3.make_design(train, train.head(0).copy(), cols, fixed_effects=fixed_effects)
    fitted = run_exp3.make_pipeline_for_model(model, scale)
    fitted.fit(x_train, train["_target"])
    return fitted, train, fixed_effects, cols


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = cum0.add_cum0_14_window(run_exp24.window_lookup(windows_df))

    base_heatmap.OUT_DIR = OUT_DIR
    base_heatmap.train_final_model = train_final_model
    result = base_heatmap.plot_step(features_all, outcomes_all, windows, STEP)
    pd.DataFrame([result]).to_csv(OUT_DIR / "heatmap_index.csv", index=False)
    print(pd.DataFrame([result]).to_string(index=False))


if __name__ == "__main__":
    main()
