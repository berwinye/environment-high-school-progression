from __future__ import annotations

from pathlib import Path
import shutil
import json

import pandas as pd
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "outputs_cum0_14_educurrent_prediction_and_mask"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(TABLES / f"{stem}.csv", index=False, encoding="utf-8-sig")


# Paper Table S4: use the MixedTotal rolling-validation definition stated in the paper.
pred = pd.read_csv(OUT / "prediction_summary_by_scope_country_outcome.csv")
econ = pd.read_csv(OUT / "temp_econcum_envcurrent_prediction_summary.csv")
pred = pd.concat([pred, econ], ignore_index=True)
order = ["0", "1", "econ_cum0_14_env_current", "2_cum0_14", "2_cum0_14_no_env"]
labels = {
    "0": "Current-year model without inertia",
    "1": "Current-year model with inertia",
    "econ_cum0_14_env_current": "Economic cumulative-window comparison model",
    "2_cum0_14": "Model including an environmental cumulative window",
    "2_cum0_14_no_env": "No-environment comparison model",
}
rows = []
for step in order:
    d = pred[pred["step"].astype(str) == step]
    mixed = d[d["Country"] == "MixedTotal"].iloc[0]
    country_rows = d[d["Country"].isin(["CN", "US"])]
    rows.append({
        "Model_setting": labels[step],
        "Mean_RMSE": mixed["rmse_mean"],
        "Maximum_RMSE": country_rows["rmse_mean"].max(),
        "Mean_MAE": mixed["mae_mean"],
        "Mean_Corr": mixed["corr_mean"],
        "N_pred": int(mixed["prediction_n"]),
    })
s3 = pd.DataFrame(rows)
save_table(s3, "Table_S4_prediction_performance")


# Paper Table S5: main model and no-environment model, all three reporting scopes.
scope_labels = {"MixedTotal": "Overall", "CN": "China", "US": "United States"}
mask_parts = []
for model_label, filename in [
    ("Main model with environment", "mask_metrics_by_mask_rate.csv"),
    ("No-environment comparison model", "no_env_cum0_14_educurrent_mask_metrics_by_mask_rate.csv"),
]:
    d = pd.read_csv(OUT / filename)
    d = d[d["Country"].isin(scope_labels)].copy()
    d["Model"] = model_label
    d["Masking_rate"] = (d["mask_rate"] * 100).round().astype(int).astype(str) + "%"
    d["Scope"] = d["Country"].map(scope_labels)
    d = d.rename(columns={
        "prediction_n_mean": "N_pred", "rmse_mean": "RMSE",
        "mae_mean": "MAE", "corr_mean": "Corr",
        "rmse_sd_across_seeds": "RMSE_SD_across_seeds",
        "mae_sd_across_seeds": "MAE_SD_across_seeds",
        "corr_sd_across_seeds": "Corr_SD_across_seeds",
        "seed_n": "Random_seed_count",
    })
    d["_scope_order"] = d["Country"].map({"MixedTotal": 0, "CN": 1, "US": 2})
    d = d.sort_values(["_scope_order", "mask_rate"])
    mask_parts.append(d[["Model", "Masking_rate", "Scope", "N_pred", "RMSE", "MAE", "Corr",
                         "Random_seed_count", "RMSE_SD_across_seeds", "MAE_SD_across_seeds", "Corr_SD_across_seeds"]])
s4 = pd.concat(mask_parts, ignore_index=True)
save_table(s4, "Table_S5_random_masking")


# Paper Table S6: heatmap empirical-support summaries.
heat_dir = OUT / "futurelevel3z_cum0_14_educurrent_clean_zero_slope_heatmap" / \
    "step2_cum0_14_FutureLevel3Z_median_inertia_domain_threeway"
heat = pd.read_csv(heat_dir / "summary.csv")
s5 = heat[["RowScope", "supported_share", "effect_mean_supported", "effect_min_supported",
           "effect_max_supported", "positive_share_supported"]].rename(columns={
    "RowScope": "Scope", "supported_share": "Valid_region_share",
    "effect_mean_supported": "Mean_environment_effect", "effect_min_supported": "Minimum_effect",
    "effect_max_supported": "Maximum_effect", "positive_share_supported": "Positive_region_share",
})
s5["Scope"] = s5["Scope"].map({"Overall": "Overall", "CN": "China", "US": "United States"})
save_table(s5, "Table_S6_heatmap_valid_region")


# Paper Table S7: country-specific 2024 q30 -> q70 map contrast.
effects = pd.read_csv(OUT / "region_maps" / "cum0_14_educurrent_2024_observed_condition_maps" /
                      "cum0_14_2024_region_effects.csv")
q = effects[(effects["map_spec"] == "country_2024_env_quantile_interval") &
            (effects["interval"] == "q30_q70")]
s6 = q.groupby("Country", sort=False)["EnvEffect"].agg(
    Region_count="count", Mean_environment_effect="mean", Median="median", Minimum="min", Maximum="max", Variance="var"
).reset_index().rename(columns={"Country": "Country"})
s6["Country"] = s6["Country"].map({"CN": "China", "US": "United States"})
save_table(s6, "Table_S7_map_effect_summary")


# Quantify the two directional patterns described in the paper on supported cells.
claim_rows = []
for scope in ["Overall", "CN", "US"]:
    d = pd.read_csv(heat_dir / f"{scope}_environment_effect.csv")
    d = d[d["support_connected_3d"]].copy()
    fit = LinearRegression().fit(d[["Econ_selected", "Edu_selected"]], d["Effect"])
    claim_rows.append({
        "Scope": {"Overall": "Overall", "CN": "China", "US": "United States"}[scope],
        "Valid_grid_cell_count": len(d),
        "Economic_direction_coefficient": fit.coef_[0],
        "Educational_direction_coefficient": fit.coef_[1],
        "Linear_fit_R2": fit.score(d[["Econ_selected", "Edu_selected"]], d["Effect"]),
        "Higher_economy_stronger_environment_effect": bool(fit.coef_[0] > 0),
        "Higher_education_weaker_environment_effect": bool(fit.coef_[1] < 0),
    })
claims = pd.DataFrame(claim_rows)
save_table(claims, "claim_direction_checks")


# Tables S1-S3 are descriptive metadata, not experimental outputs.
metadata = json.loads((ROOT / "config" / "descriptive_tables.json").read_text())
for name, table in metadata.items():
    save_table(pd.DataFrame(table["rows"], columns=table["header"]), name)


figure_sources = {
    "Figure_1_environment_effect_heatmap.png": heat_dir /
        "environment_effect_step2_cum0_14_FutureLevel3Z_median_inertia_domain_threeway_clean_zero_slope.png",
    "Figure_2_2024_spatial_map.png": OUT / "region_maps" /
        "cum0_14_educurrent_2024_observed_condition_maps" / "country_2024_env_quantile_interval" /
        "map_country_2024_env_quantile_interval_q30_q70.png",
    "Figure_3_2024_country_context_heatmaps.png": OUT / "region_maps" /
        "cum0_14_educurrent_2024_observed_condition_maps" / "country_context_heatmaps_2024" /
        "country_context_2024_environment_effect_heatmaps.png",
}
for name, source in figure_sources.items():
    if not source.exists():
        raise FileNotFoundError(source)
    shutil.copy2(source, FIGURES / name)

print("Tables written to", TABLES)
print("Figures copied to", FIGURES)
print("\nTable S4\n", s3.to_string(index=False))
print("\nTable S6\n", s5.to_string(index=False))
print("\nTable S7\n", s6.to_string(index=False))
print("\nClaim checks\n", claims.to_string(index=False))
