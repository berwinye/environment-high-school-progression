from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

import build_future3_step2_threeway_heatmaps_clean_zero_slope as heat
import run_cum0_14_educurrent_prediction_and_mask as cum0
import run_exp24
import run_exp3
import run_step12_domain_threeway as threeway
from build_region_environment_effect_maps import GEO_DIR, china_key


plt.rcParams["font.sans-serif"] = ["Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = cum0.OUT_DIR / "region_maps" / "cum0_14_educurrent_2024_observed_condition_maps"
VALUE_COL = "FutureLevel3"
STEP = cum0.STEPS[-1]
SCENARIO_YEAR = 2024
OUTCOME_BY_COUNTRY = {"CN": "ErbenRate", "US": "GraduationRate"}
INTERVALS = (
    [(30, 40), (40, 50), (50, 60), (60, 70)]
    + [(30, 50), (40, 60), (50, 70)]
    + [(30, 60), (40, 70)]
    + [(30, 70)]
)


def load_model_and_panel():
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = cum0.add_cum0_14_window(run_exp24.window_lookup(windows_df))
    test_year = int(max(features_all["Year"].max(), outcomes_all["Year"].max())) + 1
    common = cum0.build_common_scale_panel_cum0_14(features_all, outcomes_all, test_year)
    panel = threeway.add_domain_threeway(run_exp24.assign_windows(common, cum0.combo_for(STEP), windows))
    cols = cum0.feature_cols(STEP)
    train = panel.dropna(subset=cols + [VALUE_COL]).copy()
    mean = train[VALUE_COL].mean(skipna=True)
    std = train[VALUE_COL].std(skipna=True)
    train["_target"] = (train[VALUE_COL] - mean) / std
    train = train.dropna(subset=["_target"]).copy()
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[cum0.MODEL_NAME]
    x_train, _ = run_exp3.make_design(train, train.head(0).copy(), cols, fixed_effects=fixed_effects)
    fitted = run_exp3.make_pipeline_for_model(model, scale)
    fitted.fit(x_train, train["_target"])
    return fitted, train, panel, fixed_effects, cols


def encode_for_fitted_model(
    model,
    train: pd.DataFrame,
    grid: pd.DataFrame,
    cols: list[str],
    fixed_effects: bool,
) -> pd.DataFrame:
    x_grid = heat.encode(train, grid, cols, fixed_effects)
    feature_names = None
    for step in model.named_steps.values():
        feature_names = getattr(step, "feature_names_in_", None)
        if feature_names is not None:
            break
    if feature_names is None:
        return x_grid
    return x_grid.reindex(columns=list(feature_names), fill_value=0)


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Econ_x_Edu"] = out["Econ_selected"] * out["Edu_selected"]
    out["Econ_x_Env"] = out["Econ_selected"] * out["Env_selected"]
    out["Edu_x_Env"] = out["Edu_selected"] * out["Env_selected"]
    out["Econ_x_Edu_x_Env"] = out["Econ_selected"] * out["Edu_selected"] * out["Env_selected"]
    return out


def base_2024_rows(panel: pd.DataFrame) -> pd.DataFrame:
    rows = panel[panel["Year"].eq(SCENARIO_YEAR)].copy()
    rows = rows[rows["Country"].isin(["CN", "US"])].copy()
    rows["OutcomeName"] = rows["Country"].map(OUTCOME_BY_COUNTRY)
    needed = [
        "Country",
        "Region",
        "OutcomeName",
        "Year",
        "Econ_selected",
        "Edu_selected",
        "Env_selected",
        "Y_lag1",
        "Econ_n",
        "Edu_n",
        "Env_n",
    ]
    rows = rows.dropna(subset=needed).copy()
    return rows[needed]


def country_env_quantiles(rows_2024: pd.DataFrame) -> dict[str, dict[int, float]]:
    return {
        country: {q: float(g["Env_selected"].quantile(q / 100)) for q in range(30, 71, 10)}
        for country, g in rows_2024.groupby("Country", sort=False)
    }


def country_env_sd(rows_2024: pd.DataFrame) -> dict[str, float]:
    return {country: float(g["Env_selected"].std()) for country, g in rows_2024.groupby("Country", sort=False)}


def build_scenarios(rows_2024: pd.DataFrame) -> pd.DataFrame:
    env_q = country_env_quantiles(rows_2024)
    env_sd = country_env_sd(rows_2024)
    grids: list[pd.DataFrame] = []

    for qlo, qhi in INTERVALS:
        parts = []
        for country, g in rows_2024.groupby("Country", sort=False):
            for scenario, value in [("env_low", env_q[country][qlo]), ("env_high", env_q[country][qhi])]:
                item = g.copy()
                item["scenario"] = scenario
                item["map_spec"] = "country_2024_env_quantile_interval"
                item["interval"] = f"q{qlo}_q{qhi}"
                item["q_low"] = qlo
                item["q_high"] = qhi
                item["Env_baseline_2024"] = g["Env_selected"].to_numpy()
                item["Env_selected"] = value
                item["Env_low_value"] = env_q[country][qlo]
                item["Env_high_value"] = env_q[country][qhi]
                item["EnvDelta"] = env_q[country][qhi] - env_q[country][qlo]
                parts.append(item)
        grids.append(pd.concat(parts, ignore_index=True))

    for country, g in rows_2024.groupby("Country", sort=False):
        env_low_values = g["Env_selected"].to_numpy()
        env_high_values = env_low_values + env_sd[country]
        for scenario in ["env_low", "env_high"]:
            item = g.copy()
            item["scenario"] = scenario
            item["map_spec"] = "observed_2024_env_plus_country_1sd"
            item["interval"] = "observed_plus_1sd"
            item["q_low"] = -1
            item["q_high"] = -1
            item["Env_baseline_2024"] = g["Env_selected"].to_numpy()
            item["Env_low_value"] = env_low_values
            item["Env_high_value"] = env_high_values
            if scenario == "env_high":
                item["Env_selected"] = env_high_values
            item["EnvDelta"] = env_sd[country]
            grids.append(item)

    all_grid = pd.concat(grids, ignore_index=True)
    all_grid["condition_slug"] = "observed_2024"
    all_grid["econ_source"] = "region 2024 Econ_cum0_14"
    all_grid["edu_source"] = "region 2024 Edu_current"
    all_grid["env_source"] = "region 2024 Env_cum0_14 or country 2024 Env_cum0_14 quantiles"
    all_grid["ylag_source"] = "region 2024 Y_lag1"
    return add_interactions(all_grid)


def compute_effects(model, train: pd.DataFrame, panel: pd.DataFrame, fixed_effects: bool, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_2024 = base_2024_rows(panel)
    grid = build_scenarios(rows_2024)
    pred = model.predict(encode_for_fitted_model(model, train, grid, cols, fixed_effects))
    pred_df = grid[
        [
            "Country",
            "Region",
            "OutcomeName",
            "Year",
            "scenario",
            "map_spec",
            "condition_slug",
            "interval",
            "q_low",
            "q_high",
            "Econ_selected",
            "Edu_selected",
            "Y_lag1",
            "Env_baseline_2024",
            "Env_low_value",
            "Env_high_value",
            "EnvDelta",
            "econ_source",
            "edu_source",
            "env_source",
            "ylag_source",
        ]
    ].copy()
    pred_df["Predicted"] = np.asarray(pred).reshape(-1)
    wide = pred_df.pivot_table(
        index=[
            "Country",
            "Region",
            "OutcomeName",
            "Year",
            "map_spec",
            "condition_slug",
            "interval",
            "q_low",
            "q_high",
            "Econ_selected",
            "Edu_selected",
            "Y_lag1",
            "Env_baseline_2024",
            "Env_low_value",
            "Env_high_value",
            "EnvDelta",
            "econ_source",
            "edu_source",
            "env_source",
            "ylag_source",
        ],
        columns="scenario",
        values="Predicted",
        aggfunc="mean",
    ).reset_index()
    wide = run_exp3.sort_region_rows(wide, [col for col in wide.columns if col not in {"env_high", "env_low"}])
    wide["EnvEffect"] = wide["env_high"] - wide["env_low"]
    return pred_df, wide


def load_geos(effects: pd.DataFrame, map_spec: str, interval: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    selected = effects[effects["map_spec"].eq(map_spec) & effects["interval"].eq(interval)].copy()
    cn = gpd.read_file(GEO_DIR / "china_provinces.geojson")
    cn["Region"] = cn["name"].map(china_key)
    cn = cn.merge(selected[selected["Country"].eq("CN")][["Region", "EnvEffect"]], on="Region", how="left")
    us = gpd.read_file(GEO_DIR / "usa_all_states_geoboundaries.geojson").rename(columns={"State_name": "Region"})
    us = us.merge(selected[selected["Country"].eq("US")][["Region", "EnvEffect"]], on="Region", how="left")
    return cn, us


def largest_part_bounds(gdf: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    parts = gdf.explode(index_parts=False).copy()
    parts["_area"] = parts.geometry.area
    geom = parts.sort_values("_area", ascending=False).iloc[0].geometry
    return geom.bounds


def plot_map(effects: pd.DataFrame, map_spec: str, interval: str, out_path: Path) -> None:
    cn, us = load_geos(effects, map_spec, interval)
    conus = us[~us["Region"].isin(["Alaska", "Hawaii"])].copy()
    alaska = us[us["Region"].eq("Alaska")].copy()
    hawaii = us[us["Region"].eq("Hawaii")].copy()
    values = pd.concat([cn["EnvEffect"], us["EnvEffect"]], ignore_index=True).dropna()
    vmax = float(values.abs().max()) if len(values) else 1.0
    vmax = max(vmax, 1e-9)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig = plt.figure(figsize=(15.4, 7.2))
    ax_cn = fig.add_axes([0.035, 0.11, 0.41, 0.78])
    ax_us = fig.add_axes([0.49, 0.37, 0.37, 0.47])
    ax_ak = fig.add_axes([0.45, 0.01, 0.34, 0.35])
    ax_hi = fig.add_axes([0.70, 0.01, 0.25, 0.35])
    cax = fig.add_axes([0.90, 0.24, 0.022, 0.52])

    for ax, gdf, title in [(ax_cn, cn, "China"), (ax_us, conus, "United States")]:
        gdf.plot(ax=ax, color="#eeeeee", edgecolor="#8a8a8a", linewidth=0.45)
        gdf.dropna(subset=["EnvEffect"]).plot(
            ax=ax,
            column="EnvEffect",
            cmap="RdBu_r",
            norm=norm,
            edgecolor="#8a8a8a",
            linewidth=0.45,
        )
        ax.set_title(title, fontsize=17, fontweight="bold")
        ax.set_axis_off()

    minx, miny, maxx, maxy = conus.total_bounds
    ax_us.set_xlim(minx - 1.2, maxx + 1.2)
    ax_us.set_ylim(miny - 0.8, maxy + 0.8)

    for ax, gdf, title in [(ax_ak, alaska, "Alaska"), (ax_hi, hawaii, "Hawaii")]:
        if not gdf.empty:
            gdf.plot(ax=ax, color="#eeeeee", edgecolor="#8a8a8a", linewidth=0.35)
            gdf.dropna(subset=["EnvEffect"]).plot(
                ax=ax,
                column="EnvEffect",
                cmap="RdBu_r",
                norm=norm,
                edgecolor="#8a8a8a",
                linewidth=0.35,
            )
            minx, miny, maxx, maxy = largest_part_bounds(gdf)
            xpad = (maxx - minx) * 0.18
            ypad = (maxy - miny) * 0.42
            ax.set_xlim(minx - xpad, maxx + xpad)
            ax.set_ylim(miny - ypad, maxy + ypad)
            label_x = (minx + maxx) / 2
            label_y = maxy + ypad * 0.52
            ax.text(
                label_x,
                label_y,
                title,
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )
        ax.set_axis_off()

    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm)
    sm._A = []
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Pred(high environment) - Pred(low environment)", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=340, bbox_inches="tight")
    # Canonical paper figures are PNG; no nondeterministic PDF metadata is exported.
    plt.close(fig)


def summarize(effects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in effects.groupby(["map_spec", "interval", "Country"], sort=False):
        map_spec, interval, country = keys
        rows.append(
            {
                "map_spec": map_spec,
                "interval": interval,
                "Country": country,
                "mean": float(g["EnvEffect"].mean()),
                "median": float(g["EnvEffect"].median()),
                "min": float(g["EnvEffect"].min()),
                "max": float(g["EnvEffect"].max()),
                "positive_share": float((g["EnvEffect"] > 0).mean()),
                "env_delta_mean": float(g["EnvDelta"].mean()),
                "n": int(g["EnvEffect"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def make_contact_sheet() -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    map_spec = "country_2024_env_quantile_interval"
    imgs = []
    for qlo, qhi in INTERVALS:
        interval = f"q{qlo}_q{qhi}"
        path = OUT_DIR / map_spec / f"map_{map_spec}_{interval}.png"
        img = Image.open(path).convert("RGB")
        img.thumbnail((760, 360), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (780, 410), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), interval.replace("_", "-"), fill="black")
        canvas.paste(img, (10, 40))
        imgs.append(canvas)
    sheet = Image.new("RGB", (1560, 410 * 5), "white")
    for idx, img in enumerate(imgs):
        sheet.paste(img, ((idx % 2) * 780, (idx // 2) * 410))
    sheet.save(OUT_DIR / map_spec / "all_interval_maps_contact_sheet.png", quality=95)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, train, panel, fixed_effects, cols = load_model_and_panel()
    predictions, effects = compute_effects(model, train, panel, fixed_effects, cols)
    predictions.to_csv(OUT_DIR / "cum0_14_2024_scenario_predictions.csv", index=False)
    effects.to_csv(OUT_DIR / "cum0_14_2024_region_effects.csv", index=False)
    summary = summarize(effects)
    summary.to_csv(OUT_DIR / "cum0_14_2024_region_map_summary.csv", index=False)
    for qlo, qhi in INTERVALS:
        interval = f"q{qlo}_q{qhi}"
        plot_map(
            effects,
            "country_2024_env_quantile_interval",
            interval,
            OUT_DIR / "country_2024_env_quantile_interval" / f"map_country_2024_env_quantile_interval_{interval}.png",
        )
    plot_map(
        effects,
        "observed_2024_env_plus_country_1sd",
        "observed_plus_1sd",
        OUT_DIR / "observed_2024_env_plus_country_1sd" / "map_observed_2024_env_plus_country_1sd.png",
    )
    make_contact_sheet()
    print(summary.to_string(index=False))
    print("saved", OUT_DIR)


if __name__ == "__main__":
    main()
