from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from shapely.ops import transform as geom_transform

import build_future3_step2_threeway_heatmaps_clean_zero_slope as heat
import run_exp24
import run_exp3
import run_four_step_fixed_domain_cross as fixed

plt.rcParams["font.sans-serif"] = ["Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


ROOT = Path(__file__).resolve().parents[1]
GEO_DIR = ROOT / "data" / "geo"
OUT_DIR = (
    run_exp24.EXP24_DIR
    / "outputs_step12_domain_threeway"
    / "futurelevel3z_step2_clean_zero_slope_heatmap"
    / "region_maps"
)
ROWS = {"CN": ("China", "ErbenRate"), "US": ("United States", "GraduationRate")}
US_ABBR = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}


def china_key(name: str) -> str:
    out = str(name)
    for token in [" Special Administrative Region", " Uyghur Autonomous Region", " Zhuang Autonomous Region", " Hui Autonomous Region", " Autonomous Region", " Province", " Municipality"]:
        out = out.replace(token, "")
    return out


def representative_rows(train: pd.DataFrame, country: str) -> tuple[pd.DataFrame, dict[str, float]]:
    g = train[train["Country"].eq(country)].copy()
    year = int(round(float(g["Year"].median())))
    env_low = float(g["Env_selected"].quantile(0.30))
    env_high = float(g["Env_selected"].quantile(0.70))
    rows = []
    for region, rg in g.groupby("Region", sort=False):
        base = {
            "Country": country,
            "Region": region,
            "OutcomeName": ROWS[country][1],
            "Year": year,
            "Econ_selected": float(rg["Econ_selected"].median()),
            "Edu_selected": float(rg["Edu_selected"].median()),
            "Econ_n": float(rg["Econ_n"].median()),
            "Edu_n": float(rg["Edu_n"].median()),
            "Env_n": float(rg["Env_n"].median()),
            "Y_lag1": float(rg["Y_lag1"].median()),
        }
        for scenario, env in [("env_low", env_low), ("env_high", env_high)]:
            item = dict(base)
            item["scenario"] = scenario
            item["Env_selected"] = env
            item["Econ_x_Edu"] = item["Econ_selected"] * item["Edu_selected"]
            item["Econ_x_Env"] = item["Econ_selected"] * item["Env_selected"]
            item["Edu_x_Env"] = item["Edu_selected"] * item["Env_selected"]
            rows.append(item)
    info = {
        "year_used": year,
        "env_q30": env_low,
        "env_q70": env_high,
        "region_n": float(g["Region"].nunique()),
    }
    return pd.DataFrame(rows), info


def compute_region_effects() -> pd.DataFrame:
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = run_exp24.window_lookup(windows_df)
    step = [item for item in fixed.STEPS if item["step"] == "2"][0]
    model, train, fixed_effects, cols = heat.train_final_model(features_all, outcomes_all, windows, step)
    all_rows = []
    infos = []
    for country in ["CN", "US"]:
        grid, info = representative_rows(train, country)
        pred = model.predict(heat.encode(train, grid, cols, fixed_effects))
        grid = grid[["Country", "Region", "scenario", "Econ_selected", "Edu_selected", "Y_lag1"]].copy()
        grid["Predicted"] = np.asarray(pred).reshape(-1)
        wide = grid.pivot_table(
            index=["Country", "Region", "Econ_selected", "Edu_selected", "Y_lag1"],
            columns="scenario",
            values="Predicted",
            aggfunc="mean",
        ).reset_index()
        wide = run_exp3.sort_region_rows(wide, [col for col in wide.columns if col not in {"env_high", "env_low"}])
        wide["EnvEffect"] = wide["env_high"] - wide["env_low"]
        wide["year_used"] = int(info["year_used"])
        wide["env_q30"] = info["env_q30"]
        wide["env_q70"] = info["env_q70"]
        all_rows.append(wide)
        infos.append({"Country": country, **info})
    effects = pd.concat(all_rows, ignore_index=True)
    effects.to_csv(OUT_DIR / "region_environment_effects.csv", index=False)
    pd.DataFrame(infos).to_csv(OUT_DIR / "region_map_fixed_values.csv", index=False)
    return effects


def annotate_labels(ax, gdf: gpd.GeoDataFrame, label_col: str, fontsize: float) -> None:
    for _, row in gdf.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        point = row.geometry.representative_point()
        label = row[label_col]
        ax.text(
            point.x,
            point.y,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="#202020",
            path_effects=[pe.withStroke(linewidth=1.6, foreground="white", alpha=0.9)],
        )


def plot_country_map(gdf: gpd.GeoDataFrame, effect_col: str, label_col: str, title: str, path: Path) -> None:
    values = gdf[effect_col].dropna()
    vmax = float(np.nanmax(np.abs(values))) if len(values) else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(10, 8))
    gdf.plot(ax=ax, color="#eeeeee", edgecolor="#ffffff", linewidth=0.6)
    gdf.dropna(subset=[effect_col]).plot(
        ax=ax,
        column=effect_col,
        cmap="RdBu_r",
        norm=norm,
        edgecolor="#ffffff",
        linewidth=0.55,
    )
    annotate_labels(ax, gdf, label_col, fontsize=6.2 if "United States" in title else 7.0)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, shrink=0.74)
    cbar.set_label("Pred(high environment) - Pred(low environment)")
    ax.set_title(title, fontsize=14)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=260)
    plt.close(fig)


def plot_us_map(gdf: gpd.GeoDataFrame, effect_col: str, label_col: str, path: Path) -> None:
    values = gdf[effect_col].dropna()
    vmax = float(np.nanmax(np.abs(values))) if len(values) else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    conus = gdf[~gdf["Region"].isin(["Alaska", "Hawaii"])].copy()
    alaska = gdf[gdf["Region"].eq("Alaska")].copy()
    hawaii = gdf[gdf["Region"].eq("Hawaii")].copy()
    if not alaska.empty:
        alaska["geometry"] = alaska.geometry.map(
            lambda geom: geom_transform(lambda x, y, z=None: (x - 360 if x > 0 else x, y), geom)
        )

    fig, ax = plt.subplots(figsize=(10, 7.2))
    conus.plot(ax=ax, color="#eeeeee", edgecolor="#ffffff", linewidth=0.55)
    conus.dropna(subset=[effect_col]).plot(
        ax=ax,
        column=effect_col,
        cmap="RdBu_r",
        norm=norm,
        edgecolor="#ffffff",
        linewidth=0.55,
    )
    annotate_labels(ax, conus, label_col, fontsize=6.2)
    minx, miny, maxx, maxy = conus.total_bounds
    ax.set_xlim(minx - 1.5, maxx + 1.5)
    ax.set_ylim(miny - 1.0, maxy + 1.0)
    ax.set_title("United States: environmental effect at each state's own Econ-Edu conditions", fontsize=14)
    ax.set_axis_off()

    for sub_ax, sub_gdf, title in [
        (fig.add_axes([0.09, 0.13, 0.19, 0.17]), alaska, "AK"),
        (fig.add_axes([0.29, 0.13, 0.13, 0.12]), hawaii, "HI"),
    ]:
        sub_gdf.plot(ax=sub_ax, color="#eeeeee", edgecolor="#ffffff", linewidth=0.5)
        sub_gdf.dropna(subset=[effect_col]).plot(
            ax=sub_ax,
            column=effect_col,
            cmap="RdBu_r",
            norm=norm,
            edgecolor="#ffffff",
            linewidth=0.5,
        )
        annotate_labels(sub_ax, sub_gdf, label_col, fontsize=7.0)
        sub_ax.set_title(title, fontsize=9)
        if title == "AK":
            sub_ax.set_xlim(-172, -129)
            sub_ax.set_ylim(51, 72)
        elif title == "HI":
            sub_ax.set_xlim(-161, -154)
            sub_ax.set_ylim(18, 23)
        sub_ax.set_axis_off()

    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, shrink=0.78, pad=0.02)
    cbar.set_label("Pred(high environment) - Pred(low environment)")
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    effects = compute_region_effects()

    cn_geo = gpd.read_file(GEO_DIR / "china_provinces.geojson")
    cn_geo["Region"] = cn_geo["name"].map(china_key)
    cn_geo = cn_geo.merge(effects[effects["Country"].eq("CN")], on="Region", how="left")
    cn_geo["label"] = cn_geo["Region"]
    cn_geo.to_file(OUT_DIR / "china_region_environment_effects.geojson", driver="GeoJSON")
    plot_country_map(
        cn_geo,
        "EnvEffect",
        "label",
        "China: environmental effect at each province's own Econ-Edu conditions",
        OUT_DIR / "china_environment_effect_map.png",
    )

    us_geo = gpd.read_file(GEO_DIR / "usa_all_states_geoboundaries.geojson").rename(columns={"State_name": "Region"})
    us_geo = us_geo.merge(effects[effects["Country"].eq("US")], on="Region", how="left")
    us_geo["label"] = us_geo["Region"].map(US_ABBR).fillna(us_geo["Region"])
    us_geo.to_file(OUT_DIR / "us_region_environment_effects.geojson", driver="GeoJSON")
    plot_us_map(us_geo, "EnvEffect", "label", OUT_DIR / "us_environment_effect_map.png")

    print(effects[["Country", "Region", "Econ_selected", "Edu_selected", "EnvEffect"]].to_string(index=False))
    print("saved", OUT_DIR)


if __name__ == "__main__":
    main()
