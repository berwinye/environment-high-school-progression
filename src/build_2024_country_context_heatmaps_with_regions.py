from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_environment_heatmaps as support_heat
import build_cum0_14_educurrent_2024_region_env_effect_maps as map2024


OUT_DIR = map2024.OUT_DIR / "country_context_heatmaps_2024"
N_GRID = 360
MARKERS = {
    "CN": {
        "title": "China",
        "regions": ["Beijing", "Shandong", "Gansu"],
        "labels": {"Beijing": "Beijing", "Shandong": "Shandong", "Gansu": "Gansu"},
    },
    "US": {
        "title": "United States",
        "regions": ["New York", "California", "Alabama"],
        "labels": {"New York": "New York", "California": "California", "Alabama": "Alabama"},
    },
}


def feature_names_for_model(model) -> list[str] | None:
    for step in model.named_steps.values():
        names = getattr(step, "feature_names_in_", None)
        if names is not None:
            return list(names)
    return None


def encoded_predict(model, train: pd.DataFrame, grid: pd.DataFrame, cols: list[str], fixed_effects: bool) -> np.ndarray:
    x_grid = map2024.heat.encode(train, grid, cols, fixed_effects)
    names = feature_names_for_model(model)
    if names is not None:
        x_grid = x_grid.reindex(columns=names, fill_value=0)
    return np.asarray(model.predict(x_grid)).reshape(-1)


def fit_zero_effect_line(xs: np.ndarray, ys: np.ndarray, z: np.ndarray) -> dict[str, float]:
    fig, ax = plt.subplots()
    contour = ax.contour(xs, ys, z, levels=[0.0])
    points = []
    for level_segments in contour.allsegs:
        for vertices in level_segments:
            if len(vertices) >= 2:
                points.append(vertices)
    plt.close(fig)
    if not points:
        return {"n": 0.0, "slope": np.nan, "intercept": np.nan}
    xy = np.vstack(points)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 2 or np.nanstd(xy[:, 0]) == 0:
        return {"n": float(len(xy)), "slope": np.nan, "intercept": np.nan}
    slope, intercept = np.polyfit(xy[:, 0], xy[:, 1], 1)
    return {"n": float(len(xy)), "slope": float(slope), "intercept": float(intercept)}


def country_grid(
    model,
    train: pd.DataFrame,
    rows_2024: pd.DataFrame,
    fixed_effects: bool,
    cols: list[str],
    country: str,
    n_grid: int = N_GRID,
) -> tuple[pd.DataFrame, dict[str, float]]:
    country_rows = rows_2024[rows_2024["Country"].eq(country)].copy()
    if country_rows.empty:
        raise ValueError(f"No 2024 rows for {country}")

    xmin = float(country_rows["Econ_selected"].min())
    xmax = float(country_rows["Econ_selected"].max())
    ymin = float(country_rows["Edu_selected"].min())
    ymax = float(country_rows["Edu_selected"].max())
    xpad = max((xmax - xmin) * 0.08, 1e-6)
    ypad = max((ymax - ymin) * 0.08, 1e-6)
    xs = np.linspace(xmin - xpad, xmax + xpad, n_grid)
    ys = np.linspace(ymin - ypad, ymax + ypad, n_grid)

    env_low = float(country_rows["Env_selected"].quantile(0.30))
    env_high = float(country_rows["Env_selected"].quantile(0.70))
    y_lag = float(country_rows["Y_lag1"].median())
    econ_n = float(country_rows["Econ_n"].median())
    edu_n = float(country_rows["Edu_n"].median())
    env_n = float(country_rows["Env_n"].median())

    xx, yy = np.meshgrid(xs, ys)
    base = pd.DataFrame(
        {
            "Econ_selected": xx.ravel(),
            "Edu_selected": yy.ravel(),
        }
    )

    preds = []
    for scenario, env_value in [("env_low", env_low), ("env_high", env_high)]:
        scenario_parts = []
        for _, region_row in country_rows.iterrows():
            part = base.copy()
            part["Country"] = country
            part["Region"] = region_row["Region"]
            part["OutcomeName"] = region_row["OutcomeName"]
            part["Year"] = 2024
            part["Env_selected"] = env_value
            part["Y_lag1"] = y_lag
            part["Econ_n"] = econ_n
            part["Edu_n"] = edu_n
            part["Env_n"] = env_n
            part = map2024.add_interactions(part)
            part["scenario"] = scenario
            part["_region_weight"] = 1.0 / len(country_rows)
            pred = encoded_predict(model, train, part, cols, fixed_effects)
            scenario_part = base.copy()
            scenario_part["scenario"] = scenario
            scenario_part["Predicted"] = pred * part["_region_weight"].to_numpy()
            scenario_parts.append(scenario_part)
        preds.append(pd.concat(scenario_parts, ignore_index=True))

    source = (
        pd.concat(preds, ignore_index=True)
        .groupby(["Econ_selected", "Edu_selected", "scenario"], as_index=False)["Predicted"]
        .sum()
    )
    wide = source.pivot_table(
        index=["Econ_selected", "Edu_selected"], columns="scenario", values="Predicted", aggfunc="mean"
    ).reset_index()
    wide["Effect"] = wide["env_high"] - wide["env_low"]

    supported, support_summary = support_heat.scenario_support_3d(
        wide,
        country_rows[["Econ_selected", "Edu_selected", "Env_selected"]].dropna().copy(),
        "Econ_selected",
        "Edu_selected",
        "Env_selected",
        env_low,
        env_high,
    )
    meta = {
        "Country": country,
        "env_q30_2024": env_low,
        "env_q70_2024": env_high,
        "ylag_median_2024": y_lag,
        **support_summary,
    }
    return supported, meta


def annotate_regions(ax, rows: pd.DataFrame, country: str) -> None:
    subset = rows[rows["Country"].eq(country)].copy()
    region_names = MARKERS[country]["regions"]
    selected = subset[subset["Region"].isin(region_names)].copy()
    offsets = {
        "Beijing": (0.035, 0.045),
        "Shandong": (0.035, -0.055),
        "Gansu": (0.035, 0.040),
        "Beijing": (0.035, 0.045),
        "Shandong": (0.035, -0.055),
        "Gansu": (0.035, 0.040),
        "New York": (0.025, 0.035),
        "California": (0.025, -0.045),
        "Alabama": (0.025, 0.040),
    }
    for _, row in selected.iterrows():
        x = float(row["Econ_selected"])
        y = float(row["Edu_selected"])
        label = MARKERS[country]["labels"].get(row["Region"], row["Region"])
        dx, dy = offsets.get(row["Region"], (0.03, 0.03))
        ax.scatter([x], [y], s=44, facecolor="#111111", edgecolor="white", linewidth=0.7, zorder=5)
        ax.text(
            x + dx,
            y + dy,
            label,
            fontsize=9,
            ha="left",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
            zorder=6,
        )


def plot_country(ax, grid: pd.DataFrame, rows: pd.DataFrame, country: str, vmax: float) -> dict[str, float]:
    xs = np.sort(grid["Econ_selected"].unique())
    ys = np.sort(grid["Edu_selected"].unique())
    z = (
        grid.pivot_table(index="Edu_selected", columns="Econ_selected", values="Effect", aggfunc="mean")
        .reindex(index=ys, columns=xs)
        .to_numpy()
    )
    mask = (
        grid.pivot_table(index="Edu_selected", columns="Econ_selected", values="support_connected_3d", aggfunc="max")
        .reindex(index=ys, columns=xs)
        .to_numpy()
        .astype(bool)
    )
    z_masked = np.where(mask, z, np.nan)
    zero = fit_zero_effect_line(xs, ys, z_masked)
    im = ax.imshow(
        z_masked,
        origin="lower",
        extent=[xs.min(), xs.max(), ys.min(), ys.max()],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="auto",
        interpolation="bilinear",
    )
    ax.set_facecolor("#eeeeee")
    if np.isfinite(zero["slope"]):
        lx = np.array([xs.min(), xs.max()])
        ly = zero["slope"] * lx + zero["intercept"]
        ax.plot(lx, ly, linestyle="--", color="#222222", linewidth=1.5)
        ax.text(
            0.02,
            0.97,
            f"slope={zero['slope']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 2},
        )
    annotate_regions(ax, rows, country)
    ax.set_title(MARKERS[country]["title"], fontsize=13)
    ax.set_xlabel("Econ")
    ax.set_ylabel("Edu")
    return {"image": im, **zero}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, train, panel, fixed_effects, cols = map2024.load_model_and_panel()
    rows_2024 = map2024.base_2024_rows(panel)

    grids = {}
    meta_rows = []
    for country in ["CN", "US"]:
        grid, meta = country_grid(model, train, rows_2024, fixed_effects, cols, country)
        grids[country] = grid
        meta_rows.append(meta)
        grid.to_csv(OUT_DIR / f"{country}_2024_country_context_environment_effect.csv", index=False)

    supported_effects = pd.concat(
        [g.loc[g["support_connected_3d"], "Effect"] for g in grids.values()],
        ignore_index=True,
    )
    vmax = float(np.nanmax(np.abs(supported_effects))) if len(supported_effects) else 1.0
    vmax = max(vmax, 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    plot_rows = []
    image = None
    for ax, country in zip(axes, ["CN", "US"]):
        result = plot_country(ax, grids[country], rows_2024, country, vmax)
        image = result.pop("image")
        plot_rows.append({"Country": country, **result})
    if image is not None:
        cbar = fig.colorbar(image, ax=axes, shrink=0.86)
        cbar.set_label("Pred(high environment q70) - Pred(low environment q30)")
    png = OUT_DIR / "country_context_2024_environment_effect_heatmaps.png"
    pdf = OUT_DIR / "country_context_2024_environment_effect_heatmaps.pdf"
    fig.savefig(png, dpi=260)
    # Canonical paper figure is the PNG, validated pixel by pixel.
    plt.close(fig)

    pd.DataFrame(meta_rows).to_csv(OUT_DIR / "country_context_2024_heatmap_support_summary.csv", index=False)
    pd.DataFrame(plot_rows).to_csv(OUT_DIR / "country_context_2024_zero_lines.csv", index=False)
    selected = rows_2024[
        ((rows_2024["Country"].eq("CN")) & rows_2024["Region"].isin(MARKERS["CN"]["regions"]))
        | ((rows_2024["Country"].eq("US")) & rows_2024["Region"].isin(MARKERS["US"]["regions"]))
    ].copy()
    selected.to_csv(OUT_DIR / "annotated_region_2024_positions.csv", index=False)

    print(f"Saved {png}")
    print(pd.DataFrame(meta_rows).to_string(index=False))
    print(pd.DataFrame(plot_rows).to_string(index=False))
    print(selected[["Country", "Region", "Econ_selected", "Edu_selected", "Env_selected", "Y_lag1"]].to_string(index=False))


if __name__ == "__main__":
    main()
