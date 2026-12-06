from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_environment_heatmaps as heat
import run_exp24
import run_exp3
import run_four_step_fixed_domain_cross as fixed
import run_step12_domain_threeway as threeway


OUT_DIR = threeway.OUT_DIR / "futurelevel3z_step2_clean_zero_slope_heatmap"
VALUE_COL = "FutureLevel3"
STEPS = [step for step in fixed.STEPS if step["step"] == "2"]
ROWS = [("Overall", "Overall"), ("CN", "China"), ("US", "United States")]


def train_final_model(features_all: pd.DataFrame, outcomes_all: pd.DataFrame, windows: dict[str, dict[str, str]], step: dict):
    test_year = int(max(features_all["Year"].max(), outcomes_all["Year"].max())) + 1
    common = run_exp24.build_common_scale_panel(features_all, outcomes_all, test_year)
    panel = threeway.add_domain_threeway(run_exp24.assign_windows(common, fixed.combo_for(step), windows))
    cols = threeway.feature_cols(step)
    train = panel.dropna(subset=cols + [VALUE_COL]).copy()
    mean = train[VALUE_COL].mean(skipna=True)
    std = train[VALUE_COL].std(skipna=True)
    train["_target"] = (train[VALUE_COL] - mean) / std
    train = train.dropna(subset=["_target"]).copy()
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[threeway.MODEL_NAME]
    x_train, _ = run_exp3.make_design(train, train.head(0).copy(), cols, fixed_effects=fixed_effects)
    fitted = run_exp3.make_pipeline_for_model(model, scale)
    fitted.fit(x_train, train["_target"])
    return fitted, train, fixed_effects, cols


def row_samples(train: pd.DataFrame, row_scope: str) -> pd.DataFrame:
    if row_scope == "CN":
        return train[train["Country"].eq("CN")].copy()
    if row_scope == "US":
        return train[train["Country"].eq("US")].copy()
    return train.copy()


def add_grid_interactions(grid: pd.DataFrame) -> pd.DataFrame:
    out = grid.copy()
    out["Econ_x_Edu_x_Env"] = out["Econ_selected"] * out["Edu_selected"] * out["Env_selected"]
    return out


def encode(train: pd.DataFrame, grid: pd.DataFrame, cols: list[str], fixed_effects: bool) -> pd.DataFrame:
    _, x_grid = run_exp3.make_design(train, add_grid_interactions(grid), cols, fixed_effects=fixed_effects)
    return x_grid


def predict_country(model, train: pd.DataFrame, grid: pd.DataFrame, cols: list[str], fixed_effects: bool, country: str) -> np.ndarray:
    cg = train[train["Country"].eq(country)]
    part = grid.copy()
    part["Country"] = country
    part["OutcomeName"] = "ErbenRate" if country == "CN" else "GraduationRate"
    part["Region"] = str(min(cg["Region"].mode(), key=run_exp3.region_order_key))
    return np.asarray(model.predict(encode(train, part, cols, fixed_effects))).reshape(-1)


def build_grid(model, train: pd.DataFrame, fixed_effects: bool, cols: list[str], row_scope: str, n: int = 300):
    g = row_samples(train, row_scope)
    axis_min = min(float(g["Econ_selected"].min()), float(g["Edu_selected"].min()))
    axis_max = max(float(g["Econ_selected"].max()), float(g["Edu_selected"].max()))
    econ_range = np.linspace(axis_min, axis_max, n)
    edu_range = np.linspace(axis_min, axis_max, n)
    env_low = float(g["Env_selected"].quantile(heat.LOW_Q))
    env_high = float(g["Env_selected"].quantile(heat.HIGH_Q))
    y_lag = float(g["Y_lag1"].median())
    rows = []
    for econ in econ_range:
        for edu in edu_range:
            low = {
                "Year": int(round(float(g["Year"].median()))),
                "Econ_selected": float(econ),
                "Edu_selected": float(edu),
                "Env_selected": env_low,
                "Econ_n": float(g["Econ_n"].median()),
                "Edu_n": float(g["Edu_n"].median()),
                "Env_n": float(g["Env_n"].median()),
                "Y_lag1": y_lag,
                "Econ_x_Edu": float(econ) * float(edu),
                "Econ_x_Env": float(econ) * env_low,
                "Edu_x_Env": float(edu) * env_low,
                "scenario": "env_low",
            }
            high = low.copy()
            high["Env_selected"] = env_high
            high["Econ_x_Env"] = float(econ) * env_high
            high["Edu_x_Env"] = float(edu) * env_high
            high["scenario"] = "env_high"
            rows.extend([low, high])
    grid = pd.DataFrame(rows)
    if row_scope == "Overall":
        weights = train["Country"].value_counts(normalize=True).to_dict()
        parts = []
        for country in ["CN", "US"]:
            pred = predict_country(model, train, grid, cols, fixed_effects, country)
            part = grid[["Econ_selected", "Edu_selected", "scenario"]].copy()
            part["Predicted"] = pred * float(weights.get(country, 0.0))
            parts.append(part)
        source = pd.concat(parts, ignore_index=True).groupby(
            ["Econ_selected", "Edu_selected", "scenario"], as_index=False
        )["Predicted"].sum()
    else:
        grid["Predicted"] = predict_country(model, train, grid, cols, fixed_effects, row_scope)
        source = grid[["Econ_selected", "Edu_selected", "scenario", "Predicted"]].copy()
    wide = source.pivot_table(
        index=["Econ_selected", "Edu_selected"], columns="scenario", values="Predicted", aggfunc="mean"
    ).reset_index()
    wide["Effect"] = wide["env_high"] - wide["env_low"]
    supported, support_summary = heat.scenario_support_3d(
        wide,
        g[["Econ_selected", "Edu_selected", "Env_selected"]].dropna().copy(),
        "Econ_selected",
        "Edu_selected",
        "Env_selected",
        env_low,
        env_high,
    )
    return supported, support_summary, g[["Econ_selected", "Edu_selected"]].dropna().copy()


def fit_zero_effect_line(xs: list[float], ys: list[float], z: np.ndarray) -> dict:
    """Fit y = slope * x + intercept to the zero-effect contour."""
    fig, ax = plt.subplots()
    contour = ax.contour(np.array(xs), np.array(ys), z, levels=[0.0])
    points = []
    for level_segments in contour.allsegs:
        for vertices in level_segments:
            if len(vertices) >= 2:
                points.append(vertices)
    plt.close(fig)
    if not points:
        return {
            "zero_line_n": 0,
            "zero_line_slope": np.nan,
            "zero_line_intercept": np.nan,
        }
    xy = np.vstack(points)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 2 or np.nanstd(xy[:, 0]) == 0:
        return {
            "zero_line_n": int(len(xy)),
            "zero_line_slope": np.nan,
            "zero_line_intercept": np.nan,
        }
    slope, intercept = np.polyfit(xy[:, 0], xy[:, 1], 1)
    return {
        "zero_line_n": int(len(xy)),
        "zero_line_slope": float(slope),
        "zero_line_intercept": float(intercept),
    }


def square_limits(grid: pd.DataFrame, margin_ratio: float = 0.04) -> tuple[float, float, float, float]:
    supported = grid[grid["support_connected_3d"]].copy()
    if supported.empty:
        supported = grid.copy()
    xmin = float(supported["Econ_selected"].min())
    xmax = float(supported["Econ_selected"].max())
    ymin = float(supported["Edu_selected"].min())
    ymax = float(supported["Edu_selected"].max())
    width = max(xmax - xmin, ymax - ymin)
    if not np.isfinite(width) or width <= 0:
        width = 1.0
    xmid = (xmin + xmax) / 2
    ymid = (ymin + ymax) / 2
    half = width / 2 * (1 + margin_ratio)
    return xmid - half, xmid + half, ymid - half, ymid + half


def common_square_limits(grids: dict[str, pd.DataFrame], margin_ratio: float = 0.04) -> tuple[float, float, float, float]:
    supported_parts = []
    for grid in grids.values():
        part = grid.loc[grid["support_connected_3d"], ["Econ_selected", "Edu_selected"]].copy()
        if not part.empty:
            supported_parts.append(part)
    if supported_parts:
        all_supported = pd.concat(supported_parts, ignore_index=True)
    else:
        all_supported = pd.concat(
            [grid[["Econ_selected", "Edu_selected"]] for grid in grids.values()],
            ignore_index=True,
        )
    xmin = float(all_supported["Econ_selected"].min())
    xmax = float(all_supported["Econ_selected"].max())
    ymin = float(all_supported["Edu_selected"].min())
    ymax = float(all_supported["Edu_selected"].max())
    width = max(xmax - xmin, ymax - ymin)
    if not np.isfinite(width) or width <= 0:
        width = 1.0
    xmid = (xmin + xmax) / 2
    ymid = (ymin + ymax) / 2
    half = width / 2 * (1 + margin_ratio)
    return xmid - half, xmid + half, ymid - half, ymid + half


def plot_step(features_all: pd.DataFrame, outcomes_all: pd.DataFrame, windows: dict[str, dict[str, str]], step: dict) -> dict:
    model, train, fixed_effects, cols = train_final_model(features_all, outcomes_all, windows, step)
    slug = f"step{step['step']}_FutureLevel3Z_median_inertia_domain_threeway"
    out_dir = OUT_DIR / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    grids = {}
    samples = {}
    summaries = []
    slopes = []
    for row_scope, _ in ROWS:
        grid, support_summary, sample = build_grid(model, train, fixed_effects, cols, row_scope)
        grids[row_scope] = grid
        samples[row_scope] = sample
        grid.to_csv(out_dir / f"{row_scope}_environment_effect.csv", index=False)
        supported = grid.loc[grid["support_connected_3d"], "Effect"]
        summaries.append(
            {
                "step": step["step"],
                "step_label_en": step["step_label_en"],
                "RowScope": row_scope,
                **support_summary,
                "effect_mean_supported": float(supported.mean()),
                "effect_min_supported": float(supported.min()),
                "effect_max_supported": float(supported.max()),
                "positive_share_supported": float((supported > 0).mean()),
            }
        )
    all_effects = pd.concat([g.loc[g["support_connected_3d"], "Effect"] for g in grids.values()])
    vmax = float(np.nanmax(np.abs(all_effects))) if len(all_effects) else 1.0
    x0, x1, y0, y1 = common_square_limits(grids)
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 12), constrained_layout=True)
    image = None
    for ax, (row_scope, label) in zip(axes, ROWS):
        grid = grids[row_scope]
        xs = sorted(grid["Econ_selected"].unique())
        ys = sorted(grid["Edu_selected"].unique())
        z = grid.pivot_table(index="Edu_selected", columns="Econ_selected", values="Effect", aggfunc="mean").reindex(index=ys, columns=xs).to_numpy()
        mask = grid.pivot_table(index="Edu_selected", columns="Econ_selected", values="support_connected_3d", aggfunc="max").reindex(index=ys, columns=xs).to_numpy().astype(bool)
        z = np.where(mask, z, np.nan)
        zero_fit = fit_zero_effect_line(xs, ys, z)
        slopes.append({"step": step["step"], "RowScope": row_scope, **zero_fit})
        image = ax.imshow(
            z,
            origin="lower",
            extent=[min(xs), max(xs), min(ys), max(ys)],
            cmap=plt.get_cmap("RdBu_r"),
            vmin=-vmax,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_facecolor("#eeeeee")
        if np.isfinite(zero_fit["zero_line_slope"]):
            line_x = np.array([x0, x1])
            line_y = zero_fit["zero_line_slope"] * line_x + zero_fit["zero_line_intercept"]
            ax.plot(line_x, line_y, color="#222222", linewidth=1.6, linestyle="--")
            ax.text(
                0.02,
                0.96,
                f"slope={zero_fit['zero_line_slope']:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.5},
            )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(label)
        ax.set_xlabel("Econ")
        ax.set_ylabel("Edu")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes, shrink=0.72)
        cbar.set_label("Pred(high environment) - Pred(low environment)")
    image_path = out_dir / f"environment_effect_{slug}_clean_zero_slope.png"
    fig.savefig(image_path, dpi=220)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(slopes).to_csv(out_dir / "zero_effect_line_slopes.csv", index=False)
    return {"step": step["step"], "step_label_en": step["step_label_en"], "image_path": str(image_path)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = run_exp24.window_lookup(windows_df)
    rows = [plot_step(features_all, outcomes_all, windows, step) for step in STEPS]
    pd.DataFrame(rows).to_csv(OUT_DIR / "heatmap_index.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
