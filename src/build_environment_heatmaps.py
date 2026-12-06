from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


EXP24_DIR = Path(__file__).resolve().parent
EXP3_DIR = EXP24_DIR
sys.path.insert(0, str(EXP24_DIR))
sys.path.insert(0, str(EXP3_DIR))

import run_exp24  # noqa: E402
import run_exp3  # noqa: E402


LOW_Q = 0.30
HIGH_Q = 0.70
SUPPORT_K = 3
SUPPORT_Q = 0.90
MIN_COMPONENT_SHARE = 0.20
INERTIA_QUANTILES = [(0.30, "Ylag q30"), (0.50, "Ylag q50"), (0.70, "Ylag q70")]
ROWS = ["Overall", "CN", "US"]
ROW_LABELS = {"Overall": "Overall", "CN": "China", "US": "United States"}


def component_labels(mask: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    labels = np.zeros(mask.shape, dtype=int)
    sizes: dict[int, int] = {}
    label = 0
    rows, cols = mask.shape
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            label += 1
            q: deque[tuple[int, int]] = deque([(r, c)])
            labels[r, c] = label
            size = 0
            while q:
                rr, cc = q.popleft()
                size += 1
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and labels[nr, nc] == 0:
                            labels[nr, nc] = label
                            q.append((nr, nc))
            sizes[label] = size
    return labels, sizes


def scenario_support_3d(
    grid: pd.DataFrame,
    samples: pd.DataFrame,
    x_col: str,
    y_col: str,
    z_col: str,
    low_z: float,
    high_z: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    x_values = np.sort(grid[x_col].unique())
    y_values = np.sort(grid[y_col].unique())
    sample_xyz = samples[[x_col, y_col, z_col]].dropna().to_numpy(dtype=float)
    out = grid.copy()
    if len(sample_xyz) <= SUPPORT_K:
        for col in ["support_low_3d", "support_high_3d", "support_both_3d", "support_connected_3d"]:
            out[col] = False
        out["support_component_3d"] = 0
        return out, {"sample_n": float(len(sample_xyz)), "radius": np.nan, "supported_share": 0.0}

    mins = sample_xyz.min(axis=0)
    spans = sample_xyz.max(axis=0) - mins
    spans[spans == 0] = 1.0
    sample_scaled = (sample_xyz - mins) / spans

    nn_self = NearestNeighbors(n_neighbors=SUPPORT_K + 1)
    nn_self.fit(sample_scaled)
    self_dist, _ = nn_self.kneighbors(sample_scaled)
    radius = float(np.quantile(self_dist[:, SUPPORT_K], SUPPORT_Q))

    xx, yy = np.meshgrid(x_values, y_values)
    low_xyz = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, low_z)])
    high_xyz = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, high_z)])
    low_scaled = (low_xyz - mins) / spans
    high_scaled = (high_xyz - mins) / spans

    nn_grid = NearestNeighbors(n_neighbors=1)
    nn_grid.fit(sample_scaled)
    low_dist, _ = nn_grid.kneighbors(low_scaled)
    high_dist, _ = nn_grid.kneighbors(high_scaled)
    low_mask = (low_dist[:, 0] <= radius).reshape(len(y_values), len(x_values))
    high_mask = (high_dist[:, 0] <= radius).reshape(len(y_values), len(x_values))
    both_mask = low_mask & high_mask

    labels, sizes = component_labels(both_mask)
    if sizes:
        largest = max(sizes.values())
        keep_labels = {label for label, size in sizes.items() if size >= largest * MIN_COMPONENT_SHARE}
        connected_mask = np.isin(labels, list(keep_labels))
    else:
        largest = 0
        keep_labels = set()
        connected_mask = both_mask

    support_df = pd.DataFrame(
        {
            x_col: xx.ravel(),
            y_col: yy.ravel(),
            "support_low_3d": low_mask.ravel(),
            "support_high_3d": high_mask.ravel(),
            "support_both_3d": both_mask.ravel(),
            "support_connected_3d": connected_mask.ravel(),
            "support_component_3d": labels.ravel(),
        }
    )
    out = out.merge(support_df, on=[x_col, y_col], how="left")
    for col in ["support_low_3d", "support_high_3d", "support_both_3d", "support_connected_3d"]:
        out[col] = out[col].fillna(False)
    out["support_component_3d"] = out["support_component_3d"].fillna(0).astype(int)
    return out, {
        "sample_n": float(len(sample_xyz)),
        "radius": radius,
        "component_n": float(len(sizes)),
        "kept_component_n": float(len(keep_labels)),
        "largest_component_cells": float(largest),
        "connected_supported_cells": float(connected_mask.sum()),
        "supported_share": float(connected_mask.mean()),
    }


def observed_cell_centers(samples: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    x_values = np.sort(grid["Econ_selected"].unique())
    y_values = np.sort(grid["Edu_selected"].unique())
    xi = np.clip(np.searchsorted(x_values, samples["Econ_selected"].to_numpy(), side="left"), 0, len(x_values) - 1)
    yi = np.clip(np.searchsorted(y_values, samples["Edu_selected"].to_numpy(), side="left"), 0, len(y_values) - 1)
    cells = pd.DataFrame({"x": x_values[xi], "y": y_values[yi]})
    return cells.value_counts(["x", "y"]).reset_index(name="n")


def choose_combo(args: argparse.Namespace) -> dict:
    ranking_path = Path(args.ranking_path) if args.ranking_path else EXP24_DIR / "outputs" / "combo_model_target_ranking.csv"
    ranking = pd.read_csv(ranking_path)
    df = ranking.copy()
    if args.model:
        df = df[df["model"].eq(args.model)]
    if args.target_type:
        df = df[df["target_type"].eq(args.target_type)]
    if args.econ_window:
        df = df[df["econ_window"].eq(args.econ_window)]
    if args.edu_window:
        df = df[df["edu_window"].eq(args.edu_window)]
    preferred = df[df["mean_corr"].fillna(-999) >= args.min_mean_corr].copy()
    if preferred.empty:
        preferred = df.copy()
    if preferred.empty:
        raise ValueError("No matching standardized regression result found.")
    row = preferred.sort_values(["mean_rmse", "max_rmse"], na_position="last").iloc[0].to_dict()
    return row


def prepare_train(combo: dict) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    windows_df, features_all, outcomes_all = run_exp24.load_inputs()
    windows = run_exp24.window_lookup(windows_df)
    test_year = int(max(features_all["Year"].max(), outcomes_all["Year"].max())) + 1
    panel = run_exp24.build_common_scale_panel(features_all, outcomes_all, test_year)
    combo_for_assign = {
        "combination_name": combo["combination_name"],
        "econ_window": combo["econ_window"],
        "edu_window": combo["edu_window"],
        "env_window": combo["env_window"],
    }
    panel = run_exp24.assign_windows(panel, combo_for_assign, windows)
    return panel, windows


def target_col_for_type(target_type: str) -> tuple[str, bool]:
    specs = {name: (value_col, standardize) for name, value_col, standardize in run_exp24.regression_specs()}
    return specs[target_type]


def train_model(combo: dict):
    panel, _ = prepare_train(combo)
    target_type = str(combo["target_type"])
    value_col, standardize = target_col_for_type(target_type)
    feature_cols = run_exp24.BASE_FEATURE_COLS + (run_exp24.INTERACTION_COLS if combo["model"] in run_exp24.LINEAR_MODELS else [])
    train = panel.dropna(subset=feature_cols + [value_col]).copy()
    target_col = value_col
    if standardize:
        mean = train[value_col].mean(skipna=True)
        std = train[value_col].std(skipna=True)
        train["_target"] = (train[value_col] - mean) / std
        target_col = "_target"
        train = train.dropna(subset=[target_col]).copy()
    model, scale, fixed_effects = run_exp3.regression_model_specs(run_exp24.BASE_SEED)[combo["model"]]
    x_train, x_empty = run_exp3.make_design(train, train.head(0).copy(), feature_cols, fixed_effects=fixed_effects)
    fitted = run_exp3.make_pipeline_for_model(model, scale)
    fitted.fit(x_train, train[target_col])
    return fitted, train, fixed_effects, feature_cols


def encode_with_train(train: pd.DataFrame, grid: pd.DataFrame, feature_cols: list[str], fixed_effects: bool) -> pd.DataFrame:
    grid = grid.copy()
    grid["Econ_x_Edu"] = grid["Econ_selected"] * grid["Edu_selected"]
    grid["Econ_x_Env"] = grid["Econ_selected"] * grid["Env_selected"]
    grid["Edu_x_Env"] = grid["Edu_selected"] * grid["Env_selected"]
    _, x_grid = run_exp3.make_design(train, grid, feature_cols, fixed_effects=fixed_effects)
    return x_grid


def row_samples(train: pd.DataFrame, row_scope: str) -> pd.DataFrame:
    if row_scope == "CN":
        return train[train["Country"].eq("CN")].copy()
    if row_scope == "US":
        return train[train["Country"].eq("US")].copy()
    return train.copy()


def predict_for_country(
    model,
    train: pd.DataFrame,
    grid: pd.DataFrame,
    feature_cols: list[str],
    fixed_effects: bool,
    country: str,
) -> np.ndarray:
    cg = train[train["Country"].eq(country)]
    part = grid.copy()
    part["Country"] = country
    part["OutcomeName"] = "ErbenRate" if country == "CN" else "GraduationRate"
    part["Region"] = str(min(cg["Region"].mode(), key=run_exp3.region_order_key))
    x_part = encode_with_train(train, part, feature_cols, fixed_effects)
    return np.asarray(model.predict(x_part)).reshape(-1)


def build_environment_grid(
    model,
    train: pd.DataFrame,
    fixed_effects: bool,
    feature_cols: list[str],
    row_scope: str,
    inertia_q: float,
    inertia_label: str,
    n: int = 150,
    axis_range: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    g = row_samples(train, row_scope)
    if axis_range is None:
        econ_range = np.linspace(float(g["Econ_selected"].min()), float(g["Econ_selected"].max()), n)
        edu_range = np.linspace(float(g["Edu_selected"].min()), float(g["Edu_selected"].max()), n)
    else:
        axis_min, axis_max = axis_range
        econ_range = np.linspace(float(axis_min), float(axis_max), n)
        edu_range = np.linspace(float(axis_min), float(axis_max), n)
    env_low = float(g["Env_selected"].quantile(LOW_Q))
    env_high = float(g["Env_selected"].quantile(HIGH_Q))
    rows = []
    for econ in econ_range:
        for edu in edu_range:
            base = {
                "Year": int(round(float(g["Year"].median()))),
                "Econ_selected": float(econ),
                "Edu_selected": float(edu),
                "Env_selected": env_low,
                "Econ_n": float(g["Econ_n"].median()),
                "Edu_n": float(g["Edu_n"].median()),
                "Env_n": float(g["Env_n"].median()),
                "Y_lag1": float(g["Y_lag1"].quantile(inertia_q)),
                "scenario": "env_q30",
            }
            high = base.copy()
            high["Env_selected"] = env_high
            high["scenario"] = "env_q70"
            rows.extend([base, high])
    grid = pd.DataFrame(rows)
    if row_scope == "Overall":
        weights = train["Country"].value_counts(normalize=True).to_dict()
        parts = []
        for country in ["CN", "US"]:
            pred = predict_for_country(model, train, grid, feature_cols, fixed_effects, country)
            part = grid[["Econ_selected", "Edu_selected", "scenario"]].copy()
            part["Predicted"] = pred * float(weights.get(country, 0.0))
            parts.append(part)
        wide_source = pd.concat(parts, ignore_index=True).groupby(["Econ_selected", "Edu_selected", "scenario"], as_index=False)["Predicted"].sum()
    else:
        grid["Predicted"] = predict_for_country(model, train, grid, feature_cols, fixed_effects, row_scope)
        wide_source = grid[["Econ_selected", "Edu_selected", "scenario", "Predicted"]].copy()
    wide = wide_source.pivot_table(index=["Econ_selected", "Edu_selected"], columns="scenario", values="Predicted", aggfunc="mean").reset_index()
    wide["Effect"] = wide["env_q70"] - wide["env_q30"]
    wide["RowScope"] = row_scope
    wide["InertiaQuantile"] = inertia_q
    wide["InertiaLabel"] = inertia_label
    wide["Env_q30"] = env_low
    wide["Env_q70"] = env_high
    supported, support_summary = scenario_support_3d(
        wide,
        g[["Econ_selected", "Edu_selected", "Env_selected"]].dropna().copy(),
        "Econ_selected",
        "Edu_selected",
        "Env_selected",
        env_low,
        env_high,
    )
    return supported, support_summary


def plot_panel(
    grids: dict[tuple[str, str], pd.DataFrame],
    samples_by_row: dict[str, pd.DataFrame],
    out_path: Path,
    title: str,
    same_axes: bool = False,
) -> None:
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    values = []
    for df in grids.values():
        values.extend(df.loc[df["support_connected_3d"], "Effect"].dropna().tolist())
    limit = float(np.nanmax(np.abs(values))) if values else 1.0
    if limit == 0:
        limit = 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    if same_axes:
        row_limits = {}
        for row_scope in ROWS:
            row_grids = [grids[(row_scope, label)] for _, label in INERTIA_QUANTILES]
            row_min = min(
                min(float(df["Econ_selected"].min()), float(df["Edu_selected"].min()))
                for df in row_grids
            )
            row_max = max(
                max(float(df["Econ_selected"].max()), float(df["Edu_selected"].max()))
                for df in row_grids
            )
            row_limits[row_scope] = (row_min, row_max, row_min, row_max)
    else:
        row_limits = {}
    fig, axes = plt.subplots(3, 3, figsize=(15.8, 11.8), constrained_layout=True)
    for row_i, row_scope in enumerate(ROWS):
        for col_i, (_, label) in enumerate(INERTIA_QUANTILES):
            ax = axes[row_i, col_i]
            df = grids[(row_scope, label)].copy()
            plot_df = df.copy()
            plot_df.loc[~plot_df["support_connected_3d"], "Effect"] = np.nan
            pivot = plot_df.pivot(index="Edu_selected", columns="Econ_selected", values="Effect").sort_index().sort_index(axis=1)
            support = df.pivot(index="Edu_selected", columns="Econ_selected", values="support_connected_3d").sort_index().sort_index(axis=1)
            x_values = pivot.columns.to_numpy(dtype=float)
            y_values = pivot.index.to_numpy(dtype=float)
            im = ax.imshow(
                pivot.to_numpy(dtype=float),
                origin="lower",
                aspect="auto",
                cmap=cmap,
                norm=norm,
                extent=[float(x_values.min()), float(x_values.max()), float(y_values.min()), float(y_values.max())],
            )
            ax.contour(x_values, y_values, support.to_numpy(dtype=float), levels=[0.5], colors="black", linewidths=0.9)
            centers = observed_cell_centers(samples_by_row[row_scope], df)
            ax.scatter(centers["x"], centers["y"], s=np.clip(centers["n"] * 3, 3, 20), c="black", alpha=0.24, linewidths=0)
            if row_i == 0:
                ax.set_title(label, fontsize=12)
            if col_i == 0:
                ax.set_ylabel(f"{ROW_LABELS[row_scope]}\nEdu", fontsize=11)
            if row_i == 2:
                ax.set_xlabel("Econ", fontsize=11)
            if same_axes:
                x_min, x_max, y_min, y_max = row_limits[row_scope]
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
                ax.set_aspect("equal", adjustable="box")
    fig.suptitle(title, fontsize=15)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.01)
    cbar.set_label("Pred(Env q70) - Pred(Env q30)")
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--target-type")
    parser.add_argument("--econ-window")
    parser.add_argument("--edu-window")
    parser.add_argument("--min-mean-corr", type=float, default=0.5)
    parser.add_argument("--same-axes", action="store_true")
    parser.add_argument("--ranking-path")
    parser.add_argument("--output-root")
    args = parser.parse_args()

    combo = choose_combo(args)
    model, train, fixed_effects, feature_cols = train_model(combo)
    slug = f"{combo['model']}_{combo['target_type']}_econ-{combo['econ_window']}_edu-{combo['edu_window']}_env-{combo['env_window']}".replace("/", "_")
    out_root = Path(args.output_root) if args.output_root else EXP24_DIR / "outputs" / "environment_heatmaps"
    out_dir = out_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    grids = {}
    samples_by_row = {row: row_samples(train, row)[["Econ_selected", "Edu_selected"]].dropna().copy() for row in ROWS}
    axis_ranges = {}
    if args.same_axes:
        for row_scope in ROWS:
            g = row_samples(train, row_scope)
            axis_ranges[row_scope] = (
                min(float(g["Econ_selected"].min()), float(g["Edu_selected"].min())),
                max(float(g["Econ_selected"].max()), float(g["Edu_selected"].max())),
            )
    summaries = []
    for row_scope in ROWS:
        for q, label in INERTIA_QUANTILES:
            grid, support_summary = build_environment_grid(
                model,
                train,
                fixed_effects,
                feature_cols,
                row_scope,
                q,
                label,
                axis_range=axis_ranges.get(row_scope),
            )
            grids[(row_scope, label)] = grid
            grid.to_csv(out_dir / f"{row_scope}_environment_q70_minus_q30_{label.replace(' ', '_')}.csv", index=False)
            supported = grid.loc[grid["support_connected_3d"], "Effect"]
            summaries.append(
                {
                    "RowScope": row_scope,
                    "InertiaLabel": label,
                    "model": combo["model"],
                    "target_type": combo["target_type"],
                    "econ_window": combo["econ_window"],
                    "edu_window": combo["edu_window"],
                    "env_window": combo["env_window"],
                    "ranking_mean_rmse": combo["mean_rmse"],
                    "ranking_mean_corr": combo["mean_corr"],
                    **support_summary,
                    "effect_mean_supported": float(supported.mean()),
                    "effect_min_supported": float(supported.min()),
                    "effect_max_supported": float(supported.max()),
                    "positive_share_supported": float((supported > 0).mean()),
                }
            )
    title = (
        "Environment q70-q30 effect by inertia: "
        f"{combo['model']} + {combo['target_type']} "
        f"(econ={combo['econ_window']}, edu={combo['edu_window']}, env={combo['env_window']})"
    )
    suffix = "_same_row_axes" if args.same_axes else ""
    image_path = out_dir / f"environment_q70_minus_q30_{slug}{suffix}.png"
    plot_panel(grids, samples_by_row, image_path, title, same_axes=args.same_axes)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "selected_combo.csv").write_text(pd.DataFrame([combo]).to_csv(index=False), encoding="utf-8")
    print(pd.DataFrame([combo]).to_string(index=False))
    print(summary.to_string(index=False))
    print(image_path)


if __name__ == "__main__":
    main()
