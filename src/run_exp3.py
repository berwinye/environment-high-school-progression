from __future__ import annotations

import math
import shutil
import warnings
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None
    XGBRegressor = None

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None
    LGBMRegressor = None

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:  # pragma: no cover - optional dependency
    CatBoostClassifier = None
    CatBoostRegressor = None


ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT
OUT_DIR = EXP_DIR / "outputs"
PANEL_DIR = Path(os.environ.get("GAOKAO_CLEAN_PANEL_DIR", str(ROOT / "data" / "clean_panel")))
CN_DIR = PANEL_DIR / "cn_data"
US_DIR = PANEL_DIR / "uk_data"

MASK_RATES = [0.1, 0.2, 0.3, 0.5]
SEEDS = list(range(2026062300, 2026062320))
RANDOM_STATE_OFFSET = 1009
POLLUTION_COLS = ["PM25", "SO2", "NOx", "AOD", "BC"]
EDU_NEGATIVE_COLS = ["TeacherStudent"]

ECON_COLS = ["lnGDPpc", "lnIncome", "Urban", "Tertiary"]
EDU_COLS = ["TeacherStudent", "lnEduExp", "SeniorTeacher", "MasterTeacher", "EduExpStudent"]
ENV_COLS = [
    "PM25",
    "SO2",
    "NOx",
    "AOD",
    "BC",
    "GoodAirDays",
    "Ventilation",
    "GarbageTreatment",
    "SolidWasteUtilization",
]
RAW_FEATURE_COLS = ECON_COLS + EDU_COLS + ENV_COLS
COMPOSITE_NAMES = ["Econ", "Edu", "Env"]

# Preserve the original computational order after translating region names.
CN_REGION_ORDER = [
    "Shanghai", "Yunnan", "Inner Mongolia", "Beijing", "Jilin", "Sichuan",
    "Ningxia", "Anhui", "Shandong", "Shanxi", "Guangdong", "Guangxi",
    "Jiangsu", "Jiangxi", "Hebei", "Henan", "Zhejiang", "Hainan",
    "Hubei", "Hunan", "Gansu", "Fujian", "Guizhou", "Liaoning",
    "Chongqing", "Shaanxi", "Qinghai", "Heilongjiang",
]
CN_REGION_RANK = {name: index for index, name in enumerate(CN_REGION_ORDER)}


def region_order_key(name):
    return (1, CN_REGION_RANK[name]) if name in CN_REGION_RANK else (0, name)


def sort_region_rows(frame, columns):
    return frame.sort_values(
        columns,
        key=lambda column: column.map(region_order_key) if column.name == "Region" else column,
    )


@dataclass
class FoldResult:
    predictions: list[dict]
    skips: list[dict]


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    return df


def load_feature_panel() -> pd.DataFrame:
    def country_features(base: Path, country: str, region_col: str) -> pd.DataFrame:
        econ = read_csv(base / "economic_clean.csv").rename(columns={region_col: "Region"})
        edu = read_csv(base / "education_clean.csv").rename(columns={region_col: "Region"})
        env = read_csv(base / "environment_clean.csv").rename(columns={region_col: "Region"})
        df = econ.merge(edu, on=["Region", "Year"], how="outer")
        df = df.merge(env, on=["Region", "Year"], how="outer")
        df.insert(0, "Country", country)
        for col in RAW_FEATURE_COLS:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["Country", "Region", "Year"] + RAW_FEATURE_COLS]

    panel = pd.concat(
        [
            country_features(CN_DIR, "CN", "Province"),
            country_features(US_DIR, "US", "State"),
        ],
        ignore_index=True,
    )
    panel["Region"] = panel["Region"].astype(str)
    panel["Year"] = panel["Year"].astype(int)
    return sort_region_rows(panel, ["Country", "Region", "Year"]).reset_index(drop=True)


def load_outcomes() -> pd.DataFrame:
    cn = read_csv(CN_DIR / "gaokao_outcomes_clean.csv").rename(columns={"Province": "Region"})
    cn.insert(0, "Country", "CN")
    us = read_csv(US_DIR / "outcomes_clean.csv").rename(columns={"State": "Region"})
    us.insert(0, "Country", "US")

    rows = []
    for df in [cn, us]:
        value_cols = [c for c in df.columns if c not in {"Country", "Region", "Year"}]
        long = df.melt(
            id_vars=["Country", "Region", "Year"],
            value_vars=value_cols,
            var_name="OutcomeName",
            value_name="OutcomeValue",
        )
        rows.append(long)
    out = pd.concat(rows, ignore_index=True)
    out["Region"] = out["Region"].astype(str)
    out["Year"] = out["Year"].astype(int)
    out["OutcomeValue"] = pd.to_numeric(out["OutcomeValue"], errors="coerce")
    out = sort_region_rows(out.dropna(subset=["OutcomeValue"]),
        ["Country", "Region", "OutcomeName", "Year"]
    )
    group = out.groupby(["Country", "Region", "OutcomeName"], sort=False)
    out["Delta"] = group["OutcomeValue"].diff()
    out["PctDelta"] = out["Delta"] / group["OutcomeValue"].shift(1).abs()
    out["CumulativeDelta3"] = out["OutcomeValue"] - group["OutcomeValue"].shift(3)
    out["FutureLevel2"] = group["OutcomeValue"].shift(-2)
    out["FutureDelta2"] = out["FutureLevel2"] - out["OutcomeValue"]
    for col in ["PctDelta", "FutureDelta2"]:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
    out["TrendUp"] = (out["Delta"] > 0).astype(float)
    out.loc[out["Delta"].isna(), "TrendUp"] = np.nan
    abs_delta = out["Delta"].abs()
    stable_threshold = abs_delta.groupby([out["Country"], out["OutcomeName"]]).transform(
        lambda s: s.dropna().quantile(0.25) if s.notna().any() else np.nan
    )
    out["MultiClassTrend"] = np.nan
    out.loc[(out["Delta"].notna()) & (abs_delta <= stable_threshold), "MultiClassTrend"] = 1
    out.loc[(out["Delta"].notna()) & (out["Delta"] < -stable_threshold), "MultiClassTrend"] = 0
    out.loc[(out["Delta"].notna()) & (out["Delta"] > stable_threshold), "MultiClassTrend"] = 2
    out["TrendMagnitude"] = np.nan
    trend_mag_bins = abs_delta.groupby([out["Country"], out["OutcomeName"]]).transform(
        lambda s: pd.qcut(s.rank(method="first"), q=3, labels=False, duplicates="drop")
        if s.notna().sum() >= 3
        else pd.Series(np.nan, index=s.index)
    )
    out.loc[out["Delta"].notna(), "TrendMagnitude"] = trend_mag_bins[out["Delta"].notna()]
    for lag in [1, 2, 3]:
        out[f"Y_lag{lag}"] = group["OutcomeValue"].shift(lag)
    return out.reset_index(drop=True)


def apply_random_mask(features: pd.DataFrame, mask_rate: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    masked = features.copy()
    rng = np.random.default_rng(seed)
    rows = []
    for col in RAW_FEATURE_COLS:
        observed = masked[col].notna().to_numpy()
        random_draw = rng.random(len(masked)) < mask_rate
        to_mask = observed & random_draw
        masked.loc[to_mask, col] = np.nan
        rows.append(
            {
                "mask_rate": mask_rate,
                "seed": seed,
                "feature": col,
                "original_observed_n": int(observed.sum()),
                "random_masked_n": int(to_mask.sum()),
                "random_masked_share_of_observed": float(to_mask.sum() / observed.sum())
                if observed.sum()
                else np.nan,
            }
        )
    return masked, pd.DataFrame(rows)


def zscore_with_train_params(df: pd.DataFrame, train_years: set[int], col: str, reverse: bool) -> pd.Series:
    x = -df[col] if reverse else df[col]
    train = x[df["Year"].isin(train_years)]
    mean = train.mean(skipna=True)
    std = train.std(skipna=True, ddof=0)
    if pd.isna(mean) or pd.isna(std) or std == 0:
        return pd.Series(np.nan, index=df.index)
    return (x - mean) / std


def build_composites(masked_features: pd.DataFrame, train_years: set[int]) -> pd.DataFrame:
    z = pd.DataFrame(index=masked_features.index)
    for col in RAW_FEATURE_COLS:
        z[col] = zscore_with_train_params(
            masked_features,
            train_years,
            col,
            col in POLLUTION_COLS or col in EDU_NEGATIVE_COLS,
        )

    comp = masked_features[["Country", "Region", "Year"]].copy()
    comp["Econ"] = z[ECON_COLS].mean(axis=1, skipna=True)
    comp["Edu"] = z[EDU_COLS].mean(axis=1, skipna=True)
    comp["Env"] = z[ENV_COLS].mean(axis=1, skipna=True)
    comp["Econ_n"] = z[ECON_COLS].notna().sum(axis=1)
    comp["Edu_n"] = z[EDU_COLS].notna().sum(axis=1)
    comp["Env_n"] = z[ENV_COLS].notna().sum(axis=1)
    for name in COMPOSITE_NAMES:
        comp.loc[comp[f"{name}_n"] == 0, name] = np.nan
    return sort_region_rows(comp, ["Country", "Region", "Year"]).reset_index(drop=True)


def add_dynamic_features(comp: pd.DataFrame) -> pd.DataFrame:
    df = comp.copy()
    group = df.groupby(["Country", "Region"], sort=False)
    for name in COMPOSITE_NAMES:
        for lag in range(15):
            df[f"{name}_lag{lag}"] = group[name].shift(lag)
        df[f"{name}_same"] = df[f"{name}_lag0"]
        df[f"{name}_early_1_3"] = df[[f"{name}_lag{i}" for i in range(1, 4)]].mean(axis=1, skipna=True)
        df[f"{name}_mid_4_7"] = df[[f"{name}_lag{i}" for i in range(4, 8)]].mean(axis=1, skipna=True)
        df[f"{name}_late_8_9"] = df[[f"{name}_lag{i}" for i in range(8, 10)]].mean(axis=1, skipna=True)
        df[f"{name}_cum1_3"] = df[[f"{name}_lag{i}" for i in range(1, 4)]].mean(axis=1, skipna=True)
        df[f"{name}_cum4_7"] = df[[f"{name}_lag{i}" for i in range(4, 8)]].mean(axis=1, skipna=True)
        df[f"{name}_cum0_14"] = df[[f"{name}_lag{i}" for i in range(0, 15)]].mean(axis=1, skipna=True)
    return df


def make_design(
    train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], fixed_effects: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    categorical_cols = ["Country", "OutcomeName"]
    numeric_feature_cols = feature_cols
    if fixed_effects:
        categorical_cols = categorical_cols + ["Region", "Year"]
        numeric_feature_cols = [c for c in feature_cols if c != "Year"]
    train_x = train[categorical_cols + numeric_feature_cols].copy()
    test_x = test[categorical_cols + numeric_feature_cols].copy()
    if fixed_effects:
        train_x["Year"] = train_x["Year"].astype(str)
        test_x["Year"] = test_x["Year"].astype(str)
    all_x = pd.concat([train_x, test_x], ignore_index=True)
    if "Region" in categorical_cols:
        all_x["Region"] = pd.Categorical(
            all_x["Region"],
            categories=sorted(all_x["Region"].dropna().unique(), key=region_order_key),
        )
    all_x = pd.get_dummies(all_x, columns=categorical_cols, dummy_na=False)
    train_encoded = all_x.iloc[: len(train_x)].reset_index(drop=True)
    test_encoded = all_x.iloc[len(train_x) :].reset_index(drop=True)

    all_nan_cols = train_encoded.columns[train_encoded.isna().all()].tolist()
    if all_nan_cols:
        train_encoded = train_encoded.drop(columns=all_nan_cols)
        test_encoded = test_encoded.drop(columns=all_nan_cols)
    return train_encoded, test_encoded


def standardize_target(
    train: pd.DataFrame, test: pd.DataFrame, value_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["Country", "OutcomeName"]
    stats = (
        train.groupby(keys)[value_col]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "_target_mean", "std": "_target_std", "count": "_target_count"})
        .reset_index()
    )
    stats["_target_std"] = stats["_target_std"].replace(0, np.nan)
    train2 = train.merge(stats, on=keys, how="left")
    test2 = test.merge(stats, on=keys, how="left")
    for df in [train2, test2]:
        df["_target_z"] = (df[value_col] - df["_target_mean"]) / df["_target_std"]
    train2 = train2.dropna(subset=["_target_z"])
    test2 = test2.dropna(subset=["_target_z"])
    return train2, test2


def regression_model_specs(seed: int) -> dict[str, tuple[object, bool, bool]]:
    random_state = int(seed % 1_000_000 + RANDOM_STATE_OFFSET)
    specs: dict[str, tuple[object, bool, bool]] = {
        "Ridge": (Ridge(alpha=1.0), True, False),
        "ElasticNet": (
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000, random_state=random_state),
            True,
            False,
        ),
        "RidgeRegionYearFE": (Ridge(alpha=1.0), True, True),
        "RandomForestRegressor": (
            RandomForestRegressor(n_estimators=10, min_samples_leaf=5, n_jobs=-1, random_state=random_state),
            False,
            False,
        ),
        "GradientBoostingRegressor": (
            GradientBoostingRegressor(n_estimators=12, max_depth=2, random_state=random_state),
            False,
            False,
        ),
        "HistGradientBoostingRegressor": (
            HistGradientBoostingRegressor(
                max_iter=12,
                max_leaf_nodes=8,
                learning_rate=0.08,
                random_state=random_state,
            ),
            False,
            False,
        ),
        "MLPRegressor": (
            MLPRegressor(
                hidden_layer_sizes=(16,),
                alpha=0.001,
                max_iter=60,
                early_stopping=True,
                random_state=random_state,
            ),
            True,
            False,
        ),
    }
    if XGBRegressor is not None:
        specs["XGBRegressor"] = (
            XGBRegressor(
                n_estimators=12,
                max_depth=2,
                learning_rate=0.06,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                n_jobs=1,
                random_state=random_state,
            ),
            False,
            False,
        )
    if LGBMRegressor is not None:
        specs["LGBMRegressor"] = (
            LGBMRegressor(
                n_estimators=12,
                max_depth=2,
                learning_rate=0.08,
                min_child_samples=5,
                verbosity=-1,
                random_state=random_state,
                n_jobs=1,
            ),
            False,
            False,
        )
    if CatBoostRegressor is not None:
        specs["CatBoostRegressor"] = (
            CatBoostRegressor(
                iterations=12,
                depth=2,
                learning_rate=0.08,
                loss_function="RMSE",
                verbose=False,
                allow_writing_files=False,
                random_seed=random_state,
                thread_count=1,
            ),
            False,
            False,
        )
    return specs


def classifier_model_specs(seed: int, n_classes: int) -> dict[str, tuple[object, bool, bool]]:
    random_state = int(seed % 1_000_000 + RANDOM_STATE_OFFSET)
    xgb_objective = "binary:logistic" if n_classes == 2 else "multi:softmax"
    specs: dict[str, tuple[object, bool, bool]] = {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, random_state=random_state),
            True,
            False,
        ),
        "LogisticRegionYearFE": (
            LogisticRegression(max_iter=2000, random_state=random_state),
            True,
            True,
        ),
        "RandomForestClassifier": (
            RandomForestClassifier(n_estimators=10, min_samples_leaf=5, n_jobs=-1, random_state=random_state),
            False,
            False,
        ),
        "GradientBoostingClassifier": (
            GradientBoostingClassifier(n_estimators=12, max_depth=2, random_state=random_state),
            False,
            False,
        ),
        "HistGradientBoostingClassifier": (
            HistGradientBoostingClassifier(
                max_iter=12,
                max_leaf_nodes=8,
                learning_rate=0.08,
                random_state=random_state,
            ),
            False,
            False,
        ),
        "MLPClassifier": (
            MLPClassifier(
                hidden_layer_sizes=(16,),
                alpha=0.001,
                max_iter=60,
                early_stopping=True,
                random_state=random_state,
            ),
            True,
            False,
        ),
    }
    if XGBClassifier is not None:
        specs["XGBClassifier"] = (
            XGBClassifier(
                n_estimators=12,
                max_depth=2,
                learning_rate=0.06,
                subsample=0.9,
                colsample_bytree=0.9,
                objective=xgb_objective,
                n_jobs=1,
                random_state=random_state,
            ),
            False,
            False,
        )
    if LGBMClassifier is not None:
        specs["LGBMClassifier"] = (
            LGBMClassifier(
                n_estimators=12,
                max_depth=2,
                learning_rate=0.08,
                min_child_samples=5,
                verbosity=-1,
                random_state=random_state,
                n_jobs=1,
            ),
            False,
            False,
        )
    if CatBoostClassifier is not None:
        specs["CatBoostClassifier"] = (
            CatBoostClassifier(
                iterations=12,
                depth=2,
                learning_rate=0.08,
                loss_function="Logloss" if n_classes == 2 else "MultiClass",
                verbose=False,
                allow_writing_files=False,
                random_seed=random_state,
                thread_count=1,
            ),
            False,
            False,
        )
    return specs


def make_pipeline_for_model(model: object, scale: bool) -> object:
    steps: list[object] = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    steps.append(model)
    return make_pipeline(*steps)


def fit_predict(model_name: str, model: object, scale: bool, x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame) -> np.ndarray:
    if model_name.startswith("CatBoost"):
        imputer = SimpleImputer(strategy="median")
        x_train_imp = pd.DataFrame(imputer.fit_transform(x_train), columns=x_train.columns)
        x_test_imp = pd.DataFrame(imputer.transform(x_test), columns=x_test.columns)
        model.fit(x_train_imp, y_train)
        return np.asarray(model.predict(x_test_imp))
    pipe = make_pipeline_for_model(model, scale)
    pipe.fit(x_train, y_train)
    return np.asarray(pipe.predict(x_test))


def regression_metrics(actual: pd.Series, pred: np.ndarray) -> dict:
    actual_arr = actual.to_numpy(dtype=float)
    pred_arr = np.asarray(pred, dtype=float)
    if len(actual_arr) == 0:
        return {"rmse": np.nan, "mae": np.nan, "corr": np.nan}
    corr = np.nan
    if len(actual_arr) > 1 and np.nanstd(actual_arr) > 0 and np.nanstd(pred_arr) > 0:
        corr = float(np.corrcoef(actual_arr, pred_arr)[0, 1])
    return {
        "rmse": float(math.sqrt(mean_squared_error(actual_arr, pred_arr))),
        "mae": float(mean_absolute_error(actual_arr, pred_arr)),
        "corr": corr,
    }


def run_one_fold(
    masked_features: pd.DataFrame,
    outcomes: pd.DataFrame,
    mask_rate: float,
    seed: int,
    test_year: int,
) -> FoldResult:
    train_years = set(range(int(masked_features["Year"].min()), test_year))
    comp = add_dynamic_features(build_composites(masked_features, train_years))
    panel = outcomes.merge(comp, on=["Country", "Region", "Year"], how="left")

    base_feature_cols = [
        "Year",
        "Econ_n",
        "Edu_n",
        "Env_n",
        "Y_lag1",
        "Y_lag2",
        "Y_lag3",
    ]
    dynamic_cols = [
        c
        for c in panel.columns
        if c.startswith("Econ_") or c.startswith("Edu_") or c.startswith("Env_")
    ]
    feature_cols = sorted(set(base_feature_cols + dynamic_cols))

    train_base = panel[panel["Year"] < test_year].copy()
    test_base = panel[panel["Year"] == test_year].copy()

    predictions: list[dict] = []
    skips: list[dict] = []

    regression_specs = [
        ("RawLevel", "OutcomeValue", False),
        ("LevelZ", "OutcomeValue", True),
        ("RawDelta", "Delta", False),
        ("DeltaZ", "Delta", True),
        ("PctDelta", "PctDelta", False),
        ("PctDeltaZ", "PctDelta", True),
        ("CumulativeDelta3", "CumulativeDelta3", False),
        ("CumulativeDelta3Z", "CumulativeDelta3", True),
        ("FutureLevel2", "FutureLevel2", False),
        ("FutureLevel2Z", "FutureLevel2", True),
        ("FutureDelta2", "FutureDelta2", False),
        ("FutureDelta2Z", "FutureDelta2", True),
    ]
    regressors = regression_model_specs(seed)

    for target_type, value_col, standardize in regression_specs:
        train = train_base.dropna(subset=[value_col]).copy()
        test = test_base.dropna(subset=[value_col]).copy()
        target_col = value_col
        if standardize:
            train, test = standardize_target(train, test, value_col)
            target_col = "_target_z"
        if len(train) < 30 or len(test) == 0:
            skips.append(skip_row(mask_rate, seed, test_year, target_type, "All", "insufficient regression rows"))
            continue
        for model_name, (model, scale, fixed_effects) in regressors.items():
            try:
                x_train, x_test = make_design(train, test, feature_cols, fixed_effects=fixed_effects)
                pred = fit_predict(model_name, model, scale, x_train, train[target_col], x_test)
            except Exception as exc:
                skips.append(skip_row(mask_rate, seed, test_year, target_type, model_name, repr(exc)))
                continue
            predictions.extend(
                prediction_rows(mask_rate, seed, test_year, target_type, model_name, test, test[target_col], pred)
            )

    classification_specs = [
        ("TrendUp", "TrendUp"),
        ("MultiClassTrend", "MultiClassTrend"),
        ("TrendMagnitude", "TrendMagnitude"),
    ]
    for target_type, value_col in classification_specs:
        train = train_base.dropna(subset=[value_col]).copy()
        test = test_base.dropna(subset=[value_col]).copy()
        if len(train) < 30 or len(test) == 0 or train[value_col].nunique() < 2:
            skips.append(skip_row(mask_rate, seed, test_year, target_type, "All", "insufficient class variation"))
            continue
        class_values = sorted(train[value_col].dropna().astype(int).unique())
        remap = {value: idx for idx, value in enumerate(class_values)}
        train_y = train[value_col].astype(int).map(remap)
        test_y = test[value_col].astype(int).map(remap)
        valid_test = test_y.notna()
        test = test.loc[valid_test].copy()
        test_y = test_y.loc[valid_test].astype(int)
        if len(test) == 0:
            skips.append(skip_row(mask_rate, seed, test_year, target_type, "All", "test classes unseen in train"))
            continue
        classifiers = classifier_model_specs(seed, n_classes=len(class_values))
        for model_name, (model, scale, fixed_effects) in classifiers.items():
            try:
                x_train, x_test = make_design(train, test, feature_cols, fixed_effects=fixed_effects)
                pred = fit_predict(model_name, model, scale, x_train, train_y, x_test)
            except Exception as exc:
                skips.append(skip_row(mask_rate, seed, test_year, target_type, model_name, repr(exc)))
                continue
            predictions.extend(
                prediction_rows(mask_rate, seed, test_year, target_type, model_name, test, test_y, pred)
            )

    return FoldResult(predictions=predictions, skips=skips)


def skip_row(mask_rate: float, seed: int, test_year: int, target_type: str, model_name: str, reason: str) -> dict:
    return {
        "mask_rate": mask_rate,
        "seed": seed,
        "test_year": test_year,
        "target_type": target_type,
        "model": model_name,
        "reason": reason,
    }


def prediction_rows(
    mask_rate: float,
    seed: int,
    test_year: int,
    target_type: str,
    model_name: str,
    test: pd.DataFrame,
    actual: pd.Series,
    predicted: np.ndarray,
) -> list[dict]:
    rows = []
    for idx, (_, row) in enumerate(test.reset_index(drop=True).iterrows()):
        rows.append(
            {
                "mask_rate": mask_rate,
                "seed": seed,
                "test_year": test_year,
                "Country": row["Country"],
                "Region": row["Region"],
                "Year": int(row["Year"]),
                "OutcomeName": row["OutcomeName"],
                "target_type": target_type,
                "model": model_name,
                "Actual": float(actual.reset_index(drop=True).iloc[idx]),
                "Predicted": float(predicted[idx]),
                "OutcomeValue": float(row["OutcomeValue"]) if pd.notna(row["OutcomeValue"]) else np.nan,
                "Delta": float(row["Delta"]) if pd.notna(row["Delta"]) else np.nan,
            }
        )
    return rows


def summarize_predictions(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    group_cols = ["mask_rate", "seed", "Country", "OutcomeName", "target_type", "model"]
    for keys, group in pred.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n"] = len(group)
        if row["target_type"] in {"TrendUp", "MultiClassTrend", "TrendMagnitude"}:
            row["accuracy"] = float(accuracy_score(group["Actual"].astype(int), group["Predicted"].astype(int)))
            row["rmse"] = np.nan
            row["mae"] = np.nan
            row["corr"] = np.nan
        else:
            row.update(regression_metrics(group["Actual"], group["Predicted"]))
            row["accuracy"] = np.nan
        metric_rows.append(row)
    by_seed = pd.DataFrame(metric_rows)

    summary_rows = []
    summary_cols = ["mask_rate", "Country", "OutcomeName", "target_type", "model"]
    metric_cols = ["rmse", "mae", "corr", "accuracy"]
    for keys, group in by_seed.groupby(summary_cols, dropna=False):
        row = dict(zip(summary_cols, keys))
        row["seed_n"] = group["seed"].nunique()
        row["prediction_n"] = int(group["n"].sum())
        for col in metric_cols:
            row[f"{col}_mean"] = group[col].mean(skipna=True)
            row[f"{col}_std"] = group[col].std(skipna=True)
        summary_rows.append(row)
    by_rate = pd.DataFrame(summary_rows)

    sens_rows = []
    for keys, group in by_rate.groupby(["Country", "OutcomeName", "target_type", "model"], dropna=False):
        group = group.sort_values("mask_rate")
        row = dict(zip(["Country", "OutcomeName", "target_type", "model"], keys))
        for col in ["rmse_mean", "mae_mean", "accuracy_mean"]:
            first = group[col].iloc[0] if col in group else np.nan
            last = group[col].iloc[-1] if col in group else np.nan
            row[f"{col}_at_min_mask"] = first
            row[f"{col}_at_max_mask"] = last
            row[f"{col}_max_minus_min"] = last - first if pd.notna(first) and pd.notna(last) else np.nan
        sens_rows.append(row)
    sensitivity = pd.DataFrame(sens_rows)
    return by_seed, by_rate, sensitivity


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else f"{x:.6g}")
        else:
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else str(x))
    headers = list(display.columns)
    rows = display.values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def write_report(
    pred: pd.DataFrame,
    by_seed: pd.DataFrame,
    by_rate: pd.DataFrame,
    sensitivity: pd.DataFrame,
    mask_index: pd.DataFrame,
    skip_log: pd.DataFrame,
) -> None:
    lines = [
        "# Experiment 3 report",
        "",
        "This run uses mixed China-US data, random masking of originally observed feature cells, and masked-mean composite factors.",
        "True missing values remain missing; random masks are counted separately in `random_mask_panel_index.csv`.",
        "",
        "## Configuration",
        "",
        f"- Mask rates: {MASK_RATES}",
        f"- Seeds: {len(SEEDS)} fixed seeds from {SEEDS[0]} to {SEEDS[-1]}",
        "- Models: Ridge, ElasticNet, fixed-effect Ridge/Logistic, RandomForest, GradientBoosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost, and MLP where available.",
        "- Regression targets: RawLevel, LevelZ, RawDelta, DeltaZ, PctDelta, PctDeltaZ, CumulativeDelta3, CumulativeDelta3Z, FutureLevel2, FutureLevel2Z, FutureDelta2, FutureDelta2Z.",
        "- Classification targets: TrendUp, MultiClassTrend, TrendMagnitude.",
        "- Composite factors: Econ, Edu, Env. No raw-factor model is used in this experiment.",
        "",
        "## Output sizes",
        "",
        f"- Predictions: {len(pred)} rows",
        f"- Per-seed metric rows: {len(by_seed)}",
        f"- Per-mask-rate metric rows: {len(by_rate)}",
        f"- Random mask index rows: {len(mask_index)}",
        f"- Skip log rows: {len(skip_log)}",
        f"- Prediction year range: {int(pred['Year'].min())} to {int(pred['Year'].max())}",
        "",
        "## Random mask summary",
        "",
    ]
    mask_summary = (
        mask_index.groupby(["mask_rate"])["random_masked_share_of_observed"]
        .mean()
        .reset_index()
    )
    lines.extend([markdown_table(mask_summary), "", "## Main metrics by mask rate", ""])

    display_cols = [
        "mask_rate",
        "Country",
        "OutcomeName",
        "target_type",
        "model",
        "seed_n",
        "prediction_n",
        "rmse_mean",
        "accuracy_mean",
    ]
    lines.append(markdown_table(by_rate[display_cols].head(80)))
    lines.extend(["", "## Sensitivity summary", ""])
    lines.append(markdown_table(sensitivity.head(80)))

    if not skip_log.empty:
        lines.extend(["", "## Skipped fits", ""])
        skip_summary = skip_log.groupby(["target_type", "model", "reason"]).size().reset_index(name="n")
        lines.append(markdown_table(skip_summary))

    # Documentation is centralized in the package-root README.md; CSV outputs remain unchanged.


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    features = load_feature_panel()
    outcomes = load_outcomes()
    test_years = [year for year in sorted(outcomes["Year"].unique()) if year >= 2018]

    all_skips = []
    all_mask_index = []
    prediction_path = OUT_DIR / "predictions_random_masked.csv"
    wrote_prediction_header = False
    prediction_count = 0

    for mask_rate in MASK_RATES:
        for seed in SEEDS:
            print(f"Running mask_rate={mask_rate}, seed={seed}", flush=True)
            masked, mask_index = apply_random_mask(features, mask_rate, seed)
            all_mask_index.append(mask_index)
            for test_year in test_years:
                result = run_one_fold(masked, outcomes, mask_rate, seed, int(test_year))
                all_skips.extend(result.skips)
                if result.predictions:
                    chunk = pd.DataFrame(result.predictions)
                    chunk.to_csv(
                        prediction_path,
                        mode="a",
                        header=not wrote_prediction_header,
                        index=False,
                    )
                    wrote_prediction_header = True
                    prediction_count += len(chunk)

    skip_cols = ["mask_rate", "seed", "test_year", "target_type", "model", "reason"]
    skip_log = pd.DataFrame(all_skips, columns=skip_cols)
    mask_index = pd.concat(all_mask_index, ignore_index=True)

    if not prediction_path.exists() or prediction_count == 0:
        raise RuntimeError("No predictions were produced; inspect skip_log.")

    pred = pd.read_csv(prediction_path)
    by_seed, by_rate, sensitivity = summarize_predictions(pred)

    mask_index.to_csv(OUT_DIR / "random_mask_panel_index.csv", index=False)
    by_seed.to_csv(OUT_DIR / "metrics_by_seed.csv", index=False)
    by_rate.to_csv(OUT_DIR / "metrics_by_mask_rate.csv", index=False)
    sensitivity.to_csv(OUT_DIR / "mask_sensitivity_summary.csv", index=False)
    skip_log.to_csv(OUT_DIR / "skip_log.csv", index=False)
    write_report(pred, by_seed, by_rate, sensitivity, mask_index, skip_log)

    print(f"Wrote outputs to {OUT_DIR}")
    print(f"Predictions: {prediction_count}")
    print(f"Per-seed metrics: {len(by_seed)}")
    print(f"Per-mask-rate metrics: {len(by_rate)}")
    print(f"Skipped fits: {len(skip_log)}")


if __name__ == "__main__":
    main()
