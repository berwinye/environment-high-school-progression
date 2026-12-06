"""Independent checks: indicator inputs, paper rounding, result tables and PNG pixels."""
from pathlib import Path
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import platform
import sys

import numpy as np
import pandas as pd
from PIL import Image
from matplotlib import font_manager
from validate_inputs import input_checks

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = input_checks(ROOT)
    def check(name, ok, **details):
        checks.append({"check": name, "pass": bool(ok), **details})
    expected_numbers = json.loads((ROOT / "config" / "paper_numbers.json").read_text())
    table_files = {
        "S4": ("Table_S4_prediction_performance.csv", 1),
        "S5": ("Table_S5_random_masking.csv", 3),
        "S6": ("Table_S6_heatmap_valid_region.csv", 1),
        "S7": ("Table_S7_map_effect_summary.csv", 1),
    }
    for key, (filename, nonnumeric_columns) in table_files.items():
        generated = pd.read_csv(RESULTS / "tables" / filename)
        reference = pd.read_csv(ROOT / "reference" / "tables" / filename)
        numeric = list(generated.select_dtypes(include="number").columns)
        same_schema = list(generated.columns) == list(reference.columns) and len(generated) == len(reference)
        check(f"{key}_schema_and_row_count", same_schema, rows=len(generated))
        if not same_schema:
            continue
        for column in generated.columns:
            if column in numeric:
                a, b = generated[column].to_numpy(), reference[column].to_numpy()
                ok = np.isclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True).all()
                check(f"{key}_reference_{column}", ok, max_absolute_difference=float(np.max(np.abs(a-b))))
            else:
                check(f"{key}_reference_{column}", generated[column].fillna("").equals(reference[column].fillna("")))
        actual_paper_cells = generated.iloc[:, nonnumeric_columns:nonnumeric_columns+len(expected_numbers[key][0])].to_numpy()
        if actual_paper_cells.shape != np.asarray(expected_numbers[key]).shape:
            check(f"{key}_paper_numeric_shape", False)
            continue
        for i, row in enumerate(expected_numbers[key]):
            for j, expected in enumerate(row):
                places = max(0, -Decimal(expected).as_tuple().exponent)
                actual = f"{float(actual_paper_cells[i,j]):.{places}f}"
                check(f"{key}_paper_row{i+1}_number{j+1}", Decimal(actual) == Decimal(expected),
                      expected=expected, actual_rounded=actual)
    # Descriptive tables are versioned metadata; they must not be confused with model-derived evidence.
    metadata = json.loads((ROOT / "config" / "descriptive_tables.json").read_text())
    for name, table in metadata.items():
        generated = pd.read_csv(RESULTS / "tables" / f"{name}.csv", dtype=str).fillna("")
        expected = pd.DataFrame(table["rows"], columns=table["header"]).fillna("").astype(str)
        check(name+"_descriptive_metadata", generated.equals(expected), rows=len(generated))
    claim = pd.read_csv(RESULTS / "tables" / "claim_direction_checks.csv")
    reference_claim = pd.read_csv(ROOT / "reference" / "tables" / "claim_direction_checks.csv")
    for column in claim.columns:
        if pd.api.types.is_numeric_dtype(claim[column]) and not pd.api.types.is_bool_dtype(claim[column]):
            ok = np.isclose(claim[column], reference_claim[column], rtol=1e-12, atol=1e-12).all()
        else:
            ok = claim[column].equals(reference_claim[column])
        check("directional_claim_"+column, ok)
    check("economic_amplification_direction_in_all_scopes", claim["Higher_economy_stronger_environment_effect"].all())
    check("educational_buffering_direction_in_all_scopes", claim["Higher_education_weaker_environment_effect"].all())
    pred = pd.read_csv(RESULTS / "tables" / "Table_S4_prediction_performance.csv")
    mask = pd.read_csv(RESULTS / "tables" / "Table_S5_random_masking.csv")
    for label, mask_label in [("Model including an environmental cumulative window", "Main model with environment"), ("No-environment comparison model", "No-environment comparison model")]:
        p = pred[pred["Model_setting"].eq(label)].iloc[0]
        m = mask[mask["Model"].eq(mask_label) & mask["Masking_rate"].eq("0%") & mask["Scope"].eq("Overall")].iloc[0]
        check(label+"_prediction_equals_mask0", all(np.isclose(p[a], m[b], rtol=1e-12, atol=1e-12) for a,b in
              [("Mean_RMSE","RMSE"),("Mean_MAE","MAE"),("Mean_Corr","Corr"),("N_pred","N_pred")]))
    # Recompute the reported mean directly from its five yearly MixedTotal rows.
    fold = pd.read_csv(RESULTS / "outputs_cum0_14_educurrent_prediction_and_mask" / "prediction_fold_metrics.csv")
    subset = fold[fold["Country"].eq("MixedTotal") & fold["step"].eq("2_cum0_14")]
    mean = float(subset["rmse"].mean())
    check("main_model_RMSE_from_yearly_folds", np.isclose(mean, pred.iloc[3]["Mean_RMSE"], atol=1e-14),
          rmse=mean, feature_years=subset["test_year"].astype(int).tolist(), prediction_n=int(subset["n"].sum()))
    for filename in ["Figure_1_environment_effect_heatmap.png", "Figure_2_2024_spatial_map.png", "Figure_3_2024_country_context_heatmaps.png"]:
        actual_path, ref_path = RESULTS / "figures" / filename, ROOT / "reference" / "figures" / filename
        a, b = np.asarray(Image.open(actual_path).convert("RGBA")), np.asarray(Image.open(ref_path).convert("RGBA"))
        identical_shape = a.shape == b.shape
        different_pixels = int(np.any(a != b, axis=2).sum()) if identical_shape else None
        byte_identical = sha(actual_path) == sha(ref_path)
        check(filename+"_pixel_identity", identical_shape and different_pixels == 0 and byte_identical,
              shape=list(a.shape), reference_shape=list(b.shape), different_pixels=different_pixels,
              sha256=sha(actual_path), reference_sha256=sha(ref_path), byte_identical=byte_identical)
    font = Path(font_manager.findfont("Songti SC", fallback_to_default=True))
    packages = ["numpy","pandas","scipy","scikit-learn","matplotlib","geopandas","shapely","pillow","openpyxl","pyproj","pyogrio","threadpoolctl"]
    environment = {"python": sys.version, "platform": platform.platform(),
                   "packages": {p: importlib.metadata.version(p) for p in packages},
                   "map_font_filename": font.name, "map_font_sha256": sha(font)}
    passed = all(c["pass"] for c in checks)
    report = {"all_reproduction_checks_passed": passed, "checks": checks, "environment": environment,
              "data_stage": "analysis-ready component indicators and annual outcome series",
              "scientific_and_release_status": "Reproduction does not verify upstream raw-data processing or scientific assumptions."}
    (RESULTS / "verification_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"passed": passed, "checks": len(checks), "failures": [c for c in checks if not c["pass"]]}, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
