"""Unit tests for modular utilities: ranges, CSV validation, units, labels, PDF, i18n."""
import io
import pandas as pd
import numpy as np
import pytest
from sklearn.preprocessing import LabelEncoder

from utils.batch import build_template_csv, validate_and_prepare_batch
from utils.constants import (
    MODEL_COLUMNS,
    SCREENING_COLUMNS,
    UNIT_OPTIONS,
    convert_from_si,
    convert_to_si,
    resolve_class_names,
    validate_inputs,
)
from utils.explain import _extract_class_shap
from utils.i18n import TRANSLATIONS, t
from utils.ranges import classify_value
from utils.report import build_pdf_report


class _DummyModel:
    def __init__(self, classes):
        self.classes_ = np.array(classes)


def test_range_classification_core_markers():
    assert classify_value("HbA1c", 5.2, "Male") == "Normal"
    assert classify_value("HbA1c", 6.0, "Male") == "Borderline"
    assert classify_value("HbA1c", 6.5, "Female") == "High"

    assert classify_value("BMI", 22.0, "Male") == "Normal"
    assert classify_value("BMI", 27.0, "Male") == "Borderline"
    assert classify_value("BMI", 32.0, "Female") == "High"

    assert classify_value("Chol", 4.5, "Male") == "Normal"
    assert classify_value("Chol", 5.6, "Male") == "Borderline"
    assert classify_value("Chol", 6.8, "Male") == "High"

    assert classify_value("TG", 1.2, "Male") == "Normal"
    assert classify_value("TG", 2.0, "Male") == "Borderline"
    assert classify_value("TG", 3.0, "Male") == "High"


def test_range_classification_sex_specific():
    # HDL: Male normal >= 1.03, Female normal >= 1.29
    assert classify_value("HDL", 1.15, "Male") == "Normal"
    assert classify_value("HDL", 1.15, "Female") == "Borderline"
    assert classify_value("HDL", 0.80, "Male") == "High"

    # Cr: Male normal 62-106, Female normal 44-88
    assert classify_value("Cr", 95.0, "Male") == "Normal"
    assert classify_value("Cr", 95.0, "Female") == "Borderline"
    assert classify_value("Cr", 140.0, "Male") == "High"


def test_unit_conversion_roundtrip():
    si = {
        "AGE": 50, "Urea": 5.0, "Cr": 70.0, "HbA1c": 6.1,
        "Chol": 4.8, "TG": 1.8, "HDL": 1.1, "LDL": 2.6,
        "VLDL": 0.8, "BMI": 26.5, "Gender_M": 1,
    }
    mgdl = convert_from_si(si, UNIT_OPTIONS[1])
    back = convert_to_si(mgdl, UNIT_OPTIONS[1])
    for k in si:
        assert np.isclose(back[k], si[k], rtol=1e-5, atol=1e-5), f"Mismatch on {k}"


def test_label_mapping_from_encoder_and_fallback():
    le = LabelEncoder()
    le.fit(["Y", "N", "P"])  # Sorted alphabetically: ['N', 'P', 'Y']
    m = _DummyModel([0, 1, 2])
    assert resolve_class_names(m, le) == ["Non-Diabetic", "Pre-Diabetic", "Diabetic"]

    m_reordered = _DummyModel([2, 0, 1])
    assert resolve_class_names(m_reordered, le) == ["Diabetic", "Non-Diabetic", "Pre-Diabetic"]
    assert resolve_class_names(m, None) == ["Non-Diabetic", "Pre-Diabetic", "Diabetic"]


def test_batch_csv_validation_happy_and_error_paths():
    # Valid template CSV
    tmpl_bytes = build_template_csv(UNIT_OPTIONS[0], include_hba1c=True)
    df_ok = pd.read_csv(io.BytesIO(tmpl_bytes))
    si_df, errs, warns = validate_and_prepare_batch(df_ok, MODEL_COLUMNS, UNIT_OPTIONS[0])
    assert si_df is not None and len(si_df) == 3
    assert errs == []

    # Valid mg/dL screening template
    tmpl_scr = build_template_csv(UNIT_OPTIONS[1], include_hba1c=False)
    df_scr = pd.read_csv(io.BytesIO(tmpl_scr))
    si_scr, errs_scr, _ = validate_and_prepare_batch(df_scr, SCREENING_COLUMNS, UNIT_OPTIONS[1])
    assert si_scr is not None and list(si_scr.columns) == SCREENING_COLUMNS
    assert errs_scr == []

    # Empty CSV
    si_empty, errs_empty, _ = validate_and_prepare_batch(pd.DataFrame(), MODEL_COLUMNS, UNIT_OPTIONS[0])
    assert si_empty is None and errs_empty

    # Missing column
    df_bad_col = df_ok.drop(columns=["HbA1c"])
    si_bc, errs_bc, _ = validate_and_prepare_batch(df_bad_col, MODEL_COLUMNS, UNIT_OPTIONS[0])
    assert si_bc is None and "HbA1c" in errs_bc[0]

    # Non-numeric & missing values
    df_bad_val = df_ok.copy()
    df_bad_val["BMI"] = df_bad_val["BMI"].astype(object)
    df_bad_val.loc[0, "BMI"] = "abc"
    df_bad_val.loc[1, "Chol"] = np.nan
    si_bv, errs_bv, _ = validate_and_prepare_batch(df_bad_val, MODEL_COLUMNS, UNIT_OPTIONS[0])
    assert si_bv is None and len(errs_bv) == 2

    # Out-of-range warning
    df_warn = df_ok.copy()
    df_warn.loc[0, "HbA1c"] = 1.5
    si_w, errs_w, warns_w = validate_and_prepare_batch(df_warn, MODEL_COLUMNS, UNIT_OPTIONS[0])
    assert si_w is not None and errs_w == [] and len(warns_w) == 1


def test_validate_inputs_extreme_values():
    alerts = validate_inputs(
        {"AGE": 12, "BMI": 55.0, "HbA1c": 2.0, "Chol": 0.0, "HDL": 1.0, "LDL": 2.0, "Cr": 0.0, "Urea": 25.0},
        include_hba1c=True,
    )
    levels = [lvl for lvl, _ in alerts]
    assert "error" in levels
    assert levels.count("warning") >= 4


def test_pdf_report_generation():
    si = {
        "AGE": 50, "Urea": 4.3, "Cr": 59.0, "HbA1c": 6.1,
        "Chol": 4.0, "TG": 2.4, "HDL": 1.0, "LDL": 1.8,
        "VLDL": 0.7, "BMI": 24.0, "Gender_M": 1,
    }
    pdf_en = build_pdf_report(
        si_inputs=si, sex="Male", unit_system=UNIT_OPTIONS[0],
        model_label="Full Model (with HbA1c)", predicted_label="Pre-Diabetic",
        class_names=["Non-Diabetic", "Pre-Diabetic", "Diabetic"],
        probabilities=[0.01, 0.96, 0.03], risk_score_pct=99.0,
        include_hba1c=True, ui_lang="en",
    )
    assert pdf_en.startswith(b"%PDF") and len(pdf_en) > 1000

    pdf_te = build_pdf_report(
        si_inputs=si, sex="Male", unit_system=UNIT_OPTIONS[1],
        model_label="Full Model (with HbA1c)", predicted_label="Pre-Diabetic",
        class_names=["Non-Diabetic", "Pre-Diabetic", "Diabetic"],
        probabilities=[0.01, 0.96, 0.03], risk_score_pct=99.0,
        include_hba1c=True, ui_lang="te",
    )
    assert pdf_te.startswith(b"%PDF") and len(pdf_te) > 1000


def test_shap_shape_normalization():
    sv_3d = np.array([[[0.1, 0.2, -0.3], [0.05, 0.4, -0.45]]])
    contrib, base = _extract_class_shap(sv_3d, np.array([0.1, 0.2, 0.7]), 1)
    assert np.allclose(contrib, [0.2, 0.4])
    assert np.isclose(base, 0.2)

    sv_list = [np.array([[0.1, 0.05]]), np.array([[0.2, 0.4]]), np.array([[-0.3, -0.45]])]
    contrib2, base2 = _extract_class_shap(sv_list, [0.1, 0.2, 0.7], 2)
    assert np.allclose(contrib2, [-0.3, -0.45])
    assert np.isclose(base2, 0.7)


def test_i18n_fallback():
    assert t("nonexistent_key_xyz", "te") == "nonexistent_key_xyz"
    assert t("hero_title", "en") in TRANSLATIONS["en"].values()
    assert t("hero_title", "hi") != t("hero_title", "en")
    assert t("hero_title", "te") != t("hero_title", "en")
