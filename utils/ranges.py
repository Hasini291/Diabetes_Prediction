"""Healthy / Borderline / High reference range configuration and classification.

All thresholds are stored in native SI units (mmol/L, µmol/L, %, kg/m²).
Sources cited next to each entry. Items where lab cutoffs vary noticeably across
assays/populations are marked with TODO for clinical review.
"""
from __future__ import annotations

import pandas as pd

from utils.constants import (
    MGDL_TO_MMOLL_CHOL,
    MGDL_TO_MMOLL_TG,
    MGDL_TO_MMOLL_UREA,
    MGDL_TO_UMOLL_CR,
    is_mgdl_unit,
    unit_label,
)

# Reference ranges in SI units.
# Status labels returned: "Normal", "Borderline", "High" (low HDL / underweight mapped thoughtfully).
REFERENCE_RANGES = {
    # Source: American Diabetes Association (ADA) Standards of Care in Diabetes (2024)
    "HbA1c": {
        "label": "HbA1c",
        "source": "ADA Standards of Care 2024",
        "normal_text_si": "< 5.7 %",
        "borderline_text_si": "5.7 – 6.4 %",
        "high_text_si": "≥ 6.5 %",
        "normal_text_mgdl": "< 5.7 %",
        "borderline_text_mgdl": "5.7 – 6.4 %",
        "high_text_mgdl": "≥ 6.5 %",
    },
    # Source: World Health Organization (WHO) adult BMI classification
    "BMI": {
        "label": "BMI",
        "source": "WHO Adult BMI Classification",
        "normal_text_si": "18.5 – 24.9 kg/m²",
        "borderline_text_si": "25.0 – 29.9 kg/m² (or <18.5)",
        "high_text_si": "≥ 30.0 kg/m²",
        "normal_text_mgdl": "18.5 – 24.9 kg/m²",
        "borderline_text_mgdl": "25.0 – 29.9 kg/m² (or <18.5)",
        "high_text_mgdl": "≥ 30.0 kg/m²",
    },
    # Source: NCEP ATP III / AHA (200 mg/dL = 5.17 mmol/L, 240 mg/dL = 6.21 mmol/L)
    "Chol": {
        "label": "Total Cholesterol",
        "source": "NCEP ATP III / AHA",
        "normal_text_si": "< 5.2 mmol/L",
        "borderline_text_si": "5.2 – 6.1 mmol/L",
        "high_text_si": "≥ 6.2 mmol/L",
        "normal_text_mgdl": "< 200 mg/dL",
        "borderline_text_mgdl": "200 – 239 mg/dL",
        "high_text_mgdl": "≥ 240 mg/dL",
    },
    # Source: NCEP ATP III / AHA (150 mg/dL = 1.69 mmol/L, 200 mg/dL = 2.26 mmol/L)
    "TG": {
        "label": "Triglycerides (TG)",
        "source": "NCEP ATP III / AHA",
        "normal_text_si": "< 1.7 mmol/L",
        "borderline_text_si": "1.7 – 2.2 mmol/L",
        "high_text_si": "≥ 2.3 mmol/L",
        "normal_text_mgdl": "< 150 mg/dL",
        "borderline_text_mgdl": "150 – 199 mg/dL",
        "high_text_mgdl": "≥ 200 mg/dL",
    },
    # Source: NCEP ATP III / AHA (sex-specific desirable thresholds: M ≥ 1.03 mmol/L / 40 mg/dL; F ≥ 1.29 mmol/L / 50 mg/dL)
    "HDL": {
        "label": "HDL",
        "source": "NCEP ATP III / AHA (sex-specific)",
        "normal_text_si": "M ≥ 1.03 | F ≥ 1.29 mmol/L (optimal ≥ 1.55)",
        "borderline_text_si": "M 0.90–1.02 | F 1.10–1.28 mmol/L",
        "high_text_si": "M < 0.90 | F < 1.10 mmol/L (low = higher risk)",
        "normal_text_mgdl": "M ≥ 40 | F ≥ 50 mg/dL",
        "borderline_text_mgdl": "M 35–39 | F 42–49 mg/dL",
        "high_text_mgdl": "M < 35 | F < 42 mg/dL (low = higher risk)",
    },
    # Source: NCEP ATP III / AHA (100 mg/dL = 2.59 mmol/L, 160 mg/dL = 4.14 mmol/L)
    "LDL": {
        "label": "LDL",
        "source": "NCEP ATP III / AHA",
        "normal_text_si": "< 2.6 mmol/L",
        "borderline_text_si": "2.6 – 4.1 mmol/L",
        "high_text_si": "≥ 4.1 mmol/L",
        "normal_text_mgdl": "< 100 mg/dL",
        "borderline_text_mgdl": "100 – 159 mg/dL",
        "high_text_mgdl": "≥ 160 mg/dL",
    },
    # TODO: Confirm lab-specific VLDL cutoff; commonly estimated as TG/5 (mg/dL) or ~0.1–0.8 mmol/L (5–30 mg/dL)
    "VLDL": {
        "label": "VLDL",
        "source": "MedlinePlus (TODO: verify assay-specific cutoff)",
        "normal_text_si": "0.1 – 0.8 mmol/L",
        "borderline_text_si": "0.8 – 1.0 mmol/L",
        "high_text_si": "> 1.0 mmol/L",
        "normal_text_mgdl": "5 – 30 mg/dL",
        "borderline_text_mgdl": "31 – 39 mg/dL",
        "high_text_mgdl": "≥ 40 mg/dL",
    },
    # TODO: Confirm lab-specific Urea adult reference interval (NHS commonly quotes 2.5–7.8 mmol/L; age-dependent)
    "Urea": {
        "label": "Urea",
        "source": "NHS Pathology Harmony (TODO: verify local lab range)",
        "normal_text_si": "2.5 – 7.8 mmol/L",
        "borderline_text_si": "7.9 – 10.0 mmol/L (or <2.5)",
        "high_text_si": "> 10.0 mmol/L",
        "normal_text_mgdl": "15 – 47 mg/dL",
        "borderline_text_mgdl": "48 – 60 mg/dL (or <15)",
        "high_text_mgdl": "> 60 mg/dL",
    },
    # Source: Mayo Clinic / NHS Pathology (sex-specific serum creatinine)
    "Cr": {
        "label": "Creatinine (Cr)",
        "source": "Mayo Clinic / NHS (sex-specific)",
        "normal_text_si": "M 62–106 | F 44–88 µmol/L",
        "borderline_text_si": "M 107–133 | F 89–115 µmol/L",
        "high_text_si": "M > 133 | F > 115 µmol/L",
        "normal_text_mgdl": "M 0.70–1.20 | F 0.50–1.00 mg/dL",
        "borderline_text_mgdl": "M 1.21–1.50 | F 1.01–1.30 mg/dL",
        "high_text_mgdl": "M > 1.50 | F > 1.30 mg/dL",
    },
}

ORDERED_RANGE_FEATURES = ["HbA1c", "BMI", "Chol", "TG", "HDL", "LDL", "VLDL", "Urea", "Cr"]


def classify_value(feature: str, value_si: float, sex: str = "Male") -> str:
    """Classify a single SI measurement as 'Normal', 'Borderline', or 'High'."""
    v = float(value_si)
    is_male = str(sex).lower().startswith("m")

    if feature == "HbA1c":
        if v < 5.7:
            return "Normal"
        if v < 6.5:
            return "Borderline"
        return "High"

    if feature == "BMI":
        if 18.5 <= v < 25.0:
            return "Normal"
        if (16.5 <= v < 18.5) or (25.0 <= v < 30.0):
            return "Borderline"
        return "High"

    if feature == "Chol":
        if v < 5.17:
            return "Normal"
        if v < 6.21:
            return "Borderline"
        return "High"

    if feature == "TG":
        if v < 1.69:
            return "Normal"
        if v < 2.26:
            return "Borderline"
        return "High"

    if feature == "HDL":
        # Lower HDL indicates higher cardiovascular/metabolic risk
        low_cut = 1.03 if is_male else 1.29
        border_cut = 0.90 if is_male else 1.10
        if v >= low_cut:
            return "Normal"
        if v >= border_cut:
            return "Borderline"
        return "High"

    if feature == "LDL":
        if v < 2.59:
            return "Normal"
        if v < 4.14:
            return "Borderline"
        return "High"

    if feature == "VLDL":
        # TODO: Align with final local lab VLDL cutoff if confirmed
        if v <= 0.80:
            return "Normal"
        if v <= 1.03:
            return "Borderline"
        return "High"

    if feature == "Urea":
        # TODO: Align with final local lab Urea cutoff if confirmed
        if 2.5 <= v <= 7.8:
            return "Normal"
        if (1.8 <= v < 2.5) or (7.8 < v <= 10.0):
            return "Borderline"
        return "High"

    if feature == "Cr":
        low_norm, high_norm, high_border = (62.0, 106.0, 133.0) if is_male else (44.0, 88.0, 115.0)
        if low_norm <= v <= high_norm:
            return "Normal"
        if (low_norm * 0.8 <= v < low_norm) or (high_norm < v <= high_border):
            return "Borderline"
        return "High"

    return "Normal"


def format_display_value(feature: str, value_si: float, unit_system: str) -> str:
    """Format a single SI value in the user's selected unit system."""
    mgdl = is_mgdl_unit(unit_system)
    v = float(value_si)
    if mgdl:
        if feature in ("Chol", "HDL", "LDL", "VLDL"):
            return f"{v / MGDL_TO_MMOLL_CHOL:.0f} {unit_label(feature, unit_system)}"
        if feature == "TG":
            return f"{v / MGDL_TO_MMOLL_TG:.0f} {unit_label(feature, unit_system)}"
        if feature == "Urea":
            return f"{v / MGDL_TO_MMOLL_UREA:.1f} {unit_label(feature, unit_system)}"
        if feature == "Cr":
            return f"{v / MGDL_TO_UMOLL_CR:.2f} {unit_label(feature, unit_system)}"
    if feature == "Cr":
        return f"{v:.0f} {unit_label(feature, unit_system)}"
    if feature in ("Chol", "TG", "HDL", "LDL", "VLDL", "Urea"):
        return f"{v:.2f} {unit_label(feature, unit_system)}"
    return f"{v:.1f} {unit_label(feature, unit_system)}"


def build_range_comparison_rows(
    si_inputs: dict, sex: str, unit_system: str, include_hba1c: bool = True
) -> list[dict]:
    """Build structured rows comparing each input against its reference range."""
    mgdl = is_mgdl_unit(unit_system)
    rows = []
    for feat in ORDERED_RANGE_FEATURES:
        if feat == "HbA1c" and not include_hba1c:
            continue
        if feat not in si_inputs:
            continue
        cfg = REFERENCE_RANGES[feat]
        status = classify_value(feat, si_inputs[feat], sex=sex)
        normal_txt = cfg["normal_text_mgdl"] if mgdl else cfg["normal_text_si"]
        rows.append({
            "Marker": cfg["label"],
            "Your Value": format_display_value(feat, si_inputs[feat], unit_system),
            "Healthy Range": normal_txt,
            "Status": status,
            "Source": cfg["source"],
        })
    return rows


def build_range_comparison_df(
    si_inputs: dict, sex: str, unit_system: str, include_hba1c: bool = True
) -> pd.DataFrame:
    """Return comparison rows as a DataFrame."""
    return pd.DataFrame(build_range_comparison_rows(si_inputs, sex, unit_system, include_hba1c))
