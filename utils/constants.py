"""Shared constants, unit conversions, sample patients, label resolution, and validation."""
from __future__ import annotations

import numpy as np

# Exact feature order used during model training — do not alter.
MODEL_COLUMNS = [
    "AGE", "Urea", "Cr", "HbA1c", "Chol", "TG",
    "HDL", "LDL", "VLDL", "BMI", "Gender_M",
]
SCREENING_COLUMNS = [c for c in MODEL_COLUMNS if c != "HbA1c"]

# Default input values in native SI units (Urea/lipids in mmol/L, Cr in µmol/L, HbA1c in %)
SI_DEFAULTS = {
    "AGE": 50,
    "BMI": 26.5,
    "HbA1c": 5.6,
    "Chol": 4.8,
    "TG": 1.8,
    "Urea": 4.6,
    "Cr": 60.0,
    "HDL": 1.1,
    "LDL": 2.5,
    "VLDL": 1.0,
    "Gender_M": 1,
}

# Verified real rows from data/cleaned_diabetes_data.csv where BOTH
# final_model.pkl and screening_model.pkl predict the expected class.
SAMPLE_PATIENTS = {
    "healthy": {
        "label_key": "sample_healthy",
        "source_note": "Dataset row (Non-Diabetic); Full model: 100.0%, Screening model: 86.5%",
        "values": {
            "AGE": 48, "Urea": 4.7, "Cr": 47.0, "HbA1c": 4.0,
            "Chol": 2.9, "TG": 0.8, "HDL": 0.9, "LDL": 1.6,
            "VLDL": 0.4, "BMI": 24.0, "Gender_M": 1,
        },
    },
    "prediabetic": {
        "label_key": "sample_prediabetic",
        "source_note": "Dataset row (Pre-Diabetic); Full model: 99.8%, Screening model: 76.3%",
        "values": {
            "AGE": 50, "Urea": 4.3, "Cr": 59.0, "HbA1c": 6.1,
            "Chol": 4.0, "TG": 2.4, "HDL": 1.0, "LDL": 1.8,
            "VLDL": 0.7, "BMI": 24.0, "Gender_M": 1,
        },
    },
    "diabetic": {
        "label_key": "sample_diabetic",
        "source_note": "Dataset row (Diabetic); Full model: 100.0%, Screening model: 100.0%",
        "values": {
            "AGE": 57, "Urea": 4.1, "Cr": 70.0, "HbA1c": 9.3,
            "Chol": 5.3, "TG": 3.3, "HDL": 1.0, "LDL": 1.4,
            "VLDL": 1.3, "BMI": 29.0, "Gender_M": 0,
        },
    },
}

# Unit conversion factors: mg/dL -> SI (mmol/L or µmol/L)
MGDL_TO_MMOLL_CHOL = 1.0 / 38.67
MGDL_TO_MMOLL_TG = 1.0 / 88.57
MGDL_TO_MMOLL_UREA = 1.0 / 6.006
MGDL_TO_UMOLL_CR = 88.4

CODE_TO_FULL_NAME = {
    "N": "Non-Diabetic",
    "P": "Pre-Diabetic",
    "Y": "Diabetic",
}

CLASS_STYLE = {
    "Non-Diabetic": {
        "badge": "LOW RISK",
        "accent": "#0F766E",
        "bg_light": "rgba(15, 118, 110, 0.10)",
        "border": "rgba(15, 118, 110, 0.45)",
        "guidance": "Metrics align with the Non-Diabetic group in the reference cohort. Maintain routine checkups and healthy habits.",
    },
    "Pre-Diabetic": {
        "badge": "MODERATE RISK",
        "accent": "#D97706",
        "bg_light": "rgba(217, 119, 6, 0.12)",
        "border": "rgba(217, 119, 6, 0.50)",
        "guidance": "Metrics suggest borderline / Pre-Diabetic patterns. Discuss confirmatory fasting glucose or HbA1c testing and lifestyle adjustments with a clinician.",
    },
    "Diabetic": {
        "badge": "HIGH RISK",
        "accent": "#DC2626",
        "bg_light": "rgba(220, 38, 38, 0.11)",
        "border": "rgba(220, 38, 38, 0.50)",
        "guidance": "Metrics align strongly with the Diabetic group. Please arrange a prompt medical evaluation for confirmatory laboratory testing.",
    },
}

# General, safe lifestyle tips (no medication, no dosage, no diagnosis claims).
LIFESTYLE_TIPS = {
    "Non-Diabetic": [
        "Diet: Emphasize whole grains, vegetables, legumes, lean proteins, and limit sugary beverages.",
        "Activity: Aim for at least 150 minutes per week of moderate aerobic activity (e.g., brisk walking) plus light strength work.",
        "Sleep: Maintain a regular schedule of 7–9 hours of restful sleep per night.",
        "Follow-up testing: Keep up routine preventive health checkups (lipids and blood glucose) as recommended for your age and risk factors.",
    ],
    "Pre-Diabetic": [
        "Diet: Reduce refined carbohydrates and added sugars; pair carbohydrates with fiber, protein, and healthy fats.",
        "Activity: Target 30 minutes of brisk movement most days (e.g., walking after meals) and avoid prolonged sitting.",
        "Sleep: Prioritize 7–9 hours of quality sleep and stress-management habits to support metabolic balance.",
        "Follow-up testing: Schedule repeat HbA1c or fasting plasma glucose testing to monitor trends over the next 3–12 months.",
    ],
    "Diabetic": [
        "Diet: Focus on portion-balanced meals rich in non-starchy vegetables, fiber, and lean protein; minimize sugary drinks and refined starches.",
        "Activity: Incorporate safe, regular physical activity suited to your fitness level (start gently if inactive).",
        "Sleep: Keep consistent sleep routines (7–9 hours) and monitor daily energy and hydration.",
        "Follow-up testing: Arrange a clinical appointment for confirmatory laboratory testing (HbA1c, fasting glucose, lipids, kidney markers).",
    ],
}

LIFESTYLE_FOOTER = "Consult a doctor for personal advice."

UNIT_OPTIONS = [
    "mmol/L & µmol/L (SI)",
    "mg/dL (US Conventional)",
]


def is_mgdl_unit(unit_system: str) -> bool:
    """Return True if unit_system represents US mg/dL units."""
    return str(unit_system).startswith("mg/dL")


def unit_label(feature: str, unit_system: str) -> str:
    """Return display unit string for a feature under the selected unit system."""
    mgdl = is_mgdl_unit(unit_system)
    mapping = {
        "AGE": "years",
        "BMI": "kg/m²",
        "HbA1c": "%",
        "Chol": "mg/dL" if mgdl else "mmol/L",
        "TG": "mg/dL" if mgdl else "mmol/L",
        "HDL": "mg/dL" if mgdl else "mmol/L",
        "LDL": "mg/dL" if mgdl else "mmol/L",
        "VLDL": "mg/dL" if mgdl else "mmol/L",
        "Urea": "mg/dL" if mgdl else "mmol/L",
        "Cr": "mg/dL" if mgdl else "µmol/L",
        "Gender_M": "0/1",
    }
    return mapping.get(feature, "")


def convert_to_si(values: dict, unit_system: str) -> dict:
    """Convert user lab inputs into native model SI units (mmol/L, µmol/L, %)."""
    si = dict(values)
    if is_mgdl_unit(unit_system):
        for col in ("Chol", "HDL", "LDL", "VLDL"):
            if col in si:
                si[col] = float(si[col]) * MGDL_TO_MMOLL_CHOL
        if "TG" in si:
            si["TG"] = float(si["TG"]) * MGDL_TO_MMOLL_TG
        if "Urea" in si:
            si["Urea"] = float(si["Urea"]) * MGDL_TO_MMOLL_UREA
        if "Cr" in si:
            si["Cr"] = float(si["Cr"]) * MGDL_TO_UMOLL_CR
    return si


def convert_from_si(values_si: dict, unit_system: str) -> dict:
    """Convert SI unit values into display units (mg/dL if selected, else unchanged)."""
    out = dict(values_si)
    if is_mgdl_unit(unit_system):
        for col in ("Chol", "HDL", "LDL", "VLDL"):
            if col in out:
                out[col] = float(out[col]) / MGDL_TO_MMOLL_CHOL
        if "TG" in out:
            out["TG"] = float(out["TG"]) / MGDL_TO_MMOLL_TG
        if "Urea" in out:
            out["Urea"] = float(out["Urea"]) / MGDL_TO_MMOLL_UREA
        if "Cr" in out:
            out["Cr"] = float(out["Cr"]) / MGDL_TO_UMOLL_CR
    return out


def resolve_class_names(model, label_encoder=None) -> list[str]:
    """Derive human-readable class names directly from model.classes_ and LabelEncoder."""
    raw_classes = list(model.classes_)
    if label_encoder is not None:
        try:
            decoded = label_encoder.inverse_transform(raw_classes)
            return [CODE_TO_FULL_NAME.get(str(c).strip(), str(c)) for c in decoded]
        except Exception:
            pass

    fallback_codes = ["N", "P", "Y"]
    resolved = []
    for cls_val in raw_classes:
        if isinstance(cls_val, (int, np.integer)) and 0 <= int(cls_val) < len(fallback_codes):
            resolved.append(CODE_TO_FULL_NAME[fallback_codes[int(cls_val)]])
        else:
            resolved.append(CODE_TO_FULL_NAME.get(str(cls_val).strip(), str(cls_val)))
    return resolved


def validate_inputs(si: dict, include_hba1c: bool = True) -> list[tuple[str, str]]:
    """Return clinical/range validation alerts for unusual or implausible SI inputs."""
    alerts: list[tuple[str, str]] = []

    if include_hba1c and "HbA1c" in si:
        hba1c = float(si["HbA1c"])
        if hba1c < 3.5 or hba1c > 15.0:
            alerts.append((
                "error",
                f"HbA1c ({hba1c:.1f}%) is outside the plausible physiological range (3.5%–15.0%). "
                "Verify NGSP/DCCT percentage (%) rather than mmol/mol.",
            ))
        elif hba1c >= 6.5:
            alerts.append((
                "info",
                f"HbA1c check: {hba1c:.1f}% meets or exceeds the standard ≥6.5% diabetic threshold.",
            ))
        elif 5.7 <= hba1c < 6.5:
            alerts.append((
                "info",
                f"HbA1c check: {hba1c:.1f}% falls in the 5.7%–6.4% pre-diabetic range.",
            ))

    age = float(si.get("AGE", 50))
    if age < 20 or age > 79:
        alerts.append((
            "warning",
            f"Age ({age:.0f} yrs) is outside the training dataset range (20–79 years); interpret cautiously.",
        ))

    bmi = float(si.get("BMI", 25))
    if bmi < 15.0 or bmi > 50.0:
        alerts.append((
            "warning",
            f"BMI ({bmi:.1f} kg/m²) is outside the typical adult training range (19.0–47.8 kg/m²).",
        ))

    chol = float(si.get("Chol", 0))
    hdl = float(si.get("HDL", 0))
    ldl = float(si.get("LDL", 0))
    if chol <= 0.0:
        alerts.append((
            "warning",
            "Total Cholesterol is 0.0 mmol/L, which is physiologically implausible unless missing.",
        ))
    elif (hdl + ldl) > chol * 1.15:
        alerts.append((
            "warning",
            f"HDL ({hdl:.2f}) + LDL ({ldl:.2f}) exceeds Total Cholesterol ({chol:.2f} mmol/L). "
            "Please verify lipid units and entries.",
        ))

    cr = float(si.get("Cr", 0))
    urea = float(si.get("Urea", 0))
    if cr <= 0.0:
        alerts.append(("warning", "Creatinine (Cr) is 0 µmol/L, which is implausible."))
    elif cr > 350.0 or urea > 20.0:
        alerts.append((
            "warning",
            f"Renal markers are markedly elevated (Cr {cr:.0f} µmol/L, Urea {urea:.1f} mmol/L), "
            "above the 99th percentile of the training cohort.",
        ))

    return alerts
