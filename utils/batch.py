"""Batch CSV template generation and safe validation utilities."""
from __future__ import annotations

import pandas as pd

from utils.constants import (
    MODEL_COLUMNS,
    SAMPLE_PATIENTS,
    convert_from_si,
    convert_to_si,
    is_mgdl_unit,
    validate_inputs,
)

MAX_BATCH_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_BATCH_ROWS = 5000


def build_template_csv(unit_system: str, include_hba1c: bool = True) -> bytes:
    """Return a downloadable CSV template populated with the 3 sample patients."""
    cols = MODEL_COLUMNS if include_hba1c else [c for c in MODEL_COLUMNS if c != "HbA1c"]
    rows = []
    for key in ("healthy", "prediabetic", "diabetic"):
        vals = convert_from_si(SAMPLE_PATIENTS[key]["values"], unit_system)
        row = {}
        for c in cols:
            if c in ("AGE", "Gender_M"):
                row[c] = int(vals[c])
            elif c == "Cr" and not is_mgdl_unit(unit_system):
                row[c] = round(float(vals[c]), 0)
            else:
                row[c] = round(float(vals[c]), 2)
        rows.append(row)
    return pd.DataFrame(rows)[cols].to_csv(index=False).encode("utf-8")


def validate_and_prepare_batch(
    df: pd.DataFrame, required_cols: list[str], unit_system: str
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Validate uploaded CSV DataFrame and convert lab values to model SI units.

    Returns (si_df_or_None, errors, warnings).
    """
    errors: list[str] = []
    warnings_list: list[str] = []

    if df is None or df.empty:
        errors.append("The uploaded CSV contains no data rows.")
        return None, errors, warnings_list

    if len(df) > MAX_BATCH_ROWS:
        errors.append(
            f"The uploaded CSV has {len(df)} rows, exceeding the limit of {MAX_BATCH_ROWS} rows."
        )
        return None, errors, warnings_list

    # Strip accidental whitespace from headers
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    missing_cols = [c for c in required_cols if c not in cleaned.columns]
    if missing_cols:
        errors.append(
            "Missing required column(s): " + ", ".join(f"`{c}`" for c in missing_cols)
            + ". Download the template CSV for the exact column format."
        )
        return None, errors, warnings_list

    work = cleaned[required_cols].copy()
    non_numeric_issues = []
    missing_value_issues = []

    for col in required_cols:
        orig_nulls = int(work[col].isna().sum())
        coerced = pd.to_numeric(work[col], errors="coerce")
        new_nulls = int(coerced.isna().sum()) - orig_nulls
        if new_nulls > 0:
            non_numeric_issues.append(f"{col} ({new_nulls} non-numeric)")
        if orig_nulls > 0:
            missing_value_issues.append(f"{col} ({orig_nulls} missing)")
        work[col] = coerced

    if non_numeric_issues:
        errors.append("Non-numeric values found in: " + ", ".join(non_numeric_issues) + ".")
    if missing_value_issues:
        errors.append("Missing/empty values found in: " + ", ".join(missing_value_issues) + ".")
    if errors:
        return None, errors, warnings_list

    # Convert to SI row-by-row for validation consistency
    si_rows = []
    include_hba1c = "HbA1c" in required_cols
    flagged_rows = 0
    for idx, row in work.iterrows():
        si_row = convert_to_si(row.to_dict(), unit_system)
        si_rows.append(si_row)
        alerts = validate_inputs(si_row, include_hba1c=include_hba1c)
        if any(lvl in ("error", "warning") for lvl, _ in alerts):
            flagged_rows += 1

    if flagged_rows > 0:
        warnings_list.append(
            f"{flagged_rows} of {len(work)} row(s) contain unusual or out-of-range values "
            "(predictions will still be generated; review those rows carefully)."
        )

    si_df = pd.DataFrame(si_rows)[required_cols]
    return si_df, errors, warnings_list
