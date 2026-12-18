from datetime import datetime
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.batch import MAX_BATCH_FILE_BYTES, build_template_csv, validate_and_prepare_batch
from utils.charts import create_probability_bar, create_risk_gauge
from utils.constants import (
    CLASS_STYLE,
    LIFESTYLE_FOOTER,
    LIFESTYLE_TIPS,
    MGDL_TO_MMOLL_CHOL,
    MGDL_TO_MMOLL_TG,
    MGDL_TO_MMOLL_UREA,
    MGDL_TO_UMOLL_CR,
    MODEL_COLUMNS,
    SAMPLE_PATIENTS,
    SCREENING_COLUMNS,
    SI_DEFAULTS,
    UNIT_OPTIONS,
    convert_from_si,
    convert_to_si,
    is_mgdl_unit,
    resolve_class_names,
    validate_inputs,
)
from utils.explain import (
    compute_explanation,
    create_contribution_bar_figure,
    create_shap_waterfall_figure,
    top_features_sentence,
)
from utils.i18n import LANGUAGES, t
from utils.ranges import build_range_comparison_df
from utils.report import build_pdf_report

st.set_page_config(
    page_title="Diabetes Risk Screening App",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Inject responsive light/dark-safe medical theme styling."""
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 10% 10%, rgba(13, 148, 136, 0.11), transparent 42%),
                radial-gradient(circle at 90% 15%, rgba(14, 165, 233, 0.10), transparent 40%),
                linear-gradient(160deg, var(--background-color, #F4F8FB) 0%, rgba(224, 242, 254, 0.35) 100%);
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.22);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 920px;
        }
        .med-hero {
            background: linear-gradient(135deg, rgba(15, 118, 110, 0.95) 0%, rgba(14, 116, 144, 0.95) 100%);
            color: #FFFFFF;
            padding: 1.55rem 1.8rem;
            border-radius: 18px;
            box-shadow: 0 12px 28px rgba(15, 118, 110, 0.18);
            margin-bottom: 1.15rem;
        }
        .med-hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }
        .med-hero h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.8rem;
            line-height: 1.2;
            font-weight: 700;
            color: #FFFFFF;
        }
        .med-hero p {
            margin: 0;
            font-size: 0.95rem;
            line-height: 1.5;
            color: rgba(255, 255, 255, 0.92);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--secondary-background-color, rgba(255, 255, 255, 0.88));
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        }
        .med-card {
            background: var(--secondary-background-color, rgba(255, 255, 255, 0.88));
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.9rem;
        }
        .med-section-title {
            font-size: 1.03rem;
            font-weight: 700;
            margin: 0 0 0.2rem 0;
        }
        .med-section-sub {
            font-size: 0.83rem;
            opacity: 0.78;
            margin-bottom: 0.65rem;
        }
        .med-result-card {
            border-radius: 18px;
            padding: 1.3rem 1.5rem;
            margin: 0.65rem 0 1.0rem 0;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        }
        .med-result-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.55rem;
        }
        .med-risk-pill {
            display: inline-block;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: #FFFFFF;
        }
        .med-result-class {
            font-size: 1.55rem;
            font-weight: 800;
            margin: 0.15rem 0;
        }
        .med-result-prob {
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1;
        }
        .med-result-prob-label {
            font-size: 0.75rem;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .status-badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .status-Normal {
            background: rgba(15, 118, 110, 0.14);
            color: #0F766E;
        }
        .status-Borderline {
            background: rgba(217, 119, 6, 0.16);
            color: #B45309;
        }
        .status-High {
            background: rgba(220, 38, 38, 0.15);
            color: #B91C1C;
        }
        .range-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
        }
        .range-table th, .range-table td {
            padding: 0.55rem 0.65rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
            text-align: left;
        }
        .range-table th {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            opacity: 0.78;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px !important;
            padding: 0.58rem 1.2rem !important;
            font-weight: 600 !important;
        }
        .med-footer {
            margin-top: 2rem;
            padding-top: 0.9rem;
            border-top: 1px solid rgba(148, 163, 184, 0.25);
            font-size: 0.82rem;
            opacity: 0.82;
            text-align: center;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.8rem;
                padding-right: 0.8rem;
                padding-top: 0.9rem;
            }
            .med-hero {
                padding: 1.15rem 1.1rem;
            }
            .med-hero h1 {
                font-size: 1.4rem;
            }
            .range-table {
                font-size: 0.8rem;
            }
            .range-table th, .range-table td {
                padding: 0.42rem 0.35rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts() -> dict:
    """Load saved models, scalers, and LabelEncoder once per server process."""
    artifacts = {"models": {}, "label_encoder": None}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        le_path = os.path.join("saved_models", "label_encoder.pkl")
        if os.path.exists(le_path):
            artifacts["label_encoder"] = joblib.load(le_path)

        specs = [
            (
                "full",
                "model_full",
                "saved_models/final_model.pkl",
                "saved_models/scaler.pkl",
                MODEL_COLUMNS,
            ),
            (
                "screening",
                "model_screening",
                "saved_models/screening_model.pkl",
                "saved_models/screening_scaler.pkl",
                SCREENING_COLUMNS,
            ),
        ]

        for key, label_key, model_path, scaler_path, cols in specs:
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                artifacts["models"][key] = {
                    "label_key": label_key,
                    "model": joblib.load(model_path),
                    "scaler": joblib.load(scaler_path),
                    "columns": cols,
                }

    return artifacts


def init_session_state() -> None:
    """Initialize persistent browser-session state (never written to disk)."""
    if "form_si" not in st.session_state:
        st.session_state["form_si"] = dict(SI_DEFAULTS)
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "sample_note" not in st.session_state:
        st.session_state["sample_note"] = ""
    if "whatif_nonce" not in st.session_state:
        st.session_state["whatif_nonce"] = 0


def run_single_prediction(bundle: dict, label_encoder, si_inputs: dict) -> dict:
    """Scale SI inputs, predict class and probabilities, and compute combined risk score."""
    cols = bundle["columns"]
    model = bundle["model"]
    scaler = bundle["scaler"]

    input_df = pd.DataFrame([si_inputs])[cols]
    scaled = scaler.transform(input_df)
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]

    class_names = resolve_class_names(model, label_encoder)
    pred_idx = list(model.classes_).index(pred)
    predicted_label = class_names[pred_idx]

    prob_map = {name: float(p) for name, p in zip(class_names, proba)}
    combined_risk_pct = (prob_map.get("Pre-Diabetic", 0.0) + prob_map.get("Diabetic", 0.0)) * 100.0

    return {
        "input_df": input_df,
        "scaled": scaled,
        "class_names": class_names,
        "probabilities": [float(p) for p in proba],
        "prob_map": prob_map,
        "pred_idx": pred_idx,
        "predicted_label": predicted_label,
        "combined_risk_pct": combined_risk_pct,
    }


def apply_sample_patient(sample_key: str) -> None:
    """Load a verified dataset sample patient into session state."""
    sample = SAMPLE_PATIENTS[sample_key]
    st.session_state["form_si"] = dict(sample["values"])
    st.session_state["sample_note"] = sample["source_note"]
    st.session_state["last_result"] = None
    st.session_state["whatif_nonce"] += 1


def render_range_table(si_inputs: dict, sex: str, unit_system: str, include_hba1c: bool) -> None:
    """Render color-coded HTML healthy-range comparison table."""
    df = build_range_comparison_df(si_inputs, sex=sex, unit_system=unit_system, include_hba1c=include_hba1c)
    rows_html = ""
    for _, row in df.iterrows():
        status = row["Status"]
        rows_html += (
            f"<tr>"
            f"<td><strong>{row['Marker']}</strong></td>"
            f"<td>{row['Your Value']}</td>"
            f"<td>{row['Healthy Range']}</td>"
            f"<td><span class='status-badge status-{status}'>{status}</span></td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="med-card" style="overflow-x:auto;">
            <table class="range-table">
                <thead>
                    <tr>
                        <th>Marker</th>
                        <th>Your Value</th>
                        <th>Healthy Reference</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Sources: ADA 2024 (HbA1c), WHO (BMI), NCEP ATP III / AHA (Chol, TG, HDL by sex, LDL), "
        "Mayo Clinic / NHS (Cr by sex), MedlinePlus (VLDL*), NHS (Urea*). *Lab-specific cutoffs vary."
    )


def render_what_if_simulator(
    *,
    last_result: dict,
    active_bundle: dict,
    label_encoder,
    unit_system: str,
    include_hba1c: bool,
    lang: str,
) -> None:
    """Render interactive What-If simulator sliders with live probability deltas."""
    with st.expander(f"🎛️ {t('section_whatif', lang)}", expanded=False):
        st.caption(t("whatif_note", lang))
        base_si = last_result["si_inputs"]
        mgdl = is_mgdl_unit(unit_system)
        base_disp = convert_from_si(base_si, unit_system)
        nonce = st.session_state["whatif_nonce"]

        if st.button(t("btn_reset", lang), key=f"reset_whatif_{nonce}"):
            st.session_state["whatif_nonce"] += 1
            st.rerun()

        c1, c2 = st.columns(2)
        with c1:
            sim_bmi = st.slider(
                "BMI (kg/m²)",
                min_value=15.0,
                max_value=50.0,
                value=float(np.clip(base_disp["BMI"], 15.0, 50.0)),
                step=0.5,
                key=f"wi_bmi_{nonce}",
            )
            if include_hba1c:
                sim_hba1c = st.slider(
                    "HbA1c (%)",
                    min_value=3.5,
                    max_value=15.0,
                    value=float(np.clip(base_disp["HbA1c"], 3.5, 15.0)),
                    step=0.1,
                    key=f"wi_hba1c_{nonce}",
                )
            else:
                sim_hba1c = float(base_si["HbA1c"])

            if mgdl:
                sim_chol = st.slider(
                    "Chol (mg/dL)", 80.0, 450.0,
                    float(np.clip(round(base_disp["Chol"], 0), 80.0, 450.0)), 5.0,
                    key=f"wi_chol_{nonce}",
                )
            else:
                sim_chol = st.slider(
                    "Chol (mmol/L)", 2.0, 12.0,
                    float(np.clip(round(base_disp["Chol"], 1), 2.0, 12.0)), 0.1,
                    key=f"wi_chol_{nonce}",
                )

        with c2:
            if mgdl:
                sim_tg = st.slider(
                    "TG (mg/dL)", 30.0, 800.0,
                    float(np.clip(round(base_disp["TG"], 0), 30.0, 800.0)), 5.0,
                    key=f"wi_tg_{nonce}",
                )
                sim_hdl = st.slider(
                    "HDL (mg/dL)", 15.0, 150.0,
                    float(np.clip(round(base_disp["HDL"], 0), 15.0, 150.0)), 1.0,
                    key=f"wi_hdl_{nonce}",
                )
                sim_ldl = st.slider(
                    "LDL (mg/dL)", 20.0, 300.0,
                    float(np.clip(round(base_disp["LDL"], 0), 20.0, 300.0)), 5.0,
                    key=f"wi_ldl_{nonce}",
                )
            else:
                sim_tg = st.slider(
                    "TG (mmol/L)", 0.3, 9.0,
                    float(np.clip(round(base_disp["TG"], 1), 0.3, 9.0)), 0.1,
                    key=f"wi_tg_{nonce}",
                )
                sim_hdl = st.slider(
                    "HDL (mmol/L)", 0.3, 4.0,
                    float(np.clip(round(base_disp["HDL"], 1), 0.3, 4.0)), 0.1,
                    key=f"wi_hdl_{nonce}",
                )
                sim_ldl = st.slider(
                    "LDL (mmol/L)", 0.5, 8.0,
                    float(np.clip(round(base_disp["LDL"], 1), 0.5, 8.0)), 0.1,
                    key=f"wi_ldl_{nonce}",
                )

        sim_raw = dict(base_disp)
        sim_raw.update({
            "BMI": sim_bmi,
            "HbA1c": sim_hba1c,
            "Chol": sim_chol,
            "TG": sim_tg,
            "HDL": sim_hdl,
            "LDL": sim_ldl,
        })
        sim_si = convert_to_si(sim_raw, unit_system)
        sim_out = run_single_prediction(active_bundle, label_encoder, sim_si)

        st.markdown(f"**Simulated result:** `{sim_out['predicted_label']}`")
        cols = st.columns(len(sim_out["class_names"]))
        for col, name, new_p in zip(cols, sim_out["class_names"], sim_out["probabilities"]):
            old_p = last_result["prob_map"].get(name, 0.0)
            delta_pp = (new_p - old_p) * 100.0
            col.metric(label=name, value=f"{new_p * 100:.1f}%", delta=f"{delta_pp:+.1f} pp")


def render_predict_tab(
    *,
    active_bundle: dict,
    selected_model_key: str,
    model_label: str,
    label_encoder,
    lang: str,
) -> None:
    """Render the single-patient Predict tab."""
    include_hba1c = "HbA1c" in active_bundle["columns"]

    unit_system = st.radio(
        t("unit_system", lang),
        options=UNIT_OPTIONS,
        horizontal=True,
    )
    mgdl = is_mgdl_unit(unit_system)

    # Sample patient quick-fill buttons
    st.markdown(f"**{t('sample_heading', lang)}**")
    s1, s2, s3 = st.columns(3)
    with s1:
        if st.button(f"🟢 {t('sample_healthy', lang)}", width="stretch"):
            apply_sample_patient("healthy")
            st.rerun()
    with s2:
        if st.button(f"🟠 {t('sample_prediabetic', lang)}", width="stretch"):
            apply_sample_patient("prediabetic")
            st.rerun()
    with s3:
        if st.button(f"🔴 {t('sample_diabetic', lang)}", width="stretch"):
            apply_sample_patient("diabetic")
            st.rerun()
    if st.session_state["sample_note"]:
        st.caption(f"Loaded sample — {st.session_state['sample_note']}")

    # Display defaults derived from canonical SI session state
    disp_defaults = convert_from_si(st.session_state["form_si"], unit_system)
    default_sex_idx = 0 if int(st.session_state["form_si"].get("Gender_M", 1)) == 1 else 1

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.markdown(
                f"<div class='med-section-title'>{t('biometric_title', lang)}</div>"
                f"<div class='med-section-sub'>{t('biometric_sub', lang)}</div>",
                unsafe_allow_html=True,
            )
            age = st.number_input(
                t("age_label", lang),
                min_value=1, max_value=120,
                value=int(np.clip(st.session_state["form_si"]["AGE"], 1, 120)),
                step=1,
            )
            bmi = st.number_input(
                t("bmi_label", lang),
                min_value=10.0, max_value=65.0,
                value=float(np.clip(round(disp_defaults["BMI"], 1), 10.0, 65.0)),
                step=0.1, format="%.1f",
            )
            sex_choice = st.selectbox(
                t("sex_label", lang),
                options=["Male", "Female"],
                index=default_sex_idx,
                format_func=lambda s: t("male", lang) if s == "Male" else t("female", lang),
            )

    with col2:
        with st.container(border=True):
            st.markdown(
                f"<div class='med-section-title'>{t('labs_title', lang)}</div>"
                f"<div class='med-section-sub'>{t('labs_sub', lang)}</div>",
                unsafe_allow_html=True,
            )
            if include_hba1c:
                hba1c = st.number_input(
                    "HbA1c (%)",
                    min_value=1.0, max_value=20.0,
                    value=float(np.clip(round(disp_defaults["HbA1c"], 1), 1.0, 20.0)),
                    step=0.1, format="%.1f",
                    help="NGSP/DCCT percentage (%). Normal < 5.7%, Pre-Diabetic 5.7%–6.4%, Diabetic ≥ 6.5%.",
                )
            else:
                hba1c = float(st.session_state["form_si"]["HbA1c"])
                st.info(t("hba1c_hidden", lang))

            if mgdl:
                chol = st.number_input(
                    "Total Cholesterol (mg/dL)", min_value=0.0, max_value=600.0,
                    value=float(np.clip(round(disp_defaults["Chol"], 0), 0.0, 600.0)),
                    step=5.0, format="%.0f",
                )
                tg = st.number_input(
                    "Triglycerides — TG (mg/dL)", min_value=0.0, max_value=1400.0,
                    value=float(np.clip(round(disp_defaults["TG"], 0), 0.0, 1400.0)),
                    step=5.0, format="%.0f",
                )
            else:
                chol = st.number_input(
                    "Total Cholesterol (mmol/L)", min_value=0.0, max_value=15.0,
                    value=float(np.clip(round(disp_defaults["Chol"], 1), 0.0, 15.0)),
                    step=0.1, format="%.1f",
                )
                tg = st.number_input(
                    "Triglycerides — TG (mmol/L)", min_value=0.0, max_value=15.0,
                    value=float(np.clip(round(disp_defaults["TG"], 1), 0.0, 15.0)),
                    step=0.1, format="%.1f",
                )

    with st.expander(t("adv_title", lang), expanded=not include_hba1c):
        st.caption(t("adv_caption", lang))
        c3, c4, c5 = st.columns(3)
        if mgdl:
            with c3:
                urea = st.number_input(
                    "Urea (mg/dL)", min_value=0.0, max_value=250.0,
                    value=float(np.clip(round(disp_defaults["Urea"], 1), 0.0, 250.0)),
                    step=1.0, format="%.1f",
                    help="Blood urea in mg/dL (not BUN). Multiply BUN × 2.14 first if needed.",
                )
                hdl = st.number_input(
                    "HDL (mg/dL)", min_value=0.0, max_value=400.0,
                    value=float(np.clip(round(disp_defaults["HDL"], 0), 0.0, 400.0)),
                    step=1.0, format="%.0f",
                )
            with c4:
                cr = st.number_input(
                    "Creatinine — Cr (mg/dL)", min_value=0.0, max_value=12.0,
                    value=float(np.clip(round(disp_defaults["Cr"], 2), 0.0, 12.0)),
                    step=0.05, format="%.2f",
                )
                ldl = st.number_input(
                    "LDL (mg/dL)", min_value=0.0, max_value=400.0,
                    value=float(np.clip(round(disp_defaults["LDL"], 0), 0.0, 400.0)),
                    step=1.0, format="%.0f",
                )
            with c5:
                vldl = st.number_input(
                    "VLDL (mg/dL)", min_value=0.0, max_value=1500.0,
                    value=float(np.clip(round(disp_defaults["VLDL"], 0), 0.0, 1500.0)),
                    step=1.0, format="%.0f",
                )
        else:
            with c3:
                urea = st.number_input(
                    "Urea (mmol/L)", min_value=0.0, max_value=40.0,
                    value=float(np.clip(round(disp_defaults["Urea"], 1), 0.0, 40.0)),
                    step=0.1, format="%.1f",
                )
                hdl = st.number_input(
                    "HDL (mmol/L)", min_value=0.0, max_value=10.0,
                    value=float(np.clip(round(disp_defaults["HDL"], 1), 0.0, 10.0)),
                    step=0.1, format="%.1f",
                )
            with c4:
                cr = st.number_input(
                    "Creatinine — Cr (µmol/L)", min_value=0.0, max_value=900.0,
                    value=float(np.clip(round(disp_defaults["Cr"], 0), 0.0, 900.0)),
                    step=1.0, format="%.0f",
                )
                ldl = st.number_input(
                    "LDL (mmol/L)", min_value=0.0, max_value=10.0,
                    value=float(np.clip(round(disp_defaults["LDL"], 1), 0.0, 10.0)),
                    step=0.1, format="%.1f",
                )
            with c5:
                vldl = st.number_input(
                    "VLDL (mmol/L)", min_value=0.0, max_value=40.0,
                    value=float(np.clip(round(disp_defaults["VLDL"], 1), 0.0, 40.0)),
                    step=0.1, format="%.1f",
                )

    raw_inputs = {
        "AGE": age,
        "Urea": urea,
        "Cr": cr,
        "HbA1c": hba1c,
        "Chol": chol,
        "TG": tg,
        "HDL": hdl,
        "LDL": ldl,
        "VLDL": vldl,
        "BMI": bmi,
        "Gender_M": 1 if sex_choice == "Male" else 0,
    }
    si_current = convert_to_si(raw_inputs, unit_system)
    st.session_state["form_si"] = dict(si_current)

    if st.button(t("btn_analyze", lang), type="primary", width="stretch"):
        out = run_single_prediction(active_bundle, label_encoder, si_current)
        result_record = {
            **out,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "si_inputs": dict(si_current),
            "sex": sex_choice,
            "unit_system": unit_system,
            "model_key": selected_model_key,
            "model_label": model_label,
            "include_hba1c": include_hba1c,
        }
        st.session_state["last_result"] = result_record
        st.session_state["whatif_nonce"] += 1

        # Append to session-only prediction history
        hist_row = {
            "Timestamp": result_record["timestamp"],
            "Model": model_label,
            "Result": out["predicted_label"],
            "Risk (%)": round(out["combined_risk_pct"], 1),
            "AGE": int(si_current["AGE"]),
            "Sex": sex_choice,
            "BMI": round(si_current["BMI"], 1),
            "HbA1c (%)": round(si_current["HbA1c"], 1) if include_hba1c else None,
            "Chol (mmol/L)": round(si_current["Chol"], 2),
            "TG (mmol/L)": round(si_current["TG"], 2),
            "HDL (mmol/L)": round(si_current["HDL"], 2),
            "LDL (mmol/L)": round(si_current["LDL"], 2),
            "VLDL (mmol/L)": round(si_current["VLDL"], 2),
            "Urea (mmol/L)": round(si_current["Urea"], 2),
            "Cr (µmol/L)": round(si_current["Cr"], 0),
        }
        for cls_name, p_val in zip(out["class_names"], out["probabilities"]):
            hist_row[f"P({cls_name}) %"] = round(p_val * 100.0, 1)
        st.session_state["history"].insert(0, hist_row)

    last_result = st.session_state["last_result"]
    if last_result is None or last_result["model_key"] != selected_model_key:
        return

    # Validation messages for the analyzed inputs
    for level, msg in validate_inputs(last_result["si_inputs"], include_hba1c=include_hba1c):
        if level == "error":
            st.error(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    predicted_label = last_result["predicted_label"]
    pred_pct = last_result["probabilities"][last_result["pred_idx"]] * 100.0
    style = CLASS_STYLE.get(predicted_label, CLASS_STYLE["Non-Diabetic"])

    # Color-coded Result Card (clean — no disclaimer/important notice banner on page)
    st.markdown(
        f"""
        <div class="med-result-card" style="background:{style['bg_light']}; border:1.5px solid {style['border']};">
            <div class="med-result-top">
                <div>
                    <span class="med-risk-pill" style="background:{style['accent']};">{style['badge']}</span>
                    <div class="med-result-class" style="color:{style['accent']};">{predicted_label}</div>
                </div>
                <div style="text-align:right;">
                    <div class="med-result-prob" style="color:{style['accent']};">{pred_pct:.1f}%</div>
                    <div class="med-result-prob-label">{t('section_probs', lang)}</div>
                </div>
            </div>
            <p style="margin:0; font-size:0.94rem; line-height:1.45;">{style['guidance']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # PDF Report Download
    pdf_bytes = build_pdf_report(
        si_inputs=last_result["si_inputs"],
        sex=last_result["sex"],
        unit_system=unit_system,
        model_label=model_label,
        predicted_label=predicted_label,
        class_names=last_result["class_names"],
        probabilities=last_result["probabilities"],
        risk_score_pct=last_result["combined_risk_pct"],
        include_hba1c=include_hba1c,
        ui_lang=lang,
    )
    st.download_button(
        label=f"📄 {t('btn_download_pdf', lang)}",
        data=pdf_bytes,
        file_name=f"diabetes_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        width="stretch",
    )
    if lang != "en":
        st.caption(t("pdf_lang_fallback_note", lang))

    # Risk Gauge + Predicted Probabilities side-by-side
    g_col, p_col = st.columns(2, gap="medium")
    with g_col:
        st.markdown(f"### ⏱️ {t('section_gauge', lang)}")
        st.plotly_chart(
            create_risk_gauge(last_result["combined_risk_pct"], predicted_label),
            width="stretch",
        )
        st.caption(
            "Gauge represents combined predicted probability of **Pre-Diabetic + Diabetic** (0–100%). "
            "Green <30% • Amber 30–65% • Red >65%."
        )
    with p_col:
        st.markdown(f"### 📊 {t('section_probs', lang)}")
        st.plotly_chart(
            create_probability_bar(last_result["class_names"], last_result["probabilities"]),
            width="stretch",
        )
        st.caption(t("probs_note", lang))

    # Healthy-range comparison
    st.markdown(f"### 📋 {t('section_ranges', lang)}")
    render_range_table(
        last_result["si_inputs"], sex=last_result["sex"],
        unit_system=unit_system, include_hba1c=include_hba1c,
    )

    # Lifestyle tips
    st.markdown(f"### 🌿 {t('section_tips', lang)}")
    tips = LIFESTYLE_TIPS.get(predicted_label, [])
    tips_html = "".join(f"<li style='margin-bottom:0.35rem;'>{tip}</li>" for tip in tips)
    st.markdown(
        f"<div class='med-card'><ul style='margin:0 0 0.5rem 1.1rem; padding:0;'>{tips_html}</ul>"
        f"<strong>{LIFESTYLE_FOOTER}</strong></div>",
        unsafe_allow_html=True,
    )

    # SHAP Explainability
    st.markdown(f"### 🔍 {t('section_shap', lang)}")
    display_map = convert_from_si(last_result["si_inputs"], unit_system)
    exp = compute_explanation(
        model_key=selected_model_key,
        model=active_bundle["model"],
        scaled_row=last_result["scaled"],
        feature_names=active_bundle["columns"],
        class_idx=last_result["pred_idx"],
        display_values=display_map,
    )
    st.markdown(
        top_features_sentence(
            active_bundle["columns"], exp["contributions"], predicted_label, top_n=3
        )
    )
    if exp["shap_explanation"] is not None:
        try:
            fig = create_shap_waterfall_figure(exp["shap_explanation"], predicted_label)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        except Exception:
            fig = create_contribution_bar_figure(
                active_bundle["columns"], exp["contributions"], predicted_label, exp["method"]
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    else:
        fig = create_contribution_bar_figure(
            active_bundle["columns"], exp["contributions"], predicted_label, exp["method"]
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    st.caption(
        f"Method: {exp['method']} • Baseline cohort probability for {predicted_label}: "
        f"{exp['base_value'] * 100:.1f}%."
    )

    # What-If Simulator
    render_what_if_simulator(
        last_result=last_result,
        active_bundle=active_bundle,
        label_encoder=label_encoder,
        unit_system=unit_system,
        include_hba1c=include_hba1c,
        lang=lang,
    )


def render_batch_tab(active_bundle: dict, label_encoder, lang: str) -> None:
    """Render the Batch CSV prediction tab."""
    st.markdown(f"### 📂 {t('batch_title', lang)}")
    st.write(t("batch_desc", lang))

    include_hba1c = "HbA1c" in active_bundle["columns"]
    batch_unit = st.radio(
        f"{t('unit_system', lang)} (CSV)",
        options=UNIT_OPTIONS,
        horizontal=True,
        key="batch_unit_radio",
    )
    st.caption("Required columns: " + ", ".join(f"`{c}`" for c in active_bundle["columns"]))

    st.download_button(
        label=f"⬇️ {t('batch_template', lang)}",
        data=build_template_csv(batch_unit, include_hba1c=include_hba1c),
        file_name="diabetes_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(t("batch_upload", lang), type=["csv"])
    if uploaded is None:
        return

    if uploaded.size > MAX_BATCH_FILE_BYTES:
        st.error(
            f"File is too large ({uploaded.size / (1024 * 1024):.2f} MB). "
            f"Maximum allowed size is {MAX_BATCH_FILE_BYTES / (1024 * 1024):.0f} MB."
        )
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty. Please add a header row and patient data.")
        return
    except Exception:
        st.error("Could not read the uploaded file as a valid UTF-8 CSV.")
        return

    si_df, errors, warns = validate_and_prepare_batch(raw_df, active_bundle["columns"], batch_unit)
    for err in errors:
        st.error(err)
    for w in warns:
        st.warning(w)
    if si_df is None:
        return

    model = active_bundle["model"]
    scaler = active_bundle["scaler"]
    scaled = scaler.transform(si_df)
    preds = model.predict(scaled)
    probas = model.predict_proba(scaled)
    class_names = resolve_class_names(model, label_encoder)
    cls_index = {c: i for i, c in enumerate(model.classes_)}

    results_df = raw_df.copy().reset_index(drop=True)
    results_df["Predicted_Class"] = [class_names[cls_index[p]] for p in preds]
    for i, name in enumerate(class_names):
        results_df[f"P({name})_%"] = np.round(probas[:, i] * 100.0, 1)
    pre_idx = class_names.index("Pre-Diabetic") if "Pre-Diabetic" in class_names else None
    dia_idx = class_names.index("Diabetic") if "Diabetic" in class_names else None
    risk_vec = np.zeros(len(si_df))
    if pre_idx is not None:
        risk_vec += probas[:, pre_idx]
    if dia_idx is not None:
        risk_vec += probas[:, dia_idx]
    results_df["Combined_Risk_%"] = np.round(risk_vec * 100.0, 1)

    st.success(f"Screened {len(results_df)} patient record(s).")
    st.dataframe(results_df, width="stretch", hide_index=True)
    st.caption(t("probs_note", lang))

    st.download_button(
        label=f"⬇️ {t('batch_download', lang)}",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name=f"diabetes_batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        width="stretch",
    )


def render_history_tab(lang: str) -> None:
    """Render session-only prediction history tab."""
    st.markdown(f"### 🕒 {t('history_title', lang)}")
    st.caption(t("history_privacy", lang))

    history = st.session_state["history"]
    if not history:
        st.info(t("history_empty", lang))
        return

    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label=f"⬇️ {t('history_download', lang)}",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name=f"diabetes_session_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        if st.button(f"🗑️ {t('history_clear', lang)}", width="stretch"):
            st.session_state["history"] = []
            st.rerun()


def main() -> None:
    inject_custom_css()
    init_session_state()
    artifacts = load_artifacts()

    if "full" not in artifacts["models"]:
        st.error(
            "Required model files (`saved_models/final_model.pkl` and `saved_models/scaler.pkl`) "
            "were not found."
        )
        st.stop()

    with st.sidebar:
        lang = st.selectbox(
            f"🌐 {t('sidebar_lang', 'en')}",
            options=list(LANGUAGES.keys()),
            format_func=lambda k: LANGUAGES[k],
            index=0,
        )

        st.markdown(f"## 🩺 {t('sidebar_about', lang)}")
        st.markdown(t("sidebar_desc", lang))
        st.markdown(
            "**Dataset:** [Dataset of Diabetes (Mendeley Data)]"
            "(https://data.mendeley.com/datasets/wj9rwkp9c2/1) — 1,000 anonymized records "
            "(826 unique after deduplication)."
        )

        st.markdown(f"### {t('sidebar_how_to', lang)}")
        st.markdown(t("sidebar_steps", lang))

        st.markdown("---")
        st.markdown(f"### {t('sidebar_model', lang)}")
        available_keys = list(artifacts["models"].keys())
        selected_model_key = st.selectbox(
            t("sidebar_model", lang),
            options=available_keys,
            format_func=lambda k: t(artifacts["models"][k]["label_key"], lang),
            index=0,
            label_visibility="collapsed",
        )
        active_bundle = artifacts["models"][selected_model_key]
        model_label = t(active_bundle["label_key"], "en")

        if selected_model_key == "screening":
            st.warning(t("model_screening_note", lang))

        with st.expander("Unit conversion reference"):
            st.markdown(
                "- **HbA1c**: `%` (NGSP/DCCT)\n"
                "- **Chol, HDL, LDL, VLDL**: `mg/dL ÷ 38.67 = mmol/L`\n"
                "- **TG**: `mg/dL ÷ 88.57 = mmol/L`\n"
                "- **Urea**: `mg/dL ÷ 6.006 = mmol/L` *(if BUN, × 2.14 first)*\n"
                "- **Cr**: `mg/dL × 88.4 = µmol/L`"
            )

    # Hero Section
    st.markdown(
        f"""
        <div class="med-hero">
            <div class="med-hero-badge">{t('hero_badge', lang)}</div>
            <h1>{t('hero_title', lang)}</h1>
            <p>{t('hero_subtitle', lang)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_batch, tab_history = st.tabs([
        f"🩺 {t('tab_predict', lang)}",
        f"📂 {t('tab_batch', lang)}",
        f"🕒 {t('tab_history', lang)}",
    ])

    with tab_predict:
        render_predict_tab(
            active_bundle=active_bundle,
            selected_model_key=selected_model_key,
            model_label=model_label,
            label_encoder=artifacts["label_encoder"],
            lang=lang,
        )

    with tab_batch:
        render_batch_tab(active_bundle, artifacts["label_encoder"], lang)

    with tab_history:
        render_history_tab(lang)

    st.markdown(
        """
        <div class="med-footer">
            Built with Streamlit, Plotly, SHAP & scikit-learn • Reference dataset:
            <a href="https://data.mendeley.com/datasets/wj9rwkp9c2/1" target="_blank">Dataset of Diabetes (Mendeley Data)</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
