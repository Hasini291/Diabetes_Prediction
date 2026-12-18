import os
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(
    page_title="Diabetes Risk Screening App",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Exact feature order used during model training — do not alter.
MODEL_COLUMNS = [
    "AGE", "Urea", "Cr", "HbA1c", "Chol", "TG",
    "HDL", "LDL", "VLDL", "BMI", "Gender_M",
]
NO_HBA1C_COLUMNS = [c for c in MODEL_COLUMNS if c != "HbA1c"]

# Training medians in native SI units (Urea/lipids in mmol/L, Cr in µmol/L, HbA1c in %)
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


def inject_custom_css() -> None:
    """Inject responsive light/dark-safe medical theme styling."""
    st.markdown(
        """
        <style>
        /* Adaptive medical gradient background */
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
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 900px;
        }

        /* Hero section */
        .med-hero {
            background: linear-gradient(135deg, rgba(15, 118, 110, 0.95) 0%, rgba(14, 116, 144, 0.95) 100%);
            color: #FFFFFF;
            padding: 1.65rem 1.85rem;
            border-radius: 18px;
            box-shadow: 0 12px 28px rgba(15, 118, 110, 0.18);
            margin-bottom: 1rem;
        }
        .med-hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }
        .med-hero h1 {
            margin: 0 0 0.45rem 0;
            font-size: 1.85rem;
            line-height: 1.2;
            font-weight: 700;
            color: #FFFFFF;
        }
        .med-hero p {
            margin: 0;
            font-size: 0.96rem;
            line-height: 1.5;
            color: rgba(255, 255, 255, 0.92);
        }

        /* Prominent disclaimer banner */
        .med-disclaimer {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-left: 5px solid #D97706;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            margin-bottom: 1.25rem;
            font-size: 0.92rem;
            line-height: 1.45;
        }

        /* Card containers using Streamlit native bordered containers + theme vars */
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
            padding: 1.15rem 1.25rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }
        .med-section-title {
            font-size: 1.04rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .med-section-sub {
            font-size: 0.84rem;
            opacity: 0.78;
            margin-bottom: 0.75rem;
        }

        /* Result card */
        .med-result-card {
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            margin: 0.75rem 0 1.15rem 0;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        }
        .med-result-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.65rem;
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
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1;
        }
        .med-result-prob-label {
            font-size: 0.76rem;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        /* Probability bar rows */
        .prob-row {
            margin-bottom: 0.65rem;
        }
        .prob-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            background: rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Rounded buttons */
        .stButton > button {
            border-radius: 12px !important;
            padding: 0.65rem 1.4rem !important;
            font-weight: 600 !important;
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(15, 118, 110, 0.22);
        }

        /* Footer */
        .med-footer {
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(148, 163, 184, 0.25);
            font-size: 0.82rem;
            opacity: 0.82;
            text-align: center;
            line-height: 1.55;
        }

        /* Mobile refinements */
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.85rem;
                padding-right: 0.85rem;
                padding-top: 1rem;
            }
            .med-hero {
                padding: 1.2rem 1.15rem;
            }
            .med-hero h1 {
                font-size: 1.45rem;
            }
            .med-result-class {
                font-size: 1.3rem;
            }
            .med-result-prob {
                font-size: 1.5rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts() -> dict:
    """Load saved models, scalers, and LabelEncoder once per server process."""
    artifacts = {"models": {}, "label_encoder": None, "warnings": []}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        le_path = os.path.join("saved_models", "label_encoder.pkl")
        if os.path.exists(le_path):
            artifacts["label_encoder"] = joblib.load(le_path)

        specs = [
            (
                "primary",
                "Primary Random Forest (Original, with HbA1c)",
                "saved_models/final_model.pkl",
                "saved_models/scaler.pkl",
                MODEL_COLUMNS,
                "Original tuned Random Forest trained on the 1,000-row dataset (with HbA1c).",
            ),
            (
                "balanced_dedup",
                "Balanced Random Forest (Deduplicated, with HbA1c)",
                "saved_models/rf_balanced_dedup.pkl",
                "saved_models/scaler_dedup.pkl",
                MODEL_COLUMNS,
                "Retrained with class_weight='balanced' after removing 174 duplicate rows.",
            ),
            (
                "no_hba1c",
                "Early Screening RF (No HbA1c)",
                "saved_models/rf_no_hba1c_dedup.pkl",
                "saved_models/scaler_no_hba1c_dedup.pkl",
                NO_HBA1C_COLUMNS,
                "Experimental screening model without HbA1c; lower sensitivity for Pre-Diabetic.",
            ),
        ]

        for key, label, model_path, scaler_path, cols, desc in specs:
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                artifacts["models"][key] = {
                    "label": label,
                    "model": joblib.load(model_path),
                    "scaler": joblib.load(scaler_path),
                    "columns": cols,
                    "description": desc,
                }

        for w in caught:
            msg = str(w.message)
            if "InconsistentVersionWarning" in type(w.message).__name__ or "version" in msg.lower():
                artifacts["warnings"].append(msg)

    return artifacts


def resolve_class_names(model, label_encoder) -> list[str]:
    """Derive human-readable class names directly from model.classes_ and LabelEncoder."""
    raw_classes = list(model.classes_)
    if label_encoder is not None:
        try:
            decoded = label_encoder.inverse_transform(raw_classes)
            return [CODE_TO_FULL_NAME.get(str(c).strip(), str(c)) for c in decoded]
        except Exception:
            pass

    # Fallback using model.classes_ alignment verified against training LabelEncoder(['N', 'P', 'Y'])
    fallback_codes = ["N", "P", "Y"]
    resolved = []
    for cls_val in raw_classes:
        if isinstance(cls_val, (int, np.integer)) and 0 <= int(cls_val) < len(fallback_codes):
            resolved.append(CODE_TO_FULL_NAME[fallback_codes[int(cls_val)]])
        else:
            resolved.append(CODE_TO_FULL_NAME.get(str(cls_val).strip(), str(cls_val)))
    return resolved


def convert_to_si(values: dict, unit_system: str) -> dict:
    """Convert user lab inputs into native model SI units (mmol/L, µmol/L, %)."""
    si = dict(values)
    if unit_system.startswith("mg/dL"):
        si["Chol"] = values["Chol"] * MGDL_TO_MMOLL_CHOL
        si["HDL"] = values["HDL"] * MGDL_TO_MMOLL_CHOL
        si["LDL"] = values["LDL"] * MGDL_TO_MMOLL_CHOL
        si["VLDL"] = values["VLDL"] * MGDL_TO_MMOLL_CHOL
        si["TG"] = values["TG"] * MGDL_TO_MMOLL_TG
        si["Urea"] = values["Urea"] * MGDL_TO_MMOLL_UREA
        si["Cr"] = values["Cr"] * MGDL_TO_UMOLL_CR
    return si


def validate_inputs(si: dict, include_hba1c: bool) -> list[tuple[str, str]]:
    """Return clinical/range validation messages for unusual or implausible inputs."""
    alerts: list[tuple[str, str]] = []

    if include_hba1c:
        hba1c = si["HbA1c"]
        if hba1c < 3.5 or hba1c > 15.0:
            alerts.append((
                "error",
                f"HbA1c ({hba1c:.1f}%) is outside the plausible physiological range (3.5%–15.0%). "
                "Please double-check that you entered NGSP/DCCT percentage (%) rather than mmol/mol.",
            ))
        elif hba1c >= 6.5:
            alerts.append((
                "info",
                f"Clinical sanity check: HbA1c of {hba1c:.1f}% meets or exceeds the standard ≥6.5% diagnostic threshold for diabetes.",
            ))
        elif 5.7 <= hba1c < 6.5:
            alerts.append((
                "info",
                f"Clinical sanity check: HbA1c of {hba1c:.1f}% falls in the 5.7%–6.4% pre-diabetic range.",
            ))

    if si["AGE"] < 20 or si["AGE"] > 79:
        alerts.append((
            "warning",
            f"Age ({si['AGE']} yrs) is outside the training dataset range (20–79 years); treat results cautiously.",
        ))

    if si["BMI"] < 15.0 or si["BMI"] > 50.0:
        alerts.append((
            "warning",
            f"BMI ({si['BMI']:.1f} kg/m²) is outside the typical adult training range (19.0–47.8 kg/m²).",
        ))

    if si["Chol"] <= 0.0:
        alerts.append((
            "warning",
            "Total Cholesterol is 0.0 mmol/L, which is physiologically implausible unless data is missing.",
        ))
    elif (si["HDL"] + si["LDL"]) > si["Chol"] * 1.15:
        alerts.append((
            "warning",
            f"HDL ({si['HDL']:.2f}) + LDL ({si['LDL']:.2f}) exceeds Total Cholesterol ({si['Chol']:.2f} mmol/L). "
            "Please verify lipid units and entries.",
        ))

    if si["Cr"] > 350.0 or si["Urea"] > 20.0:
        alerts.append((
            "warning",
            f"Renal markers are markedly elevated (Cr {si['Cr']:.0f} µmol/L, Urea {si['Urea']:.1f} mmol/L), "
            "above the 99th percentile of the training cohort.",
        ))

    return alerts


def compute_rf_contributions(
    model, scaled_row: np.ndarray, feature_names: list[str], class_idx: int
) -> tuple[np.ndarray, float, str]:
    """
    Compute per-feature contributions to the predicted probability of `class_idx`.
    Uses SHAP TreeExplainer if installed; otherwise uses exact Random Forest
    decision-path decomposition (Saabas / treeinterpreter method).
    """
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(scaled_row)
        if isinstance(shap_vals, list):
            contrib = np.asarray(shap_vals[class_idx][0], dtype=float)
        elif getattr(shap_vals, "ndim", 0) == 3:
            contrib = np.asarray(shap_vals[0, :, class_idx], dtype=float)
        else:
            contrib = np.asarray(shap_vals[0], dtype=float)
        expected = explainer.expected_value
        base = float(expected[class_idx]) if hasattr(expected, "__len__") else float(expected)
        return contrib, base, "SHAP TreeExplainer"
    except Exception:
        pass

    # Exact tree-path decomposition across all estimators in RandomForestClassifier
    n_features = len(feature_names)
    total_contrib = np.zeros(n_features, dtype=float)
    total_bias = 0.0
    n_trees = len(model.estimators_)

    for tree_clf in model.estimators_:
        tree = tree_clf.tree_
        node_indicator = tree_clf.decision_path(scaled_row)
        node_indices = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]

        # Normalize node class counts to probabilities
        values = tree.value[:, 0, :]
        row_sums = values.sum(axis=1, keepdims=True)
        probs = np.divide(values, row_sums, out=np.zeros_like(values, dtype=float), where=row_sums != 0)

        total_bias += float(probs[0, class_idx])
        for pos in range(len(node_indices) - 1):
            parent = node_indices[pos]
            child = node_indices[pos + 1]
            feat_idx = int(tree.feature[parent])
            if feat_idx >= 0:
                total_contrib[feat_idx] += float(probs[child, class_idx] - probs[parent, class_idx])

    return total_contrib / n_trees, total_bias / n_trees, "Random Forest Tree-Path Decomposition"


def render_explainability(
    model, scaled_input: np.ndarray, si_row: pd.DataFrame, feature_names: list[str],
    class_idx: int, predicted_label: str
) -> None:
    """Render the 'Why this result?' section with per-prediction drivers and global importances."""
    st.markdown("### 🔍 Why This Result?")
    st.caption(
        f"Shows how each input shifted the model's probability for **{predicted_label}** "
        "compared with the baseline cohort average."
    )

    contrib, base_prob, method_name = compute_rf_contributions(
        model, scaled_input, feature_names, class_idx
    )

    exp_df = pd.DataFrame({
        "Feature": feature_names,
        "Input (SI)": [float(si_row[f].iloc[0]) for f in feature_names],
        "Contribution": contrib,
        "AbsContribution": np.abs(contrib),
    }).sort_values("AbsContribution", ascending=False)

    top_pos = exp_df[exp_df["Contribution"] > 0.005].head(3)
    top_neg = exp_df[exp_df["Contribution"] < -0.005].head(2)

    summary_parts = []
    if not top_pos.empty:
        pos_str = ", ".join(
            f"**{r['Feature']}** ({r['Contribution']*100:+.1f} pp)" for _, r in top_pos.iterrows()
        )
        summary_parts.append(f"Pushed **toward** {predicted_label}: {pos_str}")
    if not top_neg.empty:
        neg_str = ", ".join(
            f"**{r['Feature']}** ({r['Contribution']*100:+.1f} pp)" for _, r in top_neg.iterrows()
        )
        summary_parts.append(f"Pushed **away** from {predicted_label}: {neg_str}")
    if summary_parts:
        st.markdown(" • ".join(summary_parts))

    plot_df = exp_df.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    colors = ["#0F766E" if v >= 0 else "#E11D48" for v in plot_df["Contribution"]]
    ax.barh(plot_df["Feature"], plot_df["Contribution"] * 100.0, color=colors, height=0.62)
    ax.axvline(0, color="#64748B", linewidth=1.0, linestyle="--")
    ax.set_xlabel(f"Contribution to {predicted_label} probability (percentage points)", fontsize=9)
    ax.set_title(f"Top Input Drivers ({method_name})", fontsize=10.5, fontweight="bold", pad=8)
    ax.tick_params(colors="#475569", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    with st.expander("Global feature importance (overall model behavior)"):
        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance (%)": np.asarray(model.feature_importances_) * 100.0,
        }).sort_values("Importance (%)", ascending=False)
        st.dataframe(
            imp_df.style.format({"Importance (%)": "{:.1f}%"}),
            width="stretch",
            hide_index=True,
        )
        st.caption(f"Baseline cohort probability for {predicted_label}: {base_prob * 100:.1f}%.")


def main() -> None:
    inject_custom_css()
    artifacts = load_artifacts()

    if "primary" not in artifacts["models"]:
        st.error(
            "Required model files (`saved_models/final_model.pkl` and `saved_models/scaler.pkl`) "
            "were not found. Please ensure they exist in the `saved_models` folder."
        )
        st.stop()

    # Sidebar: About, Model Selector, How-to, Unit Reference
    with st.sidebar:
        st.markdown("## 🩺 About This App")
        st.markdown(
            "This interactive screening tool estimates 3-class diabetes risk "
            "(**Non-Diabetic**, **Pre-Diabetic**, **Diabetic**) using a Random Forest classifier."
        )
        st.markdown(
            "**Dataset Source:** [Dataset of Diabetes (Mendeley Data)]"
            "(https://data.mendeley.com/datasets/wj9rwkp9c2/1) — 1,000 anonymized Iraqi patient "
            "medical records (826 unique records after deduplication)."
        )

        st.markdown("### How to Use")
        st.markdown(
            "1. Choose your preferred lab **Unit System** (`mmol/L` or `mg/dL`).\n"
            "2. Enter patient biometrics and core lab results.\n"
            "3. Optionally expand **Advanced lab inputs** for renal/lipid sub-fractions.\n"
            "4. Click **Analyze & Screen** to review risk, probabilities, and key drivers."
        )

        st.markdown("---")
        st.markdown("### Model Selection")
        available_keys = list(artifacts["models"].keys())
        selected_key = st.selectbox(
            "Choose screening model",
            options=available_keys,
            format_func=lambda k: artifacts["models"][k]["label"],
            index=0,
        )
        active_bundle = artifacts["models"][selected_key]
        st.caption(active_bundle["description"])

        if selected_key == "no_hba1c":
            st.warning(
                "Early screening mode (without HbA1c): in 5-fold CV, overall accuracy is ~93.1% "
                "but **Pre-Diabetic recall drops to ~27.5%** (vs ~92.5% with HbA1c). "
                "Use only when HbA1c is unavailable."
            )

        with st.expander("Unit conversion reference"):
            st.markdown(
                "- **HbA1c**: `%` (NGSP/DCCT)\n"
                "- **Chol, HDL, LDL, VLDL**: `mg/dL ÷ 38.67 = mmol/L`\n"
                "- **Triglycerides (TG)**: `mg/dL ÷ 88.57 = mmol/L`\n"
                "- **Urea**: `mg/dL ÷ 6.006 = mmol/L` *(if BUN, multiply BUN × 2.14 first)*\n"
                "- **Creatinine (Cr)**: `mg/dL × 88.4 = µmol/L`"
            )

        st.markdown("---")
        st.caption(
            f"**Screening Disclaimer:** This is a screening aid, not a medical diagnosis. "
            f"(Runtime scikit-learn `{sklearn.__version__}`)"
        )

    # Hero Section
    st.markdown(
        """
        <div class="med-hero">
            <div class="med-hero-badge">Clinical Decision Support • ML Screening</div>
            <h1>🩺 Diabetes Risk Screening Assistant</h1>
            <p>
                Evaluate Non-Diabetic, Pre-Diabetic, and Diabetic risk profiles with unit-aware lab inputs,
                clinical range checks, and per-prediction explainability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="med-disclaimer">
            <strong>Important Notice:</strong> This is a screening aid, not a medical diagnosis.
            Predictions reflect patterns in a single-center clinical dataset and must be interpreted by a qualified healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )

    include_hba1c = "HbA1c" in active_bundle["columns"]

    # Unit System Selector
    unit_system = st.radio(
        "Laboratory Unit System",
        options=[
            "mmol/L & µmol/L (SI — Model Native)",
            "mg/dL (US Conventional — Auto-Converted)",
        ],
        horizontal=True,
    )
    is_mgdl = unit_system.startswith("mg/dL")

    # Core Input Cards
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown(
                '<div class="med-section-title">👤 Biometric Profile</div>'
                '<div class="med-section-sub">Core patient demographics & body composition</div>',
                unsafe_allow_html=True,
            )
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=int(SI_DEFAULTS["AGE"]), step=1)
            bmi = st.number_input(
                "BMI — Body Mass Index (kg/m²)",
                min_value=10.0,
                max_value=65.0,
                value=float(SI_DEFAULTS["BMI"]),
                step=0.1,
                format="%.1f",
            )
            gender = st.selectbox("Biological Sex", ["Male", "Female"])

    with col2:
        with st.container(border=True):
            st.markdown(
                '<div class="med-section-title">🧪 Key Metabolic Labs</div>'
                '<div class="med-section-sub">Primary glycemic & lipid screening markers</div>',
                unsafe_allow_html=True,
            )
            if include_hba1c:
                hba1c = st.number_input(
                    "HbA1c — Glycated Hemoglobin (%)",
                    min_value=1.0,
                    max_value=20.0,
                    value=float(SI_DEFAULTS["HbA1c"]),
                    step=0.1,
                    format="%.1f",
                    help="NGSP/DCCT percentage (%). Normal < 5.7%, Pre-Diabetic 5.7%–6.4%, Diabetic ≥ 6.5%.",
                )
            else:
                hba1c = SI_DEFAULTS["HbA1c"]
                st.info("HbA1c is excluded in **Early Screening (No HbA1c)** mode.")

            if is_mgdl:
                chol = st.number_input(
                    "Total Cholesterol (mg/dL)",
                    min_value=0.0,
                    max_value=600.0,
                    value=round(SI_DEFAULTS["Chol"] / MGDL_TO_MMOLL_CHOL, 0),
                    step=5.0,
                    format="%.0f",
                )
                tg = st.number_input(
                    "Triglycerides — TG (mg/dL)",
                    min_value=0.0,
                    max_value=1400.0,
                    value=round(SI_DEFAULTS["TG"] / MGDL_TO_MMOLL_TG, 0),
                    step=5.0,
                    format="%.0f",
                )
            else:
                chol = st.number_input(
                    "Total Cholesterol (mmol/L)",
                    min_value=0.0,
                    max_value=15.0,
                    value=float(SI_DEFAULTS["Chol"]),
                    step=0.1,
                    format="%.1f",
                )
                tg = st.number_input(
                    "Triglycerides — TG (mmol/L)",
                    min_value=0.0,
                    max_value=15.0,
                    value=float(SI_DEFAULTS["TG"]),
                    step=0.1,
                    format="%.1f",
                )

    # Collapsible Advanced Lab Inputs
    adv_title = (
        "🔬 Advanced Lab Inputs — Renal & Lipid Sub-Fractions "
        "(Recommended for No-HbA1c mode; optional defaults for HbA1c models)"
    )
    with st.expander(adv_title, expanded=not include_hba1c):
        st.caption(
            "Pre-filled with training cohort medians. In the primary HbA1c model these 5 markers "
            "account for ~2.2% of total importance; in the No-HbA1c model they account for ~24.6%."
        )
        col3, col4, col5 = st.columns(3)
        if is_mgdl:
            with col3:
                urea = st.number_input(
                    "Urea (mg/dL)",
                    min_value=0.0,
                    max_value=250.0,
                    value=round(SI_DEFAULTS["Urea"] / MGDL_TO_MMOLL_UREA, 1),
                    step=1.0,
                    format="%.1f",
                    help="Blood urea in mg/dL (not BUN). If entering BUN, multiply BUN × 2.14 first.",
                )
                hdl = st.number_input(
                    "HDL Cholesterol (mg/dL)",
                    min_value=0.0,
                    max_value=400.0,
                    value=round(SI_DEFAULTS["HDL"] / MGDL_TO_MMOLL_CHOL, 0),
                    step=1.0,
                    format="%.0f",
                )
            with col4:
                cr = st.number_input(
                    "Creatinine — Cr (mg/dL)",
                    min_value=0.1,
                    max_value=12.0,
                    value=round(SI_DEFAULTS["Cr"] / MGDL_TO_UMOLL_CR, 2),
                    step=0.05,
                    format="%.2f",
                )
                ldl = st.number_input(
                    "LDL Cholesterol (mg/dL)",
                    min_value=0.0,
                    max_value=400.0,
                    value=round(SI_DEFAULTS["LDL"] / MGDL_TO_MMOLL_CHOL, 0),
                    step=1.0,
                    format="%.0f",
                )
            with col5:
                vldl = st.number_input(
                    "VLDL Cholesterol (mg/dL)",
                    min_value=0.0,
                    max_value=1500.0,
                    value=round(SI_DEFAULTS["VLDL"] / MGDL_TO_MMOLL_CHOL, 0),
                    step=1.0,
                    format="%.0f",
                )
        else:
            with col3:
                urea = st.number_input(
                    "Urea (mmol/L)",
                    min_value=0.0,
                    max_value=40.0,
                    value=float(SI_DEFAULTS["Urea"]),
                    step=0.1,
                    format="%.1f",
                )
                hdl = st.number_input(
                    "HDL Cholesterol (mmol/L)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(SI_DEFAULTS["HDL"]),
                    step=0.1,
                    format="%.1f",
                )
            with col4:
                cr = st.number_input(
                    "Creatinine — Cr (µmol/L)",
                    min_value=5.0,
                    max_value=900.0,
                    value=float(SI_DEFAULTS["Cr"]),
                    step=1.0,
                    format="%.0f",
                )
                ldl = st.number_input(
                    "LDL Cholesterol (mmol/L)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(SI_DEFAULTS["LDL"]),
                    step=0.1,
                    format="%.1f",
                )
            with col5:
                vldl = st.number_input(
                    "VLDL Cholesterol (mmol/L)",
                    min_value=0.0,
                    max_value=40.0,
                    value=float(SI_DEFAULTS["VLDL"]),
                    step=0.1,
                    format="%.1f",
                )

    analyze_clicked = st.button("Analyze & Screen", type="primary", width="stretch")

    if analyze_clicked:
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
            "Gender_M": 1 if gender == "Male" else 0,
        }
        si_inputs = convert_to_si(raw_inputs, unit_system)

        # Input validation & sanity alerts
        alerts = validate_inputs(si_inputs, include_hba1c=include_hba1c)
        for level, msg in alerts:
            if level == "error":
                st.error(msg)
            elif level == "warning":
                st.warning(msg)
            else:
                st.info(msg)

        feature_cols = active_bundle["columns"]
        input_df = pd.DataFrame([si_inputs])[feature_cols]

        model = active_bundle["model"]
        scaler = active_bundle["scaler"]
        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)[0]
        prediction_proba = model.predict_proba(scaled_input)[0]

        class_names = resolve_class_names(model, artifacts["label_encoder"])
        pred_idx = list(model.classes_).index(prediction)
        predicted_label = class_names[pred_idx]
        predicted_pct = float(prediction_proba[pred_idx]) * 100.0

        style = CLASS_STYLE.get(
            predicted_label,
            {
                "badge": "SCREENING RESULT",
                "accent": "#0F766E",
                "bg_light": "rgba(15, 118, 110, 0.10)",
                "border": "rgba(15, 118, 110, 0.45)",
                "guidance": "Please review this result with a qualified healthcare professional.",
            },
        )

        # Result Card
        st.markdown(
            f"""
            <div class="med-result-card" style="background:{style['bg_light']}; border:1.5px solid {style['border']};">
                <div class="med-result-top">
                    <div>
                        <span class="med-risk-pill" style="background:{style['accent']};">{style['badge']}</span>
                        <div class="med-result-class" style="color:{style['accent']};">{predicted_label}</div>
                    </div>
                    <div style="text-align:right;">
                        <div class="med-result-prob" style="color:{style['accent']};">{predicted_pct:.1f}%</div>
                        <div class="med-result-prob-label">Predicted probability</div>
                    </div>
                </div>
                <p style="margin:0 0 0.5rem 0; font-size:0.95rem; line-height:1.45;">{style['guidance']}</p>
                <p style="margin:0; font-size:0.82rem; opacity:0.82;">
                    <strong>Reminder:</strong> This is a screening aid, not a medical diagnosis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Predicted Probabilities section
        st.markdown("### 📊 Predicted Probabilities")
        prob_rows_html = ""
        for cls_name, prob_val in zip(class_names, prediction_proba):
            pct = float(prob_val) * 100.0
            bar_color = CLASS_STYLE.get(cls_name, {}).get("accent", "#0F766E")
            prob_rows_html += (
                f'<div class="prob-row">'
                f'<div class="prob-header"><span>{cls_name}</span><span>{pct:.1f}%</span></div>'
                f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%; background:{bar_color};"></div></div>'
                f"</div>"
            )
        st.markdown(f'<div class="med-card">{prob_rows_html}</div>', unsafe_allow_html=True)

        proba_df = pd.DataFrame({
            "Class": class_names,
            "Probability (%)": [round(float(p) * 100.0, 1) for p in prediction_proba],
        })
        st.bar_chart(proba_df.set_index("Class"), height=220)
        st.caption(
            "Note: Predicted probabilities reflect raw Random Forest tree-vote proportions and are "
            "**not calibrated** clinical risk probabilities."
        )

        # Explainability section
        render_explainability(
            model=model,
            scaled_input=scaled_input,
            si_row=input_df,
            feature_names=feature_cols,
            class_idx=pred_idx,
            predicted_label=predicted_label,
        )

        # Patient Data Overview in Model Native Units
        with st.expander("Patient Data Overview (Converted to Model SI Units)"):
            st.dataframe(
                input_df.style.format({
                    "Urea": "{:.2f}",
                    "Cr": "{:.1f}",
                    "HbA1c": "{:.1f}",
                    "Chol": "{:.2f}",
                    "TG": "{:.2f}",
                    "HDL": "{:.2f}",
                    "LDL": "{:.2f}",
                    "VLDL": "{:.2f}",
                    "BMI": "{:.1f}",
                }),
                width="stretch",
                hide_index=True,
            )

    # Footer
    st.markdown(
        f"""
        <div class="med-footer">
            <strong>Disclaimer:</strong> This is a screening aid, not a medical diagnosis.<br>
            Built with Streamlit & scikit-learn • Reference dataset:
            <a href="https://data.mendeley.com/datasets/wj9rwkp9c2/1" target="_blank">Dataset of Diabetes (Mendeley Data)</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
