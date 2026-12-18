# Diabetes Prediction App — Redesign & Audit Report

**Repository:** `C:\Users\Kothamasu Hasini\Desktop\Diabetes_Prediction\diabetes-prediction-app`  
**Date:** 2026-12-19  
**Backup created:** `saved_models/` copied unchanged to `saved_models_backup/` before any new artifacts were written. No existing files in `saved_models/` were overwritten.

---

## 1. Issue-by-Issue Status Summary

| Issue | Status | Files changed | How you verified it |
|---|---|---|---|
| **Part 1 — Medical theme & CSS background** (soft gradient, card containers, rounded buttons, fonts/spacing) | Fixed | `app.py` | Inspected injected CSS (`st.markdown(..., unsafe_allow_html=True)`) and verified zero runtime errors via Streamlit `AppTest` and live HTTP check (`/_stcore/health` → `ok`, `/` → `200`). |
| **Part 1 — `.streamlit/config.toml` theme** | Fixed | `.streamlit/config.toml` | Created with `primaryColor="#0F766E"`, `backgroundColor="#F4F8FB"`, `secondaryBackgroundColor="#FFFFFF"`, `textColor="#0F172A"`, `font="sans serif"`. |
| **Part 1 — Light/dark mode & mobile width** | Fixed | `app.py` | Used Streamlit theme CSS variables (`--background-color`, `--secondary-background-color`), semi-transparent borders/shadows, and `@media (max-width: 768px)` rules. *(Visual browser screenshot inspection was not run in this environment; see Section 3.)* |
| **Part 1 — Color-coded result card** (risk badge, class name, % probabilities) | Fixed | `app.py` | Replaced plain `st.error`/`st.warning`/`st.success` outputs with a color-coded `.med-result-card` showing risk level (`LOW RISK` / `MODERATE RISK` / `HIGH RISK`), class name, percentage probability, and visual probability bars. Verified across all flows with `AppTest`. |
| **Part 1 — Hero section, sidebar About, footer** | Fixed | `app.py` | Added `.med-hero` header, sidebar "About This App" with Mendeley dataset link, how-to steps, unit reference, model selector, and `.med-footer`. Verified via `AppTest`. |
| **Part 1 — Prominent disclaimer** (`"This is a screening aid, not a medical diagnosis."`) | Fixed | `app.py`, `README.md` | Displayed in the top `.med-disclaimer` banner, inside every result card, in the sidebar, in the footer, and in `README.md`. |
| **Part 2.1 — Units & mmol/L vs mg/dL toggle** | Fixed | `app.py` | Labeled every lab input with units (`HbA1c %`, `Cr µmol/L`, `Chol/TG/HDL/LDL/VLDL mmol/L`, `Urea mmol/L`) and added a toggle to auto-convert `mg/dL` inputs to native SI units before scaling/prediction. Tested conversion and prediction in Python check script and `AppTest`. |
| **Part 2.2 — Performance (`@st.cache_resource`)** | Fixed | `app.py` | Wrapped loading of models, scalers, and `LabelEncoder` in `@st.cache_resource` (`load_artifacts()`). Verified cached loading across repeated `AppTest` reruns. |
| **Part 2.3 — Dynamic label mapping** (`model.classes_` / `LabelEncoder`) | Fixed | `app.py`, `saved_models/label_encoder.pkl` | Removed hardcoded `{0, 1, 2}` dict. Saved `label_encoder.pkl` fitted on `cleaned_diabetes_data.csv` `CLASS` (`0='N'`, `1='P'`, `2='Y'`) and resolved names dynamically via `resolve_class_names(model, label_encoder)`. Verified alignment matches `['Non-Diabetic', 'Pre-Diabetic', 'Diabetic']` for all 3 models. |
| **Part 2.4 — Explainability ("Why this result?")** | Partially fixed | `app.py` | Added per-prediction driver bar chart, top positive/negative summary text, and global `feature_importances_` expander. Uses `shap.TreeExplainer` automatically if `shap` is installed; since `shap` is not installed locally, falls back to exact Random Forest decision-path decomposition (Saabas / treeinterpreter). Verified `sum(contrib) + base == model.predict_proba` to 4 decimals (`0.9680`, `0.5300`, `0.9940`). |
| **Part 2.5 — Probabilities wording & calibration note** | Fixed | `app.py` | Renamed `"Prediction Confidence"` to `"Predicted Probabilities"`, formatted values as percentages (e.g. `87.3%`), and added an explicit note that probabilities are raw tree-vote proportions and **not calibrated**. |
| **Part 2.6 — Input validation & HbA1c sanity checks** | Fixed | `app.py` | Added `validate_inputs()` checking HbA1c physiological bounds (`3.5%–15.0%`) plus ADA clinical threshold info messages (`5.7%–6.4%`, `≥6.5%`), age (`20–79`), BMI (`15–50`), lipid consistency (`HDL + LDL` vs `Chol`), and extreme renal values (`Cr > 350`, `Urea > 20`). Tested extreme inputs in script (`5` alerts triggered). |
| **Part 2.7 — Collapsible "Advanced inputs"** | Fixed | `app.py` | Moved `Urea`, `Cr`, `HDL`, `LDL`, and `VLDL` into a collapsible expander pre-filled with training cohort medians (`4.6`, `60`, `1.1`, `2.5`, `1.0`). Verified 100% prediction agreement (`1.0000`) when defaulting those 5 fields to medians on the deduplicated test set for the primary HbA1c model (auto-expands in No-HbA1c mode where they carry ~24.6% importance). |
| **Part 2.8 — Dependencies pinned & runtime note** | Fixed | `requirements.txt` | Pinned exact versions (`streamlit==1.57.0`, `pandas==3.0.2`, `numpy==2.4.4`, `scikit-learn==1.5.2`, `matplotlib==3.10.9`, `joblib==1.5.3`) with a runtime/Python version comment explaining the `scikit-learn==1.5.2` (original model) vs `1.8.0` (local env / dedup models) split. Did not add `shap` because the app runs natively without it. |
| **Part 2.9 — README fixes** | Fixed | `README.md` | Removed stray `git clone` line under the demo link, closed the unclosed `bash` code block so Tech Stack and Thank You render cleanly, fixed Markdown tables/links, added Limitations & Clinical Disclaimer section, and added placeholder entries for updated screenshots. |
| **Part 3 — Duplicate check & removal before split** | Fixed | `saved_models/rf_balanced_dedup.pkl`, `saved_models/scaler_dedup.pkl`, `saved_models/label_encoder.pkl` | Audited raw and cleaned data: `0` full-row raw duplicates, `169` raw duplicates after dropping `ID`/`No_Pation`, `174` exact duplicates in `cleaned_diabetes_data.csv` (`1,000 → 826` unique rows), and `51/200` overlapping rows between original `X_train` and `X_test`. Removed duplicates before splitting (`660` train / `166` test). |
| **Part 3 — Retrain with `class_weight="balanced"` & 5-fold Stratified CV** | Fixed | `saved_models/rf_balanced_dedup.pkl`, `saved_models/scaler_dedup.pkl` | Ran 5-fold Stratified CV (mean ± std) for both unbalanced and balanced RF on deduplicated data; saved balanced model under a new filename without overwriting `final_model.pkl`. |
| **Part 3 — Confusion matrix & per-class metrics (Pre-Diabetic focus)** | Fixed | `REPORT.md` (metrics below) | Printed confusion matrix and precision/recall/F1 for all classes on original holdout, dedup holdout, and no-HbA1c holdout. |
| **Part 3 — Second model WITHOUT HbA1c** | Fixed | `saved_models/rf_no_hba1c_dedup.pkl`, `saved_models/scaler_no_hba1c_dedup.pkl`, `app.py` | Trained and evaluated no-HbA1c balanced RF, saved under new filenames, and added a sidebar model selector with a clear warning about low Pre-Diabetic recall (`0.2750 ± 0.1458` in CV). |
| **Part 3 — Do not replace `final_model.pkl` without approval** | Fixed | `saved_models/` (unchanged) | Original `final_model.pkl` and `scaler.pkl` were backed up to `saved_models_backup/` and left untouched. |
| **Part 4 — Create `REPORT.md`** | Fixed | `REPORT.md` | Created this report with status table, before/after metrics, gaps, and risks. |
| **Rules — Run app locally & confirm no errors** | Fixed | `app.py` | Verified via `streamlit run app.py` HTTP health check (`Healthy: True`, `ok`, HTTP `200`), Python logic assertions, and `streamlit.testing.v1.AppTest` across initial load, prediction, `mg/dL` toggle, and No-HbA1c model switching (zero exceptions). |

---

## 2. Dataset Audit & Before vs. After Model Metrics

### Dataset Duplicate Audit
- **Raw dataset (`data/Dataset_of_Diabetes.csv`):** `1,000` rows, `14` columns; `0` exact duplicates across all columns, **`169` duplicates** after dropping `ID` and `No_Pation`.
- **Cleaned dataset (`data/cleaned_diabetes_data.csv`):** `1,000` rows, `12` columns; **`174` exact duplicates** (additional 5 created after normalizing `Gender` case and stripping whitespace in `CLASS`).
- **Deduplicated dataset:** **`826` unique rows**:
  - `Y` (Diabetic, label `2`): `690` (was `844`)
  - `N` (Non-Diabetic, label `0`): `96` (was `103`)
  - `P` (Pre-Diabetic, label `1`): `40` (was `53`)
- **Original split leakage:** **`51 / 200` (25.5%)** rows in the original `X_test` also appeared identically in `X_train`.
- **Label mapping verified from `LabelEncoder`:** `{0: 'N' (Non-Diabetic), 1: 'P' (Pre-Diabetic), 2: 'Y' (Diabetic)}`.

### Model Comparison Table

| Model / Evaluation | Accuracy | Weighted F1 | Macro F1 | ROC AUC (weighted OVR) | Non-Diabetic Recall | Pre-Diabetic Recall | Diabetic Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **README reported** (original notebook) | 0.9950 | 0.9949 | — | 0.9980 | — | — | — |
| **Original `final_model.pkl`** on original (leaky) `X_test_scaled` (`n=200`)* | 0.9900 | 0.9898 | 0.9724 | 0.9992 | 0.9524 (20/21) | 0.9000 (9/10) | 1.0000 (169/169) |
| **5-Fold Stratified CV** — Dedup Full, unbalanced (orig hyperparams) | 0.9867 ± 0.0089 | 0.9867 ± 0.0089 | 0.9730 ± 0.0199 | 0.9982 ± 0.0019 | — | 0.9500 ± 0.0612 | — |
| **5-Fold Stratified CV** — Dedup Full, `class_weight="balanced"` | 0.9830 ± 0.0071 | 0.9828 ± 0.0073 | 0.9636 ± 0.0147 | 0.9981 ± 0.0023 | — | 0.9250 ± 0.0612 | — |
| **Dedup Holdout (`n=166`)** — `rf_balanced_dedup.pkl` (Full, balanced) | 0.9880 | 0.9877 | 0.9664 | 1.0000 | 0.9474 (18/19) | 0.8750 (7/8) | 1.0000 (139/139) |
| **5-Fold Stratified CV** — Dedup No-HbA1c, `class_weight="balanced"` | 0.9310 ± 0.0223 | 0.9237 ± 0.0242 | 0.7099 ± 0.0876 | 0.9815 ± 0.0109 | — | 0.2750 ± 0.1458 | — |
| **5-Fold Stratified CV** — Dedup No-HbA1c, `balanced_subsample` + `sqrt` | 0.9358 ± 0.0195 | 0.9308 ± 0.0187 | 0.7382 ± 0.0578 | 0.9811 ± 0.0128 | — | 0.3250 ± 0.1000 | — |
| **Dedup Holdout (`n=166`)** — `rf_no_hba1c_dedup.pkl` (No HbA1c, balanced) | 0.9518 | 0.9456 | 0.7987 | 0.9889 | 0.8947 (17/19) | 0.3750 (3/8) | 0.9928 (138/139) |

*\*Evaluated locally by unpickling the `scikit-learn 1.5.2` model under `scikit-learn 1.8.0`.*

### Holdout Confusion Matrices & Per-Class Reports

**Original `final_model.pkl` on Original (Leaky) Test Set (`n=200`):**
```text
[[ 20   0   1]
 [  0   9   1]
 [  0   0 169]]
Non-Diabetic (0): Precision 1.0000 | Recall 0.9524 | F1 0.9756 | Support  21
Pre-Diabetic (1): Precision 1.0000 | Recall 0.9000 | F1 0.9474 | Support  10
Diabetic     (2): Precision 0.9883 | Recall 1.0000 | F1 0.9941 | Support 169
```

**`rf_balanced_dedup.pkl` (Full, `class_weight="balanced"`) on Deduplicated Holdout (`n=166`):**
```text
[[ 18   0   1]
 [  0   7   1]
 [  0   0 139]]
Non-Diabetic (0): Precision 1.0000 | Recall 0.9474 | F1 0.9730 | Support  19
Pre-Diabetic (1): Precision 1.0000 | Recall 0.8750 | F1 0.9333 | Support   8
Diabetic     (2): Precision 0.9858 | Recall 1.0000 | F1 0.9929 | Support 139
```

**`rf_no_hba1c_dedup.pkl` (No HbA1c, `class_weight="balanced"`) on Deduplicated Holdout (`n=166`):**
```text
[[ 17   0   2]
 [  2   3   3]
 [  1   0 138]]
Non-Diabetic (0): Precision 0.8500 | Recall 0.8947 | F1 0.8718 | Support  19
Pre-Diabetic (1): Precision 1.0000 | Recall 0.3750 | F1 0.5455 | Support   8
Diabetic     (2): Precision 0.9650 | Recall 0.9928 | F1 0.9787 | Support 139
```

### Key Feature Importances (Deduplicated Balanced RF)
- **Full model (with HbA1c):** `HbA1c` 74.8%, `BMI` 11.2%, `AGE` 8.9%, `Chol` 1.6%, `TG` 1.3%, remaining 5 features combined (`VLDL`, `LDL`, `HDL`, `Urea`, `Cr`) 2.2%, `Gender_M` 0.1%.
- **No-HbA1c model:** `BMI` 38.0%, `AGE` 20.0%, `Chol` 10.0%, `LDL` 5.8%, `TG` 5.7%, `Cr` 5.3%, `HDL` 5.1%, `Urea` 4.6%, `VLDL` 4.0%, `Gender_M` 1.7%.

### Recommendation on `final_model.pkl`
Do **not** replace `final_model.pkl` automatically. On the leak-free deduplicated 5-fold CV, `class_weight="balanced"` did not outperform the unbalanced Random Forest (`0.9830` vs `0.9867` accuracy; `0.9250` vs `0.9500` Pre-Diabetic recall). Both are available in the app's sidebar selector so you can compare them directly and decide whether to promote a deduplicated retrain (ideally trained under a single pinned `scikit-learn` version).

---

## 3. Items Not Done & Why

1. **`shap` library not installed:** `shap` was not present in the local Python environment, so explainability uses exact Random Forest decision-path decomposition (Saabas / treeinterpreter) natively instead of adding an unverified dependency. `app.py` automatically upgrades to `shap.TreeExplainer` if `shap` is installed later.
2. **Screenshots not regenerated:** The placeholder image paths in `README.md` (`/images/screenshot_*.png`) were not captured because this verification ran headless without taking browser screenshots.
3. **Training notebooks not edited:** Model retraining and CV experiments were executed via standalone Python against `data/cleaned_diabetes_data.csv` so the original notebooks remain unchanged as historical reference.
4. **Probability calibration not applied:** Raw Random Forest probabilities remain uncalibrated (as documented in the app UI); applying `CalibratedClassifierCV` on only `40` unique Pre-Diabetic rows would risk overfitting the calibration curve.
5. **Visual light/dark & mobile screenshot QA:** CSS uses adaptive Streamlit theme variables and mobile media queries, but visual rendering in both themes and narrow viewports should still be spot-checked manually in a browser.

---

## 4. Risks & Follow-Ups

- **`scikit-learn` & Python version mismatch (HIGH):**
  - Original `saved_models/final_model.pkl` and `saved_models/scaler.pkl` were pickled with **`scikit-learn 1.5.2`**, whereas the local machine runs **Python `3.14.3` + `scikit-learn 1.8.0`** (triggering `InconsistentVersionWarning` — 503 warnings during unpickling).
  - Conversely, the newly saved `*_dedup.pkl` models and `label_encoder.pkl` were trained with **`scikit-learn 1.8.0`**.
  - In `requirements.txt`, `scikit-learn==1.5.2` is pinned to match `final_model.pkl`, alongside `numpy==2.4.4` and `pandas==3.0.2` from the local environment. **Follow-up:** standardize on a single runtime (recommended: Python `3.11`/`3.12` + `scikit-learn==1.5.2` with compatible `numpy`/`pandas` pins, OR retrain and promote all production models under one pinned environment such as `scikit-learn==1.8.0`) so deployments do not mix pickle versions.
- **Very small Pre-Diabetic test set:** After removing duplicates, there are only **`40` Pre-Diabetic samples total** and **`8` in the 20% holdout test set**. A single misclassified sample shifts Pre-Diabetic recall by **12.5 percentage points**. Treat single-split metrics cautiously and rely on the 5-fold Stratified CV intervals (`± std`).
- **Clinical validity & HbA1c circularity:** Because clinical diabetes diagnosis itself uses `HbA1c ≥ 6.5%`, the full model is largely recovering the HbA1c threshold plus BMI/Age. The no-HbA1c experiment shows that separating **Pre-Diabetic** from Non-Diabetic/Diabetic without HbA1c is much harder with this small single-center dataset (`27.5%–32.5%` CV recall).
- **Unit conversion caveat (Urea vs BUN):** The `mg/dL` mode converts **Urea** (`mg/dL ÷ 6.006 = mmol/L`). Users whose lab report lists **BUN** (Blood Urea Nitrogen) must multiply `BUN × 2.14` first; this note is included in the tooltip and sidebar reference.
- **Unrelated repo workspace notice:** The active conversation workspace was `mybank\wt_team5`, while the diabetes project was found at `C:\Users\Kothamasu Hasini\Desktop\Diabetes_Prediction\diabetes-prediction-app`. All edits and new artifacts were written strictly inside the diabetes project repo.

---

## Round 2: Easy + Medium features

**Backups created before Round 2 edits:** `app.py` backed up to `backups/app_round1.py`. Original `saved_models/final_model.pkl` and `saved_models/scaler.pkl` remain untouched (matching `saved_models_backup/`).  
**Page disclaimer removal:** Per user request, the top `.med-disclaimer` ("Important Notice"), result-card reminder, sidebar disclaimer, and footer disclaimer were removed from the Streamlit web page UI. The disclaimer `"This is a screening aid, not a medical diagnosis."` is retained inside the generated PDF report as requested.  
**Modular layout:** Helper code moved out of `app.py` into `utils/`: `constants.py`, `ranges.py`, `explain.py`, `i18n.py`, `batch.py`, `charts.py`, `report.py`.

### Feature Status Table

| Feature | Status | Files changed | How verified |
|---|---|---|---|
| **Page UI — Remove Important Notice & disclaimer banners** | Done | `app.py` | Verified via `AppTest` asserting neither `"Important Notice"` nor `"not a medical diagnosis"` appears in rendered page markdown. |
| **1. PDF report download (`fpdf2`)** | Done | `utils/report.py`, `app.py` | Tested PDF bytes (`%PDF` header, size > 1 KB) in both English and Telugu-fallback modes via `pytest tests/test_utils.py::test_pdf_report_generation` and `AppTest`. Includes date/time, inputs with units, class, probabilities %, range table, lifestyle tips, and disclaimer. |
| **2. Plotly risk gauge** | Done | `utils/charts.py`, `app.py` | Added Plotly speedometer (`Pre-Diabetic + Diabetic` combined risk 0–100%) alongside Plotly probability bar chart with explanatory caption. Verified in `AppTest`. |
| **3. Healthy-range comparison** | Done | `utils/ranges.py`, `app.py` | Single config dict citing ADA 2024, WHO, NCEP ATP III / AHA (sex-specific HDL), Mayo Clinic / NHS (sex-specific Cr), MedlinePlus (VLDL — `# TODO`), and NHS (Urea — `# TODO`). Color-coded `Normal / Borderline / High` table verified via `pytest` and `AppTest`. |
| **4. Lifestyle tips by result** | Done | `utils/constants.py`, `app.py`, `utils/report.py` | Short, safe general tips (diet, activity, sleep, follow-up testing) with no medication/dosage/diagnosis claims, ending with `"Consult a doctor for personal advice."` Shown in UI and PDF. |
| **5. Sample patients (Healthy, Pre-Diabetic, Diabetic)** | Done | `utils/constants.py`, `app.py` | Selected 3 real rows from `data/cleaned_diabetes_data.csv` verified to be predicted accurately by **both** `final_model.pkl` and `screening_model.pkl` (Healthy: 100.0% / 86.5%; Pre-Diabetic: 99.8% / 76.3%; Diabetic: 100.0% / 100.0%). Verified via `AppTest` buttons. |
| **6. SHAP "Why this result?"** | Done | `utils/explain.py`, `app.py` | Installed `shap 0.54.1`; cached `shap.TreeExplainer` with `@st.cache_resource`; normalized multi-class `(1, n_features, n_classes)` output; renders SHAP waterfall plot + top 3 plain-language sentence. Verified via `pytest` and `AppTest` confirming `"SHAP TreeExplainer"` ran (not fallback). |
| **7. What-If simulator** | Done | `app.py` | Added expander with sliders for `BMI`, `Chol`, `TG`, `LDL`, `HDL`, and `HbA1c` (hidden in screening mode), live probability deltas (`pp`) vs original prediction, **Reset** button, and `"Illustration of model behavior only, not medical advice."` note. Verified via `AppTest` including Reset click. |
| **8. Two models (Full + Early screening without HbA1c)** | Done | `saved_models/screening_model.pkl`, `saved_models/screening_scaler.pkl`, `app.py` | Retrained RF without HbA1c on deduplicated dataset (`826` rows, 80/20 stratified `random_state=42`, `class_weight="balanced"`). Holdout metrics (`n=166`): Acc `0.9518`, Weighted F1 `0.9456`, ROC AUC `0.9889`, Pre-Diabetic Recall `0.3750` (3/8). Added sidebar selector, hides HbA1c input, displays lower-accuracy warning. Verified via `AppTest`. |
| **9. Session prediction history** | Done | `app.py` | Stored only in `st.session_state["history"]` (never persisted to disk/DB) with privacy caption, table view, CSV download, and **Clear history** button. Verified in `AppTest` (0 → 1 → 2 → 3 → 0 entries). |
| **10. Batch CSV prediction** | Done | `utils/batch.py`, `app.py` | Template CSV download, 2 MB upload limit, friendly errors (empty file, missing columns, non-numeric, missing values, >5000 rows), out-of-range warnings, SI/mg/dL conversion, results table with class + % probabilities + combined risk %, downloadable CSV. Verified via `pytest` (`test_batch_csv_validation_happy_and_error_paths`) and `AppTest`. |
| **11. Language option (English / Telugu / Hindi)** | Done | `utils/i18n.py`, `app.py` | Sidebar switcher with English fallback for missing keys; medical/feature terms kept in English. Verified live switching `en → te → hi → en` in `AppTest`. |
| **Quality — `st.tabs: Predict \| Batch \| History`** | Done | `app.py` | Clean tabbed layout with mobile CSS media queries. Verified via `AppTest` and HTTP check (`/_stcore/health` → `ok`, `/` → `200`). |
| **Testing — `pytest` unit tests** | Done | `tests/test_utils.py` | `9 passed, 0 failed` (`range classification`, `sex-specific HDL/Cr`, `unit roundtrip`, `label mapping`, `CSV validation`, `extreme input validation`, `PDF generation`, `SHAP shape normalization`, `i18n fallback`). |

### New Dependencies Added (`requirements.txt`)
- `plotly==7.2.0` (risk gauge & probability bar chart)
- `shap==0.54.1` (`TreeExplainer` waterfall plot)
- `fpdf2==2.9.0` (PDF report download)
- `pytest==9.2.0` (unit test suite)

### Skipped / Fallback Details
- **Non-Latin PDF font embedding:** Telugu and Hindi UI selections fall back to English inside the PDF report (with a visible note printed in both UI and PDF) because `fpdf2`'s core Helvetica font does not include Devanagari/Telugu glyphs or complex script shaping.
- **Browser screenshot capture:** Automated verification used `pytest`, `streamlit.testing.v1.AppTest`, and HTTP health checks; manual visual screenshots for `README.md` placeholders remain to be captured in a browser.

### Translations Needing Native-Speaker Review (`utils/i18n.py`)
All 46 keys under both **`te` (Telugu)** and **`hi` (Hindi)** dictionaries are machine-drafted and **need native-speaker review**:
- `hero_badge`, `hero_title`, `hero_subtitle`
- `sidebar_about`, `sidebar_desc`, `sidebar_how_to`, `sidebar_steps`, `sidebar_lang`, `sidebar_model`
- `model_full`, `model_screening`, `model_screening_note`
- `tab_predict`, `tab_batch`, `tab_history`
- `unit_system`, `sample_heading`, `sample_healthy`, `sample_prediabetic`, `sample_diabetic`
- `biometric_title`, `biometric_sub`, `labs_title`, `labs_sub`, `adv_title`, `adv_caption`, `hba1c_hidden`
- `btn_analyze`, `btn_download_pdf`
- `section_gauge`, `section_probs`, `probs_note`, `section_ranges`, `section_tips`, `section_shap`, `section_whatif`, `whatif_note`, `btn_reset`
- `batch_title`, `batch_desc`, `batch_template`, `batch_upload`, `batch_download`
- `history_title`, `history_privacy`, `history_empty`, `history_download`, `history_clear`
- `age_label`, `bmi_label`, `sex_label`, `male`, `female`, `class_non`, `class_pre`, `class_dia`, `pdf_lang_fallback_note`

### Known Limitations & Risks (Round 2)
- **`scikit-learn` / Python version split:** `final_model.pkl` was trained with `scikit-learn 1.5.2`, while `screening_model.pkl` and `*_dedup.pkl` were trained locally on Python `3.14.3` with `scikit-learn 1.8.0`. Standardize onto a single runtime before production deployment.
- **SHAP speed:** `TreeExplainer` runs on a 500-tree Random Forest (`max_depth=10`); cached with `@st.cache_resource`, first explanation per session may take a few seconds on slower CPUs.
- **PDF fonts:** Non-Latin UI languages (Telugu/Hindi) render PDFs in English with an explicit note.
- **Small Pre-Diabetic test set:** Only `40` unique Pre-Diabetic rows (`8` in holdout test set). For `screening_model.pkl` (without HbA1c), Pre-Diabetic recall is low (`3/8 = 37.5%` holdout, `~27.5%` 5-fold CV).
- **Lab-specific reference cutoffs:** `VLDL` and `Urea` thresholds are marked `# TODO` in `utils/ranges.py` because reference intervals vary across clinical laboratories.
