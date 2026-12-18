# Diabetes Risk Screening Assistant

A modular Streamlit web application that estimates 3-class diabetes risk (**Non-Diabetic**, **Pre-Diabetic**, **Diabetic**) using Random Forest classifiers, unit-aware lab inputs, SHAP explainability, batch CSV screening, and downloadable PDF reports.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57.0-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-Not%20Set-lightgrey)
<!-- TODO: update license badge after adding a LICENSE file -->

---

## Live Demo

<!-- TODO: add live demo link after deployment -->
> Live deployment URL pending. Run the app locally using the [Installation and Usage](#installation-and-usage) steps below.

---

## Screenshots

### Predict Tab (Main Interface)
![Diabetes Risk Screening Assistant — Predict Tab](images/HomePage.png)
*Main Predict tab showing the hero banner, `Predict | Batch | History` navigation, `mmol/L` vs `mg/dL` unit toggle, one-click sample patient buttons, and Biometric & Metabolic Lab input cards.*

### Batch CSV Screening Tab
![Batch CSV Prediction Tab](images/New%20Data%20add.png)
*Batch tab with unit selector, required column list, downloadable template CSV button, and file uploader (2 MB app-side limit).*

### Session Prediction History Tab
![Session Prediction History Tab](images/History.png)
*History tab displaying session-only predictions stored in `st.session_state`, with a privacy note, CSV export, and Clear history button.*

<!-- TODO: add screenshot of prediction result card, Plotly risk gauge, healthy-range table, SHAP waterfall plot, and What-If simulator -->

---

## Problem and Motivation

Diabetes is frequently detected only after prolonged elevated blood glucose leads to preventable complications. Clinical labs already collect routine metabolic, lipid, and renal markers alongside biometrics such as age and BMI. This project explores whether a multi-class machine learning pipeline can turn those routine lab values into an interpretable screening tool that highlights **Non-Diabetic**, **Pre-Diabetic**, and **Diabetic** patterns while clearly explaining what drove each prediction.

---

## Features

- **Tabbed Interface (`Predict | Batch | History`):** Clean, responsive layout with custom light/dark-adaptive medical theme (`.streamlit/config.toml` + custom CSS).
- **Two Screening Models:** Switch in the sidebar between the **Full Model (with HbA1c)** (`saved_models/final_model.pkl`) and the **Early Screening Model (without HbA1c)** (`saved_models/screening_model.pkl`, trained on deduplicated data with `class_weight="balanced"`). The HbA1c input is automatically hidden in screening mode.
- **Unit Toggle & Auto-Conversion:** Choose SI (`mmol/L`, `µmol/L`, `%`) or US conventional (`mg/dL`) units; inputs are converted to model-native SI units before scaling and prediction across single, what-if, batch, and PDF outputs.
- **Quick-Fill Sample Patients:** One-click **Healthy**, **Pre-Diabetic**, and **Diabetic** buttons loaded from verified rows in `data/cleaned_diabetes_data.csv` where both models predict the expected class.
- **Input Validation & Clinical Sanity Checks:** Flags implausible HbA1c values (`<3.5%` or `>15.0%`), ADA threshold context (`5.7%–6.4%`, `≥6.5%`), out-of-range age/BMI, lipid inconsistencies (`HDL + LDL > Chol`), zero values, and elevated renal markers.
- **Color-Coded Result Card & Plotly Risk Gauge:** Displays predicted class, risk tier badge, percentage probabilities, and a Plotly speedometer gauge representing combined `Pre-Diabetic + Diabetic` probability (`0–100%`), plus an explicit uncalibrated-probabilities note.
- **Healthy-Range Comparison Table:** Compares each input to reference intervals (`Normal / Borderline / High`) citing ADA 2024, WHO, NCEP ATP III / AHA (sex-specific HDL), Mayo Clinic / NHS (sex-specific Creatinine), MedlinePlus (`VLDL`), and NHS (`Urea`).
- **General Lifestyle Tips:** Safe, non-diagnostic diet, activity, sleep, and follow-up testing tips tailored to the predicted class, ending with `"Consult a doctor for personal advice."`
- **SHAP Explainability ("Why This Result?"):** Cached `shap.TreeExplainer` waterfall plot for the predicted class plus a plain-language sentence naming the top 3 contributing features (with an automatic Random Forest tree-path decomposition fallback).
- **What-If Simulator:** Expandable sliders for modifiable factors (`BMI`, `Chol`, `TG`, `LDL`, `HDL`, and `HbA1c` in Full mode) showing live probability deltas in percentage points (`pp`) against the original prediction, with a **Reset** button.
- **Downloadable PDF Report (`fpdf2`):** Exports date/time, model used, inputs with units, predicted class, probabilities, risk score, healthy-range table, lifestyle tips, and screening disclaimer (English fallback with notice when non-Latin UI languages are active).
- **Batch CSV Prediction:** Downloadable template CSV, file upload validation (2 MB / 5,000-row limit, required columns, numeric/missing checks, range warnings), results table with predicted class and probabilities, and CSV download.
- **Session Prediction History:** In-memory `st.session_state` log of predictions with timestamp, model, inputs, risk %, and probabilities, plus CSV download and **Clear history** button.
- **Multi-Language Sidebar Selector:** English, Telugu (`తెలుగు`), and Hindi (`हिन्दी`) UI translations in `utils/i18n.py` with English fallback; medical/feature names remain in English.
- **Dynamic Label Mapping & Caching:** Uses `model.classes_` + `saved_models/label_encoder.pkl` instead of hardcoded label dicts, and caches model, scaler, and SHAP explainer loading via `@st.cache_resource`.

---

## Dataset

- **Source:** [Dataset of Diabetes — Mendeley Data](https://data.mendeley.com/datasets/wj9rwkp9c2/1)
- **Raw size:** `1,000` rows, `14` columns (`ID`, `No_Pation`, `Gender`, 10 numeric features, `CLASS`).
- **Cleaned size (`data/cleaned_diabetes_data.csv`):** `1,000` rows, `12` columns (after dropping `ID` and `No_Pation`, uppercasing `Gender`, and stripping whitespace from `CLASS`).
- **Deduplicated size:** **`826` unique rows** (`174` exact duplicate rows removed; `169` duplicates already existed after dropping `ID` and `No_Pation`, plus `5` after string normalization).

### Feature Reference (Exact Model Input Order)

| # | Feature | Description | Model Native Unit | US Toggle Conversion |
|---:|---|---|---|---|
| 1 | `AGE` | Patient age | years | — |
| 2 | `Urea` | Blood urea *(not BUN)* | mmol/L | `mg/dL ÷ 6.006` |
| 3 | `Cr` | Serum creatinine | µmol/L | `mg/dL × 88.4` |
| 4 | `HbA1c` | Glycated hemoglobin *(excluded in screening model)* | % | — |
| 5 | `Chol` | Total cholesterol | mmol/L | `mg/dL ÷ 38.67` |
| 6 | `TG` | Triglycerides | mmol/L | `mg/dL ÷ 88.57` |
| 7 | `HDL` | High-density lipoprotein cholesterol | mmol/L | `mg/dL ÷ 38.67` |
| 8 | `LDL` | Low-density lipoprotein cholesterol | mmol/L | `mg/dL ÷ 38.67` |
| 9 | `VLDL` | Very low-density lipoprotein cholesterol | mmol/L | `mg/dL ÷ 38.67` |
| 10 | `BMI` | Body mass index | kg/m² | — |
| 11 | `Gender_M` | Binary sex indicator (`1` = Male, `0` = Female) | 0 / 1 | — |

### Target Classes and Distribution

| Encoded Label | Raw Code | Class Name | Cleaned (`n=1,000`) | Deduplicated (`n=826`) |
|---:|:---:|---|---:|---:|
| `0` | `N` | Non-Diabetic | 103 (10.3%) | 96 (11.6%) |
| `1` | `P` | Pre-Diabetic | 53 (5.3%) | 40 (4.8%) |
| `2` | `Y` | Diabetic | 844 (84.4%) | 690 (83.5%) |

### Preprocessing Steps
1. Drop identifier columns (`ID`, `No_Pation`).
2. Normalize `Gender` to uppercase and strip whitespace from `CLASS`.
3. One-hot encode `Gender` → `Gender_M` (drop `Gender_F`).
4. Encode `CLASS` via `LabelEncoder` (`N → 0`, `P → 1`, `Y → 2`), saved to `saved_models/label_encoder.pkl`.
5. Stratified 80/20 train/test split (`random_state=42`) and `StandardScaler` fit on training data only.
6. For the deduplicated audit and `screening_model.pkl`, exact duplicates were removed **before** splitting (`660` train / `166` test).

---

## Methodology

1. **Cleaning & EDA (`notebooks/DataPreprocessing&EDA.ipynb`):** Inspected missing values, duplicate counts, class imbalance, distributions, boxplots by class, and feature correlations.
2. **Feature Engineering (`notebooks/Feature Engineering & Preprocessing.ipynb`):** Binary-encoded `Gender_M`, encoded `CLASS` with `LabelEncoder`, performed stratified 80/20 split, and standardized features with `StandardScaler`.
3. **Modeling & Tuning (`notebooks/Model_Training_Tuning_&_Evaluation.ipynb`):** Benchmarked 6 classifiers (Logistic Regression, Decision Tree, Random Forest, Gradient Boost, SVC, KNeighborsClassifier), then tuned the top 3 using `RandomizedSearchCV` (`n_iter=20`, `cv=3`). Selected **Random Forest** (`n_estimators=500`, `max_depth=10`, `max_features=8`, `min_samples_split=2`, `random_state=42`) as `final_model.pkl`.
4. **Leak-Free Audit & Early Screening Model (`REPORT.md`):** Audited exact duplicate leakage (`51/200` original test rows overlapped with `X_train`), ran 5-fold Stratified CV on the `826` unique rows, and trained `saved_models/screening_model.pkl` (no `HbA1c`, `class_weight="balanced"`).

---

## Results

### Baseline & Tuned Model Comparison (Original Notebook Split, `n=200`)

> **Important audit note:** The original split contained `51/200` (25.5%) exact test rows also present in `X_train`. See the deduplicated 5-fold CV and holdout tables below for leak-free evaluation.

| Model | Stage | Test Accuracy | Weighted F1 | Test ROC AUC |
|---|---|---:|---:|---:|
| **Random Forest** | Untuned baseline | 0.9950 | 0.9949 | 0.9996 |
| **Gradient Boost** | Untuned baseline | 0.9950 | 0.9949 | 0.9969 |
| **Decision Tree** | Untuned baseline | 0.9900 | 0.9898 | 0.9677 |
| **SVC (RBF)** | Untuned baseline | 0.9600 | 0.9563 | 0.9935 |
| **KNeighborsClassifier** | Untuned baseline | 0.9450 | 0.9438 | 0.9768 |
| **Logistic Regression** | Untuned baseline | 0.9450 | 0.9335 | 0.9901 |
| **Random Forest (`final_model.pkl`)** | Tuned (`RandomizedSearchCV`) | **0.9900** | **0.9898** | **0.9992** |
| **Gradient Boost** | Tuned (`RandomizedSearchCV`) | 0.9900 | 0.9898 | 0.9967 |
| **SVC** | Tuned (`RandomizedSearchCV`) | 0.9550 | 0.9523 | 0.9922 |

### Deduplicated 5-Fold Stratified CV & Full vs. Early Screening Comparison (`n=826`)

| Model / Evaluation | Accuracy | Weighted F1 | Macro F1 | ROC AUC (OVR) | Pre-Diabetic Recall |
|---|---:|---:|---:|---:|---:|
| **5-Fold CV** — Full, unbalanced (orig hyperparams) | 0.9867 ± 0.0089 | 0.9867 ± 0.0089 | 0.9730 ± 0.0199 | 0.9982 ± 0.0019 | 0.9500 ± 0.0612 |
| **5-Fold CV** — Full, `class_weight="balanced"` | 0.9830 ± 0.0071 | 0.9828 ± 0.0073 | 0.9636 ± 0.0147 | 0.9981 ± 0.0023 | 0.9250 ± 0.0612 |
| **5-Fold CV** — No-HbA1c, `class_weight="balanced"` | 0.9310 ± 0.0223 | 0.9237 ± 0.0242 | 0.7099 ± 0.0876 | 0.9815 ± 0.0109 | 0.2750 ± 0.1458 |
| **5-Fold CV** — No-HbA1c, `balanced_subsample` + `sqrt` | 0.9358 ± 0.0195 | 0.9308 ± 0.0187 | 0.7382 ± 0.0578 | 0.9811 ± 0.0128 | 0.3250 ± 0.1000 |
| **Holdout (`n=166`)** — `rf_balanced_dedup.pkl` (Full) | 0.9880 | 0.9877 | 0.9664 | 1.0000 | 0.8750 (7/8) |
| **Holdout (`n=166`)** — `screening_model.pkl` (No HbA1c) | 0.9518 | 0.9456 | 0.7987 | 0.9889 | 0.3750 (3/8) |

### Per-Class Holdout Metrics & Confusion Matrices

**`final_model.pkl` on Original Test Set (`n=200`):**

```text
Actual \ Pred   Non-Diabetic  Pre-Diabetic  Diabetic
Non-Diabetic          20            0           1
Pre-Diabetic           0            9           1
Diabetic               0            0         169
```

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Non-Diabetic (`0`) | 1.0000 | 0.9524 | 0.9756 | 21 |
| Pre-Diabetic (`1`) | 1.0000 | 0.9000 | 0.9474 | 10 |
| Diabetic (`2`) | 0.9883 | 1.0000 | 0.9941 | 169 |

**`screening_model.pkl` (No HbA1c, balanced) on Deduplicated Holdout (`n=166`):**

```text
Actual \ Pred   Non-Diabetic  Pre-Diabetic  Diabetic
Non-Diabetic          17            0           2
Pre-Diabetic           2            3           3
Diabetic               1            0         138
```

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Non-Diabetic (`0`) | 0.8500 | 0.8947 | 0.8718 | 19 |
| Pre-Diabetic (`1`) | 1.0000 | 0.3750 | 0.5455 | 8 |
| Diabetic (`2`) | 0.9650 | 0.9928 | 0.9787 | 139 |

<!-- TODO: add exported confusion matrix heatmap image(s) to images/ -->

---

## Key Insights from EDA

1. **HbA1c nearly separates the three classes by itself** (from `notebooks/DataPreprocessing&EDA.ipynb`, Cell 27):

| Class | Count | Mean HbA1c (%) | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| Non-Diabetic (`N`) | 103 | 4.56 | 0.92 | 0.9 | 4.9 | 5.6 |
| Pre-Diabetic (`P`) | 53 | 6.00 | 0.19 | 5.7 | 6.0 | 6.4 |
| Diabetic (`Y`) | 844 | 8.88 | 2.26 | 2.0 | 8.8 | 16.0 |

2. **Severe class imbalance:** `Pre-Diabetic` accounts for only `5.3%` (`4.8%` after deduplication), so accuracy alone hides minority-class errors (as seen in the Logistic Regression baseline where Pre-Diabetic recall was `0.20` and in the No-HbA1c CV where recall dropped to `0.2750 ± 0.1458`).
3. **Feature dominance:** In the deduplicated balanced Full Random Forest, `HbA1c` accounts for `74.8%` of total importance, followed by `BMI` (`11.2%`) and `AGE` (`8.9%`). Removing `HbA1c` shifts importance to `BMI` (`38.0%`), `AGE` (`20.0%`), and `Chol` (`10.0%`).
4. **Correlation observation:** `Urea` and `Cr` show strong positive correlation (`0.62`, noted in the EDA notebook), which is clinically expected for kidney function markers.

<!-- TODO: add HbA1c boxplot image exported from notebooks/DataPreprocessing&EDA.ipynb -->

---

## Limitations

> **This is a screening aid, not a medical diagnosis.**

- **Small, single-source dataset:** Based on 1,000 Iraqi medical records (`826` unique after deduplication), with only `40` unique Pre-Diabetic samples (`8` in a 20% holdout — one misclassified case moves recall by `12.5` percentage points).
- **Target circularity with HbA1c:** Because clinical diagnosis of diabetes relies on HbA1c (`≥6.5%`), the Non-Diabetic (`≤5.6%`) and Pre-Diabetic (`5.7%–6.4%`) labels in this dataset align directly with HbA1c thresholds.
- **Lower sensitivity without HbA1c:** The Early Screening model (`screening_model.pkl`) struggles to separate Pre-Diabetic cases (`27.5%` 5-fold CV recall) and should only be used for exploratory comparison when HbA1c is unavailable.
- **Uncalibrated probabilities:** Displayed percentages represent raw Random Forest tree-vote proportions, not calibrated clinical risk probabilities.
- **Not clinically validated:** External multi-center validation and prospective clinical review have not been performed.
- **Version & font caveats:** `final_model.pkl` was trained under `scikit-learn 1.5.2`, whereas `screening_model.pkl` and `*_dedup.pkl` were trained locally on Python `3.14.3` with `scikit-learn 1.8.0`. PDF exports for Telugu/Hindi fall back to English for reliable font rendering; all Telugu/Hindi UI strings in `utils/i18n.py` await native-speaker review.

---

## Project Structure

```text
Diabetes_Prediction/
├── .streamlit/
│   └── config.toml                 # Streamlit medical theme colors & font
├── data/
│   ├── Dataset_of_Diabetes.csv     # Raw Mendeley dataset (1,000 rows, 14 cols)
│   └── cleaned_diabetes_data.csv   # Cleaned dataset (1,000 rows, 12 cols)
├── images/
│   ├── HomePage.png                # Predict tab screenshot
│   ├── New Data add.png            # Batch CSV tab screenshot
│   └── History.png                 # Session History tab screenshot
├── notebooks/
│   ├── DataPreprocessing&EDA.ipynb
│   ├── Feature Engineering & Preprocessing.ipynb
│   └── Model_Training_Tuning_&_Evaluation.ipynb
├── saved_models/
│   ├── final_model.pkl             # Primary tuned Random Forest (with HbA1c)
│   ├── scaler.pkl                  # StandardScaler for final_model.pkl
│   ├── screening_model.pkl         # Early Screening RF (no HbA1c, balanced)
│   ├── screening_scaler.pkl        # StandardScaler for screening_model.pkl
│   ├── label_encoder.pkl           # Saved LabelEncoder (N=0, P=1, Y=2)
│   ├── rf_balanced_dedup.pkl       # Deduplicated balanced RF (with HbA1c)
│   ├── scaler_dedup.pkl            # StandardScaler for rf_balanced_dedup.pkl
│   ├── rf_no_hba1c_dedup.pkl       # Deduplicated balanced RF (no HbA1c)
│   ├── scaler_no_hba1c_dedup.pkl   # StandardScaler for rf_no_hba1c_dedup.pkl
│   └── X_train/X_test/y_train/y_test*.pkl  # Saved original notebook splits
├── tests/
│   └── test_utils.py               # Pytest unit tests (9 tests)
├── utils/
│   ├── __init__.py
│   ├── batch.py                    # CSV template & batch validation
│   ├── charts.py                   # Plotly risk gauge & probability bar chart
│   ├── constants.py                # Feature order, conversions, samples, tips
│   ├── explain.py                  # Cached SHAP TreeExplainer & waterfall plot
│   ├── i18n.py                     # English / Telugu / Hindi UI dictionary
│   ├── ranges.py                   # Reference range config & classifier
│   └── report.py                   # fpdf2 PDF report generator
├── app.py                          # Main Streamlit application entry point
├── requirements.txt                # Pinned Python package versions
├── REPORT.md                       # Audit report, metrics & review checklist
└── README.md                       # Project documentation
```

---

## Installation and Usage

```bash
# 1. Clone the repository
git clone https://github.com/Hasini291/Diabetes_Prediction.git
cd Diabetes_Prediction

# 2. Create and activate a virtual environment
# Windows (PowerShell)
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

If the browser does not open automatically, visit `http://localhost:8501`.

> **Runtime Note:** `saved_models/final_model.pkl` was trained with `scikit-learn==1.5.2` (Python `3.11` or `3.12` recommended). Local Round 2 verification ran on Python `3.14.3` with `scikit-learn==1.8.0` (used for `screening_model.pkl`). See `requirements.txt` and `REPORT.md` for details.

To run the unit tests:

```bash
python -m pytest tests/test_utils.py -v
```

---

## How to Use the App

1. **Choose Language, Model & Units:** Select **English / Telugu / Hindi** and **Full Model (with HbA1c)** or **Early Screening Model (without HbA1c)** in the sidebar, then choose **`mmol/L & µmol/L (SI)`** or **`mg/dL (US Conventional)`** at the top of the **Predict** tab. *(For `Urea` in `mg/dL`, enter blood urea — if your report lists BUN, multiply `BUN × 2.14` first.)*
2. **Enter Lab Values or Load a Sample:** Fill in biometrics (`AGE`, `BMI`, `Sex`) and metabolic labs (`HbA1c`, `Chol`, `TG`), expand **Advanced Lab Inputs** for `Urea`, `Cr`, `HDL`, `LDL`, and `VLDL` (or click **Healthy / Pre-Diabetic / Diabetic** to auto-fill sample profiles).
3. **Review Results & Export PDF:** Click **Analyze & Screen** to view the color-coded result card, Plotly risk gauge, predicted probabilities, healthy-range table, lifestyle tips, SHAP waterfall chart, and **What-If Simulator**, then optionally click **Download Report (PDF)**.
4. **Batch CSV & History:** Open the **Batch** tab to download the template CSV, upload a CSV (max 2 MB, exact column names matching the selected model and unit system), validate rows, and download batch predictions. Open **History** to review, export, or clear predictions made during the current session.

---

## Tech Stack

| Category | Library | Pinned Version (`requirements.txt`) |
|---|---|---|
| Web Framework | `streamlit` | `1.57.0` |
| Data Processing | `pandas` | `3.0.2` |
| Numerical Computing | `numpy` | `2.4.4` |
| Machine Learning | `scikit-learn` | `1.5.2` *(note: `screening_model.pkl` trained on `1.8.0`)* |
| Serialization | `joblib` | `1.5.3` |
| Interactive Charts | `plotly` | `7.2.0` |
| Static Plotting | `matplotlib` | `3.10.9` |
| Explainability | `shap` | `0.54.1` |
| PDF Generation | `fpdf2` | `2.9.0` |
| Testing | `pytest` | `9.2.0` |

---

## Future Work

- Standardize all saved models (`final_model.pkl`, `screening_model.pkl`, and scalers) onto a single pinned `scikit-learn` version and Python runtime.
- Validate and calibrate predicted probabilities on a larger, multi-center cohort with more Pre-Diabetic records.
- Embed Unicode Indic fonts (with HarfBuzz shaping) so Telugu and Hindi PDF reports render natively without English fallback.
- Have native speakers review all Telugu and Hindi translations in `utils/i18n.py`.
- Confirm lab-specific `VLDL` and `Urea` reference cutoffs marked `TODO` in `utils/ranges.py`.
- Add confusion matrix and EDA boxplot figures to `images/` and deploy a public Streamlit Community Cloud demo.

---

## Data Privacy Note

No patient inputs or prediction results are saved to disk, written to a database, or transmitted to any external service. Session prediction history lives solely in browser memory (`st.session_state`) and is discarded when the session ends or when **Clear history** is clicked.

---

## License, Author, and Contact

- **License:** <!-- TODO: add LICENSE file --> Not yet specified.
- **Author:** Built by **Hasini Kothamasu**
  - GitHub: [github.com/Hasini291](https://github.com/Hasini291)
  - Repository: [github.com/Hasini291/Diabetes_Prediction](https://github.com/Hasini291/Diabetes_Prediction)
  - LinkedIn: [linkedin.com/in/hasini-kothamasu-a616bb314](https://www.linkedin.com/in/hasini-kothamasu-a616bb314)
- **Dataset Credit:** [Dataset of Diabetes](https://data.mendeley.com/datasets/wj9rwkp9c2/1) (Mendeley Data).

Thank you for checking out this project — feedback, issues, and suggestions are welcome!
