"""Internationalization dictionary for English (en), Telugu (te), and Hindi (hi).

Medical terms, lab abbreviations, and feature names (HbA1c, BMI, Chol, TG, HDL,
LDL, VLDL, Urea, Cr, mmol/L, mg/dL, µmol/L) are intentionally kept in English.
All Telugu and Hindi strings are machine-drafted and flagged in REPORT.md as
"needs native-speaker review".
"""
from __future__ import annotations

LANGUAGES = {
    "en": "English",
    "te": "తెలుగు (Telugu)",
    "hi": "हिन्दी (Hindi)",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "hero_badge": "Clinical Decision Support • ML Screening",
        "hero_title": "🩺 Diabetes Risk Screening Assistant",
        "hero_subtitle": (
            "Evaluate Non-Diabetic, Pre-Diabetic, and Diabetic risk profiles with unit-aware "
            "lab inputs, healthy-range checks, SHAP explainability, and downloadable reports."
        ),
        "sidebar_about": "About This App",
        "sidebar_desc": (
            "Estimates 3-class diabetes risk (Non-Diabetic, Pre-Diabetic, Diabetic) "
            "using a Random Forest model trained on patient lab profiles."
        ),
        "sidebar_how_to": "How to Use",
        "sidebar_steps": (
            "1. Select language, model, and lab unit system.\n"
            "2. Enter values or load a sample patient.\n"
            "3. Click Analyze & Screen to view risk gauge, ranges, SHAP drivers, and PDF report.\n"
            "4. Use Batch and History tabs for CSV screening and session tracking."
        ),
        "sidebar_lang": "Language",
        "sidebar_model": "Model Selection",
        "model_full": "Full Model (with HbA1c)",
        "model_screening": "Early Screening Model (without HbA1c)",
        "model_screening_note": (
            "Early screening model (without HbA1c) is less accurate — especially for Pre-Diabetic "
            "recall (~27.5% in 5-fold CV vs ~92.5% with HbA1c). Use only when HbA1c is unavailable."
        ),
        "tab_predict": "Predict",
        "tab_batch": "Batch",
        "tab_history": "History",
        "unit_system": "Laboratory Unit System",
        "sample_heading": "Quick-fill Sample Patients",
        "sample_healthy": "Healthy",
        "sample_prediabetic": "Pre-Diabetic",
        "sample_diabetic": "Diabetic",
        "biometric_title": "👤 Biometric Profile",
        "biometric_sub": "Core patient demographics & body composition",
        "labs_title": "🧪 Key Metabolic Labs",
        "labs_sub": "Primary glycemic & lipid screening markers",
        "adv_title": "🔬 Advanced Lab Inputs (Renal & Lipid Sub-Fractions)",
        "adv_caption": (
            "Pre-filled with training medians. Optional for the Full model (~2.2% importance); "
            "recommended for the Early Screening model (~24.6% importance)."
        ),
        "hba1c_hidden": "HbA1c input is hidden for the Early Screening model (without HbA1c).",
        "btn_analyze": "Analyze & Screen",
        "btn_download_pdf": "Download Report (PDF)",
        "section_gauge": "Risk Gauge",
        "section_probs": "Predicted Probabilities",
        "probs_note": (
            "Note: Predicted probabilities reflect raw Random Forest tree-vote proportions and are "
            "not calibrated clinical risk probabilities."
        ),
        "section_ranges": "Healthy-Range Comparison",
        "section_tips": "General Lifestyle Tips",
        "section_shap": "Why This Result? (SHAP)",
        "section_whatif": "What-If Simulator",
        "whatif_note": "Illustration of model behavior only, not medical advice.",
        "btn_reset": "Reset sliders",
        "batch_title": "Batch CSV Prediction",
        "batch_desc": "Upload a CSV file (max 2 MB) to screen multiple patient records at once.",
        "batch_template": "Download Template CSV",
        "batch_upload": "Upload patient CSV",
        "batch_download": "Download Batch Results (CSV)",
        "history_title": "Session Prediction History",
        "history_privacy": "Privacy: History is stored only in this browser session (st.session_state) and never written to disk or sent externally.",
        "history_empty": "No predictions recorded in this session yet.",
        "history_download": "Download History (CSV)",
        "history_clear": "Clear history",
        "age_label": "Age (years)",
        "bmi_label": "BMI (kg/m²)",
        "sex_label": "Biological Sex",
        "male": "Male",
        "female": "Female",
        "class_non": "Non-Diabetic",
        "class_pre": "Pre-Diabetic",
        "class_dia": "Diabetic",
        "pdf_lang_fallback_note": "Note: PDF report is generated in English for reliable Unicode font rendering.",
    },
    # All Telugu strings below: needs native-speaker review
    "te": {
        "hero_badge": "క్లినికల్ సపోర్ట్ • ML స్క్రీనింగ్",
        "hero_title": "🩺 డయాబెటిస్ రిస్క్ స్క్రీనింగ్ అసిస్టెంట్",
        "hero_subtitle": (
            "యూనిట్ ఎంపిక, ఆరోగ్య పరిధి పోలిక, SHAP వివరణ మరియు PDF రిపోర్ట్‌తో "
            "Non-Diabetic, Pre-Diabetic, Diabetic ప్రమాదాన్ని పరిశీలించండి."
        ),
        "sidebar_about": "ఈ యాప్ గురించి",
        "sidebar_desc": (
            "రోగి ల్యాబ్ వివరాల ఆధారంగా Random Forest మోడల్‌తో "
            "Non-Diabetic, Pre-Diabetic, Diabetic ప్రమాదాన్ని అంచనా వేస్తుంది."
        ),
        "sidebar_how_to": "ఉపయోగించే విధానం",
        "sidebar_steps": (
            "1. భాష, మోడల్ మరియు యూనిట్ విధానాన్ని ఎంచుకోండి.\n"
            "2. విలువలను నమోదు చేయండి లేదా నమూనా రోగిని లోడ్ చేయండి.\n"
            "3. ఫలితాలు, రిస్క్ గేజ్, SHAP మరియు PDF కోసం Analyze & Screen క్లిక్ చేయండి.\n"
            "4. CSV స్క్రీనింగ్ కోసం Batch, గత ఫలితాల కోసం History ట్యాబ్ వాడండి."
        ),
        "sidebar_lang": "భాష",
        "sidebar_model": "మోడల్ ఎంపిక",
        "model_full": "పూర్తి మోడల్ (HbA1c తో)",
        "model_screening": "ప్రాథమిక స్క్రీనింగ్ మోడల్ (HbA1c లేకుండా)",
        "model_screening_note": (
            "HbA1c లేని ప్రాథమిక స్క్రీనింగ్ మోడల్ ఖచ్చితత్వం తక్కువగా ఉంటుంది "
            "(Pre-Diabetic గుర్తింపు ~27.5%). HbA1c అందుబాటులో లేనప్పుడు మాత్రమే వాడండి."
        ),
        "tab_predict": "అంచనా",
        "tab_batch": "బ్యాచ్",
        "tab_history": "చరిత్ర",
        "unit_system": "ల్యాబ్ యూనిట్ విధానం",
        "sample_heading": "నమూనా రోగులు",
        "sample_healthy": "ఆరోగ్యవంతుడు",
        "sample_prediabetic": "Pre-Diabetic",
        "sample_diabetic": "Diabetic",
        "biometric_title": "👤 వ్యక్తిగత కొలతలు",
        "biometric_sub": "వయస్సు, BMI మరియు లింగం",
        "labs_title": "🧪 ప్రధాన ల్యాబ్ పరీక్షలు",
        "labs_sub": "గ్లైసెమిక్ మరియు లిపిడ్ వివరాలు",
        "adv_title": "🔬 అదనపు ల్యాబ్ విలువలు (Urea, Cr, HDL, LDL, VLDL)",
        "adv_caption": "సాధారణ సగటు విలువలతో ముందే నింపబడింది. HbA1c లేని మోడల్‌లో ఇవి అవసరం.",
        "hba1c_hidden": "ప్రాథమిక స్క్రీనింగ్ మోడల్‌లో HbA1c ఇన్‌పుట్ దాచబడింది.",
        "btn_analyze": "విశ్లేషించి అంచనా వేయి",
        "btn_download_pdf": "రిపోర్ట్ డౌన్‌లోడ్ (PDF)",
        "section_gauge": "రిస్క్ గేజ్",
        "section_probs": "అంచనా సంభావ్యతలు",
        "probs_note": "గమనిక: ఇవి కాలిబ్రేట్ చేయని Random Forest సంభావ్యతలు మాత్రమే.",
        "section_ranges": "ఆరోగ్య పరిధి పోలిక",
        "section_tips": "సాధారణ జీవనశైలి సూచనలు",
        "section_shap": "ఈ ఫలితం ఎందుకు? (SHAP)",
        "section_whatif": "What-If సిమ్యులేటర్",
        "whatif_note": "ఇది మోడల్ ప్రవర్తనను చూపించే ఉదాహరణ మాత్రమే, వైద్య సలహా కాదు.",
        "btn_reset": "స్లైడర్లను రీసెట్ చేయి",
        "batch_title": "బ్యాచ్ CSV అంచనా",
        "batch_desc": "ఒకేసారి అనేక రికార్డులను పరిశీలించడానికి CSV ఫైల్ (గరిష్టం 2 MB) అప్‌లోడ్ చేయండి.",
        "batch_template": "టెంప్లేట్ CSV డౌన్‌లోడ్",
        "batch_upload": "రోగుల CSV అప్‌లోడ్ చేయండి",
        "batch_download": "బ్యాచ్ ఫలితాలు డౌన్‌లోడ్ (CSV)",
        "history_title": "సెషన్ అంచనా చరిత్ర",
        "history_privacy": "గోప్యత: ఈ చరిత్ర ఈ సెషన్‌లో (st.session_state) మాత్రమే ఉంటుంది, ఎక్కడా సేవ్ చేయబడదు.",
        "history_empty": "ఈ సెషన్‌లో ఇంకా అంచనాలు లేవు.",
        "history_download": "చరిత్ర డౌన్‌లోడ్ (CSV)",
        "history_clear": "చరిత్రను క్లియర్ చేయి",
        "age_label": "వయస్సు (సంవత్సరాలు)",
        "bmi_label": "BMI (kg/m²)",
        "sex_label": "లింగం",
        "male": "పురుషుడు",
        "female": "స్త్రీ",
        "class_non": "Non-Diabetic",
        "class_pre": "Pre-Diabetic",
        "class_dia": "Diabetic",
        "pdf_lang_fallback_note": "గమనిక: ఫాంట్ మద్దతు కోసం PDF రిపోర్ట్ ఆంగ్లంలో రూపొందించబడింది.",
    },
    # All Hindi strings below: needs native-speaker review
    "hi": {
        "hero_badge": "क्लिनिकल निर्णय सहायता • ML स्क्रीनिंग",
        "hero_title": "🩺 डायबिटीज़ जोखिम स्क्रीनिंग सहायक",
        "hero_subtitle": (
            "यूनिट चयन, सामान्य-सीमा तुलना, SHAP व्याख्या और PDF रिपोर्ट के साथ "
            "Non-Diabetic, Pre-Diabetic और Diabetic जोखिम की जाँच करें।"
        ),
        "sidebar_about": "इस ऐप के बारे में",
        "sidebar_desc": (
            "मरीज़ के लैब डेटा के आधार पर Random Forest मॉडल से "
            "Non-Diabetic, Pre-Diabetic और Diabetic जोखिम का अनुमान लगाता है।"
        ),
        "sidebar_how_to": "उपयोग कैसे करें",
        "sidebar_steps": (
            "1. भाषा, मॉडल और यूनिट सिस्टम चुनें।\n"
            "2. मान दर्ज करें या नमूना रोगी लोड करें।\n"
            "3. रिस्क गेज, रेंज, SHAP और PDF के लिए Analyze & Screen दबाएँ।\n"
            "4. CSV स्क्रीनिंग के लिए Batch और सत्र रिकॉर्ड के लिए History टैब देखें।"
        ),
        "sidebar_lang": "भाषा",
        "sidebar_model": "मॉडल चयन",
        "model_full": "पूर्ण मॉडल (HbA1c सहित)",
        "model_screening": "प्रारंभिक स्क्रीनिंग मॉडल (HbA1c के बिना)",
        "model_screening_note": (
            "HbA1c के बिना स्क्रीनिंग मॉडल की सटीकता कम है "
            "(Pre-Diabetic रिकॉल ~27.5%)। इसे केवल तब उपयोग करें जब HbA1c उपलब्ध न हो।"
        ),
        "tab_predict": "अनुमान",
        "tab_batch": "बैच",
        "tab_history": "इतिहास",
        "unit_system": "लैब यूनिट सिस्टम",
        "sample_heading": "नमूना रोगी",
        "sample_healthy": "स्वस्थ",
        "sample_prediabetic": "Pre-Diabetic",
        "sample_diabetic": "Diabetic",
        "biometric_title": "👤 बायोमेट्रिक विवरण",
        "biometric_sub": "आयु, BMI और लिंग",
        "labs_title": "🧪 प्रमुख लैब परिणाम",
        "labs_sub": "ग्लाइसेमिक और लिपिड जाँच",
        "adv_title": "🔬 अतिरिक्त लैब मान (Urea, Cr, HDL, LDL, VLDL)",
        "adv_caption": "प्रशिक्षण माध्य मानों से पहले भरा गया। HbA1c रहित मॉडल में इनकी सिफ़ारिश है।",
        "hba1c_hidden": "प्रारंभिक स्क्रीनिंग मॉडल में HbA1c इनपुट छिपा हुआ है।",
        "btn_analyze": "विश्लेषण करें",
        "btn_download_pdf": "रिपोर्ट डाउनलोड करें (PDF)",
        "section_gauge": "जोखिम गेज",
        "section_probs": "अनुमानित संभावनाएँ",
        "probs_note": "नोट: ये बिना कैलिब्रेशन वाली Random Forest संभावनाएँ हैं।",
        "section_ranges": "स्वस्थ सीमा तुलना",
        "section_tips": "सामान्य जीवनशैली सुझाव",
        "section_shap": "यह परिणाम क्यों? (SHAP)",
        "section_whatif": "What-If सिम्युलेटर",
        "whatif_note": "यह केवल मॉडल व्यवहार का उदाहरण है, चिकित्सीय सलाह नहीं।",
        "btn_reset": "स्लाइडर रीसेट करें",
        "batch_title": "बैच CSV अनुमान",
        "batch_desc": "एक साथ कई रोगियों की जाँच के लिए CSV फ़ाइल (अधिकतम 2 MB) अपलोड करें।",
        "batch_template": "टेम्पलेट CSV डाउनलोड करें",
        "batch_upload": "रोगी CSV अपलोड करें",
        "batch_download": "बैच परिणाम डाउनलोड करें (CSV)",
        "history_title": "सत्र अनुमान इतिहास",
        "history_privacy": "गोपनीयता: इतिहास केवल इस सत्र (st.session_state) में रहता है और कहीं सेव नहीं किया जाता।",
        "history_empty": "इस सत्र में अभी कोई अनुमान दर्ज नहीं है।",
        "history_download": "इतिहास डाउनलोड करें (CSV)",
        "history_clear": "इतिहास साफ़ करें",
        "age_label": "आयु (वर्ष)",
        "bmi_label": "BMI (kg/m²)",
        "sex_label": "लिंग",
        "male": "पुरुष",
        "female": "महिला",
        "class_non": "Non-Diabetic",
        "class_pre": "Pre-Diabetic",
        "class_dia": "Diabetic",
        "pdf_lang_fallback_note": "नोट: फ़ॉन्ट समर्थन के लिए PDF रिपोर्ट अंग्रेज़ी में बनाई गई है।",
    },
}


def t(key: str, lang: str = "en") -> str:
    """Translate key into lang, falling back to English if missing."""
    return TRANSLATIONS.get(lang, {}).get(key) or TRANSLATIONS["en"].get(key, key)
