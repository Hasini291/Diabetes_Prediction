"""PDF report generation using fpdf2.

Non-Latin UI languages (Telugu, Hindi) fall back cleanly to English text inside
the PDF so core PDF fonts render reliably without missing glyphs or shaping issues;
a clear note is printed inside the PDF when fallback occurs.
"""
from __future__ import annotations

from datetime import datetime
from fpdf import FPDF

from utils.constants import LIFESTYLE_FOOTER, LIFESTYLE_TIPS, is_mgdl_unit
from utils.ranges import build_range_comparison_rows


def _latin1_safe(text: str) -> str:
    """Normalize punctuation/units to Latin-1-safe characters for core Helvetica font."""
    replacements = {
        "µ": "u",
        "²": "2",
        "≥": ">=",
        "≤": "<=",
        "–": "-",
        "—": "-",
        "•": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", "replace").decode("latin-1")


class _ScreeningPDF(FPDF):
    def header(self):
        self.set_fill_color(15, 118, 110)
        self.rect(0, 0, 210, 20, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 14)
        self.set_xy(12, 6)
        self.cell(0, 8, "Diabetes Risk Screening Report")
        self.set_text_color(15, 23, 42)
        self.ln(18)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            8,
            f"This is a screening aid, not a medical diagnosis. | Page {self.page_no()}",
            align="C",
        )


def build_pdf_report(
    *,
    si_inputs: dict,
    sex: str,
    unit_system: str,
    model_label: str,
    predicted_label: str,
    class_names: list[str],
    probabilities: list[float],
    risk_score_pct: float,
    include_hba1c: bool = True,
    ui_lang: str = "en",
) -> bytes:
    """Generate a PDF summary report and return raw PDF bytes."""
    pdf = _ScreeningPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(0, 6, _latin1_safe(f"Generated: {ts_str}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, _latin1_safe(f"Model: {model_label}"), new_x="LMARGIN", new_y="NEXT")
    unit_text = "mg/dL (US Conventional)" if is_mgdl_unit(unit_system) else "mmol/L & umol/L (SI)"
    pdf.cell(0, 6, _latin1_safe(f"Display Units: {unit_text} | Age: {int(si_inputs['AGE'])} yrs | Sex: {sex}"), new_x="LMARGIN", new_y="NEXT")
    if ui_lang != "en":
        pdf.set_text_color(180, 83, 9)
        pdf.cell(
            0,
            6,
            _latin1_safe("Note: Report generated in English for reliable PDF font rendering."),
            new_x="LMARGIN",
            new_y="NEXT",
        )
    pdf.ln(3)

    # Prediction summary box
    accent_map = {
        "Non-Diabetic": (15, 118, 110),
        "Pre-Diabetic": (217, 119, 6),
        "Diabetic": (220, 38, 38),
    }
    r, g, b = accent_map.get(predicted_label, (15, 118, 110))
    pdf.set_fill_color(244, 248, 251)
    pdf.set_draw_color(r, g, b)
    pdf.set_line_width(0.6)
    box_y = pdf.get_y()
    pdf.rect(10, box_y, 190, 26, "DF")
    pdf.set_xy(14, box_y + 4)
    pdf.set_text_color(r, g, b)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(120, 8, _latin1_safe(f"Predicted Class: {predicted_label}"))
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(62, 8, _latin1_safe(f"Risk Score: {risk_score_pct:.1f}%"), align="R", new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(14)
    pdf.set_text_color(51, 65, 85)
    pdf.set_font("Helvetica", "", 9.5)
    prob_line = "   |   ".join(
        f"{name}: {float(p) * 100.0:.1f}%" for name, p in zip(class_names, probabilities)
    )
    pdf.cell(0, 7, _latin1_safe(f"Predicted Probabilities (uncalibrated): {prob_line}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.cell(0, 5, "Combined Risk Score = Pre-Diabetic + Diabetic predicted probability.", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    # Healthy-range comparison table
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 7, "Input Values & Healthy-Range Comparison", new_x="LMARGIN", new_y="NEXT")

    rows = build_range_comparison_rows(si_inputs, sex=sex, unit_system=unit_system, include_hba1c=include_hba1c)
    col_w = [44, 34, 80, 32]
    headers = ["Marker", "Your Value", "Healthy Reference", "Status"]
    pdf.set_fill_color(226, 232, 240)
    pdf.set_font("Helvetica", "B", 9.5)
    for w, h in zip(col_w, headers):
        pdf.cell(w, 7, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    status_colors = {
        "Normal": (15, 118, 110),
        "Borderline": (180, 83, 9),
        "High": (185, 28, 28),
    }
    for row in rows:
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w[0], 6.5, _latin1_safe(row["Marker"]), border=1)
        pdf.cell(col_w[1], 6.5, _latin1_safe(row["Your Value"]), border=1)
        pdf.cell(col_w[2], 6.5, _latin1_safe(row["Healthy Range"]), border=1)
        sr, sg, sb = status_colors.get(row["Status"], (15, 23, 42))
        pdf.set_text_color(sr, sg, sb)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(col_w[3], 6.5, _latin1_safe(row["Status"]), border=1, align="C")
        pdf.set_font("Helvetica", "", 9)
        pdf.ln()

    pdf.ln(5)

    # Lifestyle tips
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 7, _latin1_safe(f"General Lifestyle Tips ({predicted_label})"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(51, 65, 85)
    for tip in LIFESTYLE_TIPS.get(predicted_label, []):
        pdf.multi_cell(0, 5.5, _latin1_safe(f"- {tip}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(0, 6, _latin1_safe(LIFESTYLE_FOOTER), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Required PDF disclaimer
    pdf.set_fill_color(254, 243, 199)
    pdf.set_draw_color(217, 119, 6)
    pdf.set_text_color(120, 53, 15)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.multi_cell(
        0,
        6.5,
        _latin1_safe("Disclaimer: This is a screening aid, not a medical diagnosis."),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )

    return bytes(pdf.output())
