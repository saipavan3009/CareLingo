"""Fictional report fixture used only for CareLingo layout and live API checks."""

from __future__ import annotations

import pymupdf


PAGE_WIDTH = 595
PAGE_HEIGHT = 842

# Kept in expected reading order. The data is entirely fictional and contains no
# real patient information.
REPORT_ITEMS = [
    {"text": "FICTIONAL SAMPLE - NOT A REAL PATIENT REPORT", "box": (47, 25, 548, 47), "size": 9, "bold": True, "color": (0.48, 0.16, 0.12)},
    {"text": "CareLingo Demo Clinic", "box": (40, 58, 330, 80), "size": 15, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "12 Example Road, Demo City, India", "box": (40, 80, 330, 96), "size": 9},
    {"text": "Outpatient Report", "box": (370, 58, 555, 75), "size": 10, "bold": True, "align": 2},
    {"text": "Report ID: CL-26017", "box": (370, 76, 555, 90), "size": 8, "align": 2},
    {"text": "Visit Date: 12 Nov 2026", "box": (370, 90, 555, 104), "size": 8, "align": 2},
    {"text": "Doctor: [DOCTOR_NAME]", "box": (370, 104, 555, 118), "size": 8, "align": 2},
    {"text": "MEDICAL REPORT", "box": (36, 124, 559, 151), "size": 19, "bold": True, "align": 1, "color": (0.05, 0.34, 0.40)},
    {"text": "Patient: [PATIENT_NAME]", "box": (42, 160, 208, 180), "size": 8},
    {"text": "Age: 32 years", "box": (214, 160, 383, 180), "size": 8},
    {"text": "Sex: Female", "box": (389, 160, 551, 180), "size": 8},
    {"text": "Patient ID: CL-26017", "box": (42, 183, 208, 203), "size": 8},
    {"text": "Emergency contact: [EMERGENCY_CONTACT]", "box": (214, 183, 383, 203), "size": 8},
    {"text": "Referred by: Dr. [DOCTOR_NAME]", "box": (389, 183, 551, 203), "size": 8},
    {"text": "PRESENTING COMPLAINT", "box": (40, 221, 555, 240), "size": 10, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "Mild headache for 2 weeks. The patient has no fever.", "box": (40, 242, 555, 263), "size": 9},
    {"text": "VITAL SIGNS", "box": (40, 279, 555, 298), "size": 10, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "Temperature: 38 °C", "box": (43, 304, 210, 335), "size": 8},
    {"text": "Blood pressure: 120/80 mmHg", "box": (214, 304, 381, 335), "size": 8},
    {"text": "Pulse: 76 bpm", "box": (385, 304, 552, 335), "size": 8},
    {"text": "EXAMINATION FINDINGS", "box": (40, 358, 555, 377), "size": 10, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "The patient is alert. No breathing difficulty noted.", "box": (40, 380, 555, 405), "size": 9},
    {"text": "ASSESSMENT", "box": (40, 420, 555, 439), "size": 10, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "No diagnosis is recorded. A mild headache may be present.", "box": (40, 442, 555, 467), "size": 9},
    {"text": "INVESTIGATIONS", "box": (40, 480, 555, 499), "size": 10, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "Test", "box": (44, 506, 209, 523), "size": 8, "bold": True},
    {"text": "Result", "box": (216, 506, 380, 523), "size": 8, "bold": True},
    {"text": "Reference range", "box": (388, 506, 550, 523), "size": 8, "bold": True},
    {"text": "Hemoglobin", "box": (44, 526, 209, 545), "size": 8},
    {"text": "13.2 g/dL", "box": (216, 526, 380, 545), "size": 8},
    {"text": "12.0-16.0 g/dL", "box": (388, 526, 550, 545), "size": 8},
    {"text": "MEDICATION / PLAN", "box": (40, 570, 555, 589), "size": 10, "bold": True, "color": (0.05, 0.34, 0.40)},
    {"text": "Medicine: Paracetamol 500 mg twice daily for 5 days.", "box": (40, 592, 555, 615), "size": 9},
    {"text": "Follow-up with the doctor after 2 weeks. Seek care sooner if symptoms worsen.", "box": (40, 618, 555, 643), "size": 9},
    {"text": "CareLingo Demo Clinic - Fictional sample", "box": (40, 802, 360, 817), "size": 7, "color": (0.35, 0.40, 0.42)},
    {"text": "Page 1 of 1", "box": (490, 802, 555, 817), "size": 7, "align": 2, "color": (0.35, 0.40, 0.42)},
]

FIXTURE_TRANSLATIONS = {
    "FICTIONAL SAMPLE - NOT A REAL PATIENT REPORT": "కల్పిత నమూనా - నిజమైన రోగి నివేదిక కాదు",
    "CareLingo Demo Clinic": "CareLingo Demo Clinic",
    "12 Example Road, Demo City, India": "12 Example Road, Demo City, India",
    "Outpatient Report": "బాహ్య రోగి నివేదిక",
    "Report ID: CL-26017": "నివేదిక ID: CL-26017",
    "Visit Date: 12 Nov 2026": "సందర్శన తేదీ: 12 Nov 2026",
    "Doctor: [DOCTOR_NAME]": "వైద్యుడు: Dr. [DOCTOR_NAME]",
    "MEDICAL REPORT": "వైద్య నివేదిక",
    "Patient: [PATIENT_NAME]": "రోగి: [PATIENT_NAME]",
    "Age: 32 years": "వయస్సు: 32 సంవత్సరాలు",
    "Sex: Female": "లింగం: మహిళ",
    "Patient ID: CL-26017": "రోగి ID: CL-26017",
    "Emergency contact:": "అత్యవసర సంప్రదింపు:",
    "[EMERGENCY_CONTACT]": "[EMERGENCY_CONTACT]",
    "Referred by: Dr. [DOCTOR_NAME]": "చికిత్సకు పంపినవారు: Dr. [DOCTOR_NAME]",
    "PRESENTING COMPLAINT": "ప్రధాన సమస్య",
    "Mild headache for 2 weeks. The patient has no fever.": "రోగికి రెండు వారాలుగా కొద్దిగా తలనొప్పి ఉంది. రోగికి జ్వరం లేదు.",
    "VITAL SIGNS": "శరీర ముఖ్య సూచనలు",
    "Temperature: 38 °C": "ఉష్ణోగ్రత: 38 °C",
    "Blood pressure: 120/80 mmHg": "రక్తపోటు కొలత: 120/80 mmHg",
    "Pulse: 76 bpm": "నాడి వేగం: 76 bpm",
    "EXAMINATION FINDINGS": "పరీక్షలో కనిపించినవి",
    "The patient is alert. No breathing difficulty noted.": "రోగి అప్రమత్తంగా ఉన్నారు. శ్వాస తీసుకోవడంలో ఇబ్బంది కనిపించలేదు.",
    "ASSESSMENT": "వైద్య అంచనా",
    "No diagnosis is recorded. A mild headache may be present.": "ఎలాంటి వ్యాధి నిర్ధారణ నమోదు కాలేదు. కొద్దిగా తలనొప్పి ఉండవచ్చు.",
    "INVESTIGATIONS": "పరీక్షలు",
    "Test": "పరీక్ష",
    "Result": "ఫలితం",
    "Reference range": "సాధారణ పరిమితి",
    "Hemoglobin": "Hemoglobin",
    "13.2 g/dL": "13.2 g/dL",
    "12.0-16.0 g/dL": "12.0-16.0 g/dL",
    "MEDICATION / PLAN": "మందులు / చేయాల్సినవి",
    "Medicine: Paracetamol 500 mg twice daily for 5 days.": "మందు: Paracetamol 500 mg రోజుకు రెండుసార్లు, 5 రోజుల పాటు.",
    "Follow-up with the doctor after 2 weeks. Seek care sooner if symptoms worsen.": "రెండు వారాల తర్వాత మళ్లీ డాక్టర్‌ను సంప్రదించాలి. లక్షణాలు ఎక్కువైతే అంతకంటే ముందే వైద్యుడిని కలవండి.",
    "CareLingo Demo Clinic - Fictional sample": "CareLingo Demo Clinic - కల్పిత నమూనా",
    "Page 1 of 1": "పేజీ 1 లో 1",
}


def make_synthetic_multisection_report() -> bytes:
    """Build the requested one-page, three-table fictional clinic report."""
    document = pymupdf.open()
    page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    teal = (0.06, 0.48, 0.53)
    pale_teal = (0.91, 0.97, 0.98)
    light_blue = (0.96, 0.98, 0.99)

    # Fictional warning banner and a small vector clinic mark.
    page.draw_rect(pymupdf.Rect(34, 18, 561, 50), color=(0.72, 0.27, 0.20), fill=(1.0, 0.96, 0.94), width=1)
    page.draw_circle(pymupdf.Point(47, 34), 3, color=teal, fill=teal)
    page.draw_line(pymupdf.Point(40, 125), pymupdf.Point(555, 125), color=teal, width=0.8)

    # Patient table: 3 columns, 2 rows.
    page.draw_rect(pymupdf.Rect(38, 155, 557, 207), color=(0.48, 0.60, 0.63), fill=pale_teal, width=0.6)
    page.draw_line(pymupdf.Point(211, 155), pymupdf.Point(211, 207), color=(0.48, 0.60, 0.63), width=0.6)
    page.draw_line(pymupdf.Point(384, 155), pymupdf.Point(384, 207), color=(0.48, 0.60, 0.63), width=0.6)
    page.draw_line(pymupdf.Point(38, 181), pymupdf.Point(557, 181), color=(0.48, 0.60, 0.63), width=0.6)

    # Vital-signs table: 3 equal columns.
    page.draw_rect(pymupdf.Rect(38, 300, 557, 340), color=(0.48, 0.60, 0.63), fill=light_blue, width=0.6)
    page.draw_line(pymupdf.Point(211, 300), pymupdf.Point(211, 340), color=(0.48, 0.60, 0.63), width=0.6)
    page.draw_line(pymupdf.Point(384, 300), pymupdf.Point(384, 340), color=(0.48, 0.60, 0.63), width=0.6)

    # Investigation results table: 3 columns and a header/data row.
    page.draw_rect(pymupdf.Rect(38, 502, 557, 549), color=(0.48, 0.60, 0.63), fill=light_blue, width=0.6)
    page.draw_line(pymupdf.Point(211, 502), pymupdf.Point(211, 549), color=(0.48, 0.60, 0.63), width=0.6)
    page.draw_line(pymupdf.Point(384, 502), pymupdf.Point(384, 549), color=(0.48, 0.60, 0.63), width=0.6)
    page.draw_line(pymupdf.Point(38, 525), pymupdf.Point(557, 525), color=(0.48, 0.60, 0.63), width=0.6)

    page.draw_line(pymupdf.Point(38, 790), pymupdf.Point(557, 790), color=teal, width=0.7)

    for item in REPORT_ITEMS:
        box = pymupdf.Rect(item["box"])
        page.insert_textbox(
            box,
            item["text"],
            fontname="hebo" if item.get("bold") else "helv",
            fontsize=item["size"],
            align=item.get("align", 0),
            color=item.get("color", (0.12, 0.18, 0.20)),
            lineheight=1.1,
        )

    data = document.tobytes(garbage=4, deflate=True)
    document.close()
    return data
