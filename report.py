"""
Builds a PDF report for a deepfake-detection result, meant to be attached
as supporting material to a cyber crime complaint.
"""

import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    HRFlowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
    Table, TableStyle,
)

# Edit these if you retrain the model and get new numbers.
MODEL_INFO = [
    ("Model type", "Convolutional Neural Network (CNN), TensorFlow / Keras"),
    ("Training data", "Face crops from the DFDC (Deepfake Detection Challenge) sample set"),
    ("Validation accuracy", "approx. 85% (real-face recall approx. 84%, fake-face recall approx. 86%)"),
    ("Face detection", "OpenCV Haar Cascade; videos are sampled frame by frame"),
]

PURPLE = colors.HexColor("#6d28d9")
PURPLE_LIGHT = colors.HexColor("#f5f3ff")
PURPLE_LINE = colors.HexColor("#ddd6fe")
RED = colors.HexColor("#b91c1c")
RED_BG = colors.HexColor("#fef2f2")
GREEN = colors.HexColor("#15803d")
GREEN_BG = colors.HexColor("#f0fdf4")
AMBER = colors.HexColor("#b45309")
GREY = colors.HexColor("#6b7280")
INK = colors.HexColor("#111827")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


def _styles():
    return {
        "banner": ParagraphStyle("banner", fontName="Helvetica-Bold", fontSize=18,
                                 leading=22, textColor=colors.white),
        "banner_sub": ParagraphStyle("banner_sub", fontName="Helvetica", fontSize=9,
                                     leading=12, textColor=colors.HexColor("#ede9fe")),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                             textColor=PURPLE, spaceBefore=12, spaceAfter=5),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=13.5,
                               textColor=INK),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.5, leading=12,
                                textColor=GREY),
        "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=9, leading=12,
                                textColor=GREY),
        "value": ParagraphStyle("value", fontName="Helvetica", fontSize=9.5, leading=13,
                                textColor=INK),
        "mono": ParagraphStyle("mono", fontName="Courier", fontSize=8, leading=11,
                               textColor=INK),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=9.5, leading=13.5,
                                 textColor=INK, leftIndent=12, bulletIndent=0,
                                 spaceAfter=3),
    }


def _text(value, style):
    """Safe paragraph: escapes markup characters and keeps line breaks."""
    return Paragraph(escape(str(value)).replace("\n", "<br/>"), style)


def _kv_table(rows, st, label_w=44 * mm):
    data = []
    for key, value, *flags in rows:
        style = st["mono"] if flags and flags[0] == "mono" else st["value"]
        data.append([Paragraph(escape(key), st["label"]), _text(value, style)])
    table = Table(data, colWidths=[label_w, CONTENT_W - label_w])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, PURPLE_LIGHT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, PURPLE_LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def _format_size(num_bytes):
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 10 * mm,
                      f"Report ID {doc.report_id}  |  Automated analysis - not forensic proof")
    canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report(out_path, data, complainant=None):
    """
    data: dict with report_id, created (datetime), filename, file_type,
          size_bytes, sha256, label ('REAL'/'FAKE'), fake_probability,
          faces_analyzed, preview_path (or None)
    complainant: dict with optional name, contact, platform, description
    """
    complainant = complainant or {}
    st = _styles()
    is_fake = data["label"] == "FAKE"
    prob = float(data["fake_probability"])
    created = data.get("created") or datetime.datetime.now()

    doc = SimpleDocTemplate(
        out_path, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=14 * mm, bottomMargin=18 * mm,
        title=f"Deepfake Detection Report {data['report_id']}",
        author="Deepfake Detection System",
    )
    doc.report_id = data["report_id"]

    story = []

    # --- Banner ---
    banner = Table(
        [[Paragraph("DEEPFAKE DETECTION REPORT", st["banner"])],
         [Paragraph("Automated analysis of an image / video for face manipulation",
                    st["banner_sub"])]],
        colWidths=[CONTENT_W],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PURPLE),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (0, 0), 12),
        ("BOTTOMPADDING", (0, 1), (0, 1), 12),
        ("TOPPADDING", (0, 1), (0, 1), 0),
        ("BOTTOMPADDING", (0, 0), (0, 0), 2),
    ]))
    story += [banner, Spacer(1, 8)]

    # --- Verdict ---
    if is_fake:
        verdict, tint, bg = "LIKELY MANIPULATED (FAKE)", RED, RED_BG
    else:
        verdict, tint, bg = "NO MANIPULATION DETECTED (REAL)", GREEN, GREEN_BG

    verdict_style = ParagraphStyle("verdict", fontName="Helvetica-Bold", fontSize=15,
                                   leading=19, textColor=tint)
    verdict_sub = ParagraphStyle("verdict_sub", fontName="Helvetica", fontSize=9.5,
                                 leading=13, textColor=INK)
    cells = [[Paragraph(verdict, verdict_style)],
             [Paragraph(f"Fake probability: <b>{prob:.2f}%</b> &nbsp;&nbsp;|&nbsp;&nbsp; "
                        f"Faces analyzed: <b>{int(data['faces_analyzed'])}</b>", verdict_sub)]]
    if 35 <= prob <= 65:
        cells.append([Paragraph(
            "Low-confidence result: the score is close to the decision boundary, so this "
            "outcome should be treated as inconclusive.",
            ParagraphStyle("warn", fontName="Helvetica-Oblique", fontSize=9, leading=12.5,
                           textColor=AMBER))])
    verdict_box = Table(cells, colWidths=[CONTENT_W])
    verdict_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.8, tint),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [verdict_box]

    # --- Case details ---
    story.append(Paragraph("1. Case details", st["h2"]))
    story.append(_kv_table([
        ("Report ID", data["report_id"]),
        ("Generated on", created.strftime("%d %B %Y, %H:%M:%S")),
        ("Analyzed file", data["filename"]),
        ("File type", data["file_type"]),
        ("File size", _format_size(data["size_bytes"])),
        ("SHA-256 fingerprint", data["sha256"], "mono"),
    ], st))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "The SHA-256 fingerprint identifies the exact file that was analyzed. "
        "If the file is changed in any way, the fingerprint changes.", st["small"]))

    # --- Evidence preview ---
    if data.get("preview_path"):
        story.append(Paragraph("2. Analyzed content (preview)", st["h2"]))
        try:
            iw, ih = ImageReader(data["preview_path"]).getSize()
            max_w, max_h = 95 * mm, 75 * mm
            scale = min(max_w / iw, max_h / ih)
            img = Image(data["preview_path"], width=iw * scale, height=ih * scale)
            img.hAlign = "LEFT"
            story += [img, Spacer(1, 2)]
            caption = ("Preview of the uploaded image." if data["file_type"] == "Image"
                       else "First frame of the uploaded video.")
            story.append(Paragraph(caption, st["small"]))
        except Exception:
            story.append(Paragraph("Preview unavailable.", st["small"]))

    # --- Complainant ---
    story.append(Paragraph("3. Complainant and incident details", st["h2"]))
    fields = [
        ("Name", complainant.get("name", "")),
        ("Contact", complainant.get("contact", "")),
        ("Where the content was found", complainant.get("platform", "")),
        ("Description of the incident", complainant.get("description", "")),
    ]
    provided = [(k, v) for k, v in fields if v]
    if provided:
        story.append(_kv_table(provided, st, label_w=52 * mm))
    else:
        story.append(Paragraph("Not provided by the user.", st["small"]))

    # --- Model + limitations ---
    story.append(KeepTogether([
        Paragraph("4. How this result was produced", st["h2"]),
        _kv_table(MODEL_INFO, st),
        Spacer(1, 6),
        Paragraph("Limitations", st["h2"]),
        Paragraph(
            "This report comes from an automated, probabilistic model. It can produce "
            "false positives (real content flagged as fake) and false negatives (fake "
            "content judged real), especially for low-quality, heavily compressed or "
            "unusual images. It is <b>not</b> forensic proof and should not be the only "
            "basis for any legal conclusion. Investigating authorities may have the "
            "original file examined by a qualified forensic examiner.", st["body"]),
    ]))

    # --- Next steps ---
    story.append(KeepTogether([
        Paragraph("5. Suggested next steps", st["h2"]),
        Paragraph("Do not delete or edit the original file. Save the original link or "
                  "URL, usernames and screenshots of where the content appeared.",
                  st["bullet"], bulletText="-"),
        Paragraph("File a complaint on the National Cyber Crime Reporting Portal "
                  "(cybercrime.gov.in) or call the helpline 1930, and attach this report "
                  "as supporting material.", st["bullet"], bulletText="-"),
        Paragraph("Report the content to the platform where it is hosted so it can be "
                  "taken down.", st["bullet"], bulletText="-"),
        Paragraph("In an emergency or if you feel unsafe, call 112.",
                  st["bullet"], bulletText="-"),
    ]))

    story += [Spacer(1, 10), HRFlowable(width="100%", thickness=0.5, color=PURPLE_LINE)]

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out_path