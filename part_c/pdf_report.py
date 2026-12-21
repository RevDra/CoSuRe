"""
PortGuard AI - Phần C: Xuất biên bản kiểm định container PDF bằng ReportLab.
Bao gồm: Mã ISO 6346, trạng thái kiểm tra chuẩn, bảng vị trí & mức độ hư hại,
cờ cảnh báo và ảnh bằng chứng cận cảnh có khoanh vùng AI.
"""

import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_inspection_pdf(
    container_code: str,
    iso_valid: bool,
    category_valid: bool,
    observations: List[Dict[str, Any]],
    evidence_img_path: Optional[str] = None,
) -> bytes:
    """Tạo biên bản kiểm định PDF và trả về bytes để tải trực tiếp từ trình duyệt."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PGTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "PGSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "PGH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=6,
    )

    story = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("PORTGUARD AI - CONTAINER INSPECTION REPORT", title_style))
    story.append(Paragraph(f"Smart Gate Automated Multi-Stream Inspection | Generated: {now_str}", sub_style))

    # Determine highest severity
    sev_rank = {"LOW": 1, "MEDIUM": 2, "CRITICAL": 3}
    top_sev = "LOW"
    for obs in observations:
        s = obs.get("severity", "LOW")
        if sev_rank.get(s, 0) > sev_rank.get(top_sev, 0):
            top_sev = s

    flags = []
    if top_sev == "CRITICAL":
        flags.append("CRITICAL DAMAGE - HOLD CONTAINER")
    elif top_sev == "MEDIUM":
        flags.append("MEDIUM DAMAGE - SCHEDULE MAINTENANCE")
    if not iso_valid:
        flags.append("ISO 6346 CHECK DIGIT MISMATCH")
    if not category_valid:
        flags.append("INVALID EQUIPMENT CATEGORY (MISSING U/J/Z)")
    if not flags:
        flags.append("PASSED - NORMAL CLEARANCE")

    summary_rows = [
        ["Container Code (ISO 6346)", container_code],
        ["ISO Check Digit", "VALID" if iso_valid else "INVALID (ALERT)"],
        ["Equipment Category (U/J/Z)", "VALID" if category_valid else "INVALID (ALERT)"],
        ["Overall Severity", top_sev],
        ["Alert Flags", " | ".join(flags)],
        ["AI Engine", "Two-Stage ONNX (YOLO26n-seg + YOLO26n-cls) + RapidOCR"],
    ]
    t_sum = Table(summary_rows, colWidths=[58 * mm, 120 * mm])
    t_sum.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_sum)
    story.append(Spacer(1, 8))

    # Damage observations table
    story.append(Paragraph("Detected Surface Damage Observations", h2_style))
    dmg_rows = [["Source Clip", "Frame", "Face", "Damage Types", "Ratio R (%)", "Severity"]]
    if observations:
        for obs in observations:
            dmg_rows.append(
                [
                    str(obs.get("source", "-")),
                    str(obs.get("frame_index", "-")),
                    str(obs.get("face", "-")).upper(),
                    ", ".join(obs.get("damage_types", [])) or "None",
                    f"{float(obs.get('damage_ratio_pct', 0.0)):.3f}%",
                    str(obs.get("severity", "LOW")),
                ]
            )
    else:
        dmg_rows.append(["-", "-", "-", "No matched damage in Part B", "0.000%", "LOW"])

    t_dmg = Table(dmg_rows, colWidths=[34 * mm, 18 * mm, 20 * mm, 52 * mm, 26 * mm, 28 * mm])
    t_dmg.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 0), (2, -1), "CENTER"),
                ("ALIGN", (4, 0), (5, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_dmg)

    # Evidence image
    if evidence_img_path and os.path.exists(evidence_img_path):
        story.append(Spacer(1, 10))
        story.append(Paragraph("AI Evidence Snapshot (4-Camera Overlay)", h2_style))
        story.append(RLImage(evidence_img_path, width=175 * mm, height=98 * mm))

    doc.build(story)
    return buf.getvalue()
