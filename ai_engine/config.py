"""
PortGuard AI - Part B Configuration
Định nghĩa 21 nhãn, trọng số mức độ hư hại, bản đồ mặt camera và vùng ROI Trigger.
"""

CLASS_NAMES = {
    0: "container_dry_20ft",
    1: "container_dry_40ft",
    2: "container_dry_45ft",
    3: "container_reefer_20ft",
    4: "container_reefer_40ft",
    5: "container_reefer_45ft",
    6: "container_tank_20ft",
    7: "container_tank_40ft",
    8: "container_tank_45ft",
    9: "dent",
    10: "hole",
    11: "rust",
    12: "imo_class_1",
    13: "imo_class_2",
    14: "imo_class_3",
    15: "imo_class_4",
    16: "imo_class_5",
    17: "imo_class_6",
    18: "imo_class_7",
    19: "imo_class_8",
    20: "imo_class_9",
}

CONTAINER_CLASS_IDS = set(range(0, 9))
DAMAGE_CLASS_IDS = {9, 10, 11}
IMO_CLASS_IDS = set(range(12, 21))

# Bước 3: Bảng ánh xạ nhãn container -> (chủng loại, kích thước)
CONTAINER_META = {
    0: {"category": "dry", "size": "20ft", "display": "Dry 20ft"},
    1: {"category": "dry", "size": "40ft", "display": "Dry 40ft"},
    2: {"category": "dry", "size": "45ft", "display": "Dry 45ft"},
    3: {"category": "reefer", "size": "20ft", "display": "Reefer 20ft"},
    4: {"category": "reefer", "size": "40ft", "display": "Reefer 40ft"},
    5: {"category": "reefer", "size": "45ft", "display": "Reefer 45ft"},
    6: {"category": "tank", "size": "20ft", "display": "Tank 20ft"},
    7: {"category": "tank", "size": "40ft", "display": "Tank 40ft"},
    8: {"category": "tank", "size": "45ft", "display": "Tank 45ft"},
}

IMO_DESCRIPTIONS = {
    12: "Class 1 - Explosives",
    13: "Class 2 - Gases",
    14: "Class 3 - Flammable Liquids",
    15: "Class 4 - Flammable Solids",
    16: "Class 5 - Oxidizing Substances",
    17: "Class 6 - Toxic Substances",
    18: "Class 7 - Radioactive Material",
    19: "Class 8 - Corrosive Substances",
    20: "Class 9 - Miscellaneous Dangerous Goods",
}

# Bước 4: Trọng số mức độ nghiêm trọng theo loại tổn thương
DAMAGE_WEIGHTS = {
    "hole": 3.0,   # Thủng xuyên thấu -> nguy cơ thấm nước/hỏng hàng rất cao
    "dent": 1.5,   # Móp méo -> ảnh hưởng kết cấu
    "rust": 1.0,   # Rỉ sét -> ăn mòn bề mặt
}

# Ngưỡng phân cấp 3 mức theo tổng điểm hư hại có trọng số (%)
SEVERITY_THRESHOLDS = {
    "critical_weighted_pct": 5.0,   # >= 5.0% có trọng số -> Nghiêm trọng
    "medium_weighted_pct": 1.5,     # >= 1.5% có trọng số -> Trung bình
    "hole_critical_pct": 0.25,      # Bất kỳ vết thủng nào >= 0.25% diện tích mặt -> Nghiêm trọng ngay
}

# Bước 5: Bản đồ camera -> mặt container & trục chia 3 phân khu (đầu / giữa / đuôi)
CAMERA_FACES = {
    "cam_left":   {"face": "left",  "zone_axis": "x", "reverse_axis": False},
    "cam_right":  {"face": "right", "zone_axis": "x", "reverse_axis": True},
    "cam_top":    {"face": "top",   "zone_axis": "y", "reverse_axis": False},
    "cam_rear":   {"face": "rear",  "zone_axis": "x", "reverse_axis": False},
}

# Bước 7: Vùng quan tâm ROI Trigger theo tỷ lệ (x1, y1, x2, y2) trong [0.0, 1.0]
DEFAULT_ROIS = {
    "cam_left":  (0.08, 0.20, 0.92, 0.90),
    "cam_right": (0.08, 0.20, 0.92, 0.90),
    "cam_top":   (0.25, 0.05, 0.75, 0.95),
    "cam_rear":  (0.15, 0.15, 0.95, 0.95),
}

# Màu vẽ overlay (BGR cho OpenCV)
COLORS_BGR = {
    "container": (80, 200, 80),
    "dent":      (0, 215, 255),
    "hole":      (40, 40, 235),
    "rust":      (0, 140, 255),
    "imo":       (220, 80, 200),
    "LOW":       (80, 200, 80),
    "MEDIUM":    (0, 180, 255),
    "CRITICAL":  (40, 40, 240),
}
