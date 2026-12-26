"""
PortGuard AI - Lớp Cơ sở dữ liệu SQLite (tương thích chuẩn SQL, dễ nâng cấp lên PostgreSQL).
Quản lý 3 bảng quan hệ chính tại `data/portguard.db`:
  1. `inspections`    : Hồ sơ kiểm định từng container (OCR + ISO 6346 + mức hư hại Phần B).
  2. `tracked_passes` : Hồ sơ từng lượt xe duy nhất do ByteTrack gom trên 4 camera.
  3. `alert_logs`     : Nhật ký kiểm toán (Audit Log) các lần xuất PDF và gửi cảnh báo Telegram/Webhook.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DB_DIR, "portguard.db")
PART_D_JSON = os.path.join(BASE_DIR, "part_d", "results", "ocr_part_b.json")
TRACKED_JSON = os.path.join(BASE_DIR, "outputs_part_b", "tracked_sessions.json")


def get_connection() -> sqlite3.Connection:
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Khởi tạo lược đồ 3 bảng SQLite nếu chưa tồn tại."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                container_code TEXT PRIMARY KEY,
                source_video TEXT,
                frame_index INTEGER,
                time_seconds REAL,
                face TEXT,
                ocr_confidence REAL,
                iso_valid INTEGER,
                check_digit_valid INTEGER,
                equipment_category_valid INTEGER,
                severity TEXT,
                damage_ratio_pct REAL,
                damage_types_json TEXT,
                status TEXT,
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS tracked_passes (
                session_id TEXT PRIMARY KEY,
                camera_id TEXT,
                face TEXT,
                source_video TEXT,
                first_frame INTEGER,
                last_frame INTEGER,
                active_frames INTEGER,
                peak_severity TEXT,
                max_damage_ratio_pct REAL,
                max_weighted_score_pct REAL,
                damage_types_json TEXT,
                zones_json TEXT,
                matched_ocr_codes_json TEXT,
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS alert_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                container_code TEXT,
                channel TEXT,
                status TEXT,
                detail TEXT,
                sent_at TEXT
            );
            """
        )


def sync_from_files() -> Dict[str, int]:
    """Đồng bộ dữ liệu thực tế từ `ocr_part_b.json` và `tracked_sessions.json` vào SQLite."""
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    inspections_synced = 0
    passes_synced = 0

    with get_connection() as conn:
        # 1. Đồng bộ bảng `inspections` từ Phần D + B
        if os.path.exists(PART_D_JSON):
            with open(PART_D_JSON, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            by_code = data.get("part_b", {}).get("by_code", {})
            for src in data.get("sources", []):
                source_name = src.get("source", "")
                for cand in src.get("candidates", []):
                    code = cand.get("container_code")
                    if not code:
                        continue
                    ev = cand.get("best_evidence") or {}
                    obs_list = by_code.get(code, [])
                    top_obs = obs_list[0] if obs_list else {}

                    sev = top_obs.get("severity", "UNMATCHED")
                    ratio = float(top_obs.get("damage_ratio_pct", 0.0))
                    dmg_types = top_obs.get("damage_types", [])
                    face = top_obs.get("face", "left")
                    chk_ok = int(bool(cand.get("check_digit_valid")))
                    cat_ok = int(bool(cand.get("equipment_category_valid")))
                    iso_ok = int(bool(chk_ok and cat_ok))
                    status = "MATCHED" if obs_list else "NEEDS_REVIEW"

                    conn.execute(
                        """
                        INSERT INTO inspections (
                            container_code, source_video, frame_index, time_seconds, face,
                            ocr_confidence, iso_valid, check_digit_valid, equipment_category_valid,
                            severity, damage_ratio_pct, damage_types_json, status, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(container_code) DO UPDATE SET
                            source_video=excluded.source_video,
                            frame_index=excluded.frame_index,
                            time_seconds=excluded.time_seconds,
                            face=excluded.face,
                            ocr_confidence=excluded.ocr_confidence,
                            iso_valid=excluded.iso_valid,
                            check_digit_valid=excluded.check_digit_valid,
                            equipment_category_valid=excluded.equipment_category_valid,
                            severity=excluded.severity,
                            damage_ratio_pct=excluded.damage_ratio_pct,
                            damage_types_json=excluded.damage_types_json,
                            status=excluded.status,
                            updated_at=excluded.updated_at
                        """,
                        (
                            code,
                            source_name,
                            ev.get("frame_index"),
                            ev.get("time_seconds"),
                            face,
                            ev.get("ocr_confidence"),
                            iso_ok,
                            chk_ok,
                            cat_ok,
                            sev,
                            ratio,
                            json.dumps(dmg_types, ensure_ascii=False),
                            status,
                            now_iso,
                        ),
                    )
                    inspections_synced += 1

        # 2. Đồng bộ bảng `tracked_passes` từ ByteTrack
        if os.path.exists(TRACKED_JSON):
            with open(TRACKED_JSON, "r", encoding="utf-8") as f:
                tdata = json.load(f)
            for cam in tdata.get("cameras", []):
                for p in cam.get("passes", []):
                    conn.execute(
                        """
                        INSERT INTO tracked_passes (
                            session_id, camera_id, face, source_video, first_frame, last_frame,
                            active_frames, peak_severity, max_damage_ratio_pct, max_weighted_score_pct,
                            damage_types_json, zones_json, matched_ocr_codes_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            first_frame=excluded.first_frame,
                            last_frame=excluded.last_frame,
                            active_frames=excluded.active_frames,
                            peak_severity=excluded.peak_severity,
                            max_damage_ratio_pct=excluded.max_damage_ratio_pct,
                            max_weighted_score_pct=excluded.max_weighted_score_pct,
                            damage_types_json=excluded.damage_types_json,
                            zones_json=excluded.zones_json,
                            matched_ocr_codes_json=excluded.matched_ocr_codes_json,
                            updated_at=excluded.updated_at
                        """,
                        (
                            p["session_id"],
                            p["camera_id"],
                            p["face"],
                            p["source_video"],
                            p["first_frame"],
                            p["last_frame"],
                            p["active_frames"],
                            p["peak_severity"],
                            p["max_damage_ratio_pct"],
                            p["max_weighted_score_pct"],
                            json.dumps(p.get("damage_types", []), ensure_ascii=False),
                            json.dumps(p.get("zones", []), ensure_ascii=False),
                            json.dumps(p.get("matched_ocr_codes", []), ensure_ascii=False),
                            now_iso,
                        ),
                    )
                    passes_synced += 1

    return {"inspections_synced": inspections_synced, "passes_synced": passes_synced}


def log_alert(container_code: str, channel: str, status: str, detail: str = "") -> None:
    """Ghi nhật ký kiểm toán khi xuất PDF hoặc gửi cảnh báo Telegram/Webhook."""
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO alert_logs (container_code, channel, status, detail, sent_at) VALUES (?, ?, ?, ?, ?)",
            (container_code, channel, status, detail[:500], now_iso),
        )


def query_inspections(severity: Optional[str] = None, q: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    sql = "SELECT * FROM inspections WHERE 1=1"
    params: List[Any] = []
    if severity:
        sql += " AND UPPER(severity) = ?"
        params.append(severity.upper())
    if q:
        sql += " AND UPPER(container_code) LIKE ?"
        params.append(f"%{q.upper()}%")
    sql += " ORDER BY CASE severity WHEN 'CRITICAL' THEN 1 WHEN 'MEDIUM' THEN 2 WHEN 'LOW' THEN 3 ELSE 4 END, container_code"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["damage_types"] = json.loads(item.pop("damage_types_json") or "[]")
        item["iso_valid"] = bool(item["iso_valid"])
        item["check_digit_valid"] = bool(item["check_digit_valid"])
        item["equipment_category_valid"] = bool(item["equipment_category_valid"])
        result.append(item)
    return result


def query_tracked_passes(camera_id: Optional[str] = None, severity: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    sql = "SELECT * FROM tracked_passes WHERE 1=1"
    params: List[Any] = []
    if camera_id:
        sql += " AND camera_id = ?"
        params.append(camera_id)
    if severity:
        sql += " AND UPPER(peak_severity) = ?"
        params.append(severity.upper())
    sql += " ORDER BY camera_id, first_frame"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["damage_types"] = json.loads(item.pop("damage_types_json") or "[]")
        item["zones"] = json.loads(item.pop("zones_json") or "[]")
        item["matched_ocr_codes"] = json.loads(item.pop("matched_ocr_codes_json") or "[]")
        result.append(item)
    return result


def query_alert_logs(limit: int = 50) -> List[Dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM alert_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_db_stats() -> Dict[str, Any]:
    init_db()
    with get_connection() as conn:
        n_insp = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        n_pass = conn.execute("SELECT COUNT(*) FROM tracked_passes").fetchone()[0]
        n_logs = conn.execute("SELECT COUNT(*) FROM alert_logs").fetchone()[0]
        crit_pass = conn.execute(
            "SELECT COUNT(*) FROM tracked_passes WHERE peak_severity = 'CRITICAL'"
        ).fetchone()[0]
    return {
        "engine": "SQLite 3 (PostgreSQL-ready SQL schema)",
        "db_path": os.path.relpath(DB_PATH, BASE_DIR),
        "inspections_count": n_insp,
        "tracked_passes_count": n_pass,
        "critical_passes_count": crit_pass,
        "alert_logs_count": n_logs,
    }
