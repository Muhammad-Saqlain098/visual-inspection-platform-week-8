"""
tests/test_inspection_logic.py
Requirement 53: 15+ Automated Tests covering business logic (decision
engine, severity, area calc, quality checks, result schema, DB, evidence
paths) WITHOUT requiring neural-network/model inference, per the spec's
"You are not required to run neural-network inference in every unit test."
"""
import os
import sys
import tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.inspection.decision import decide, DecisionConfig, STATUS_PASS, STATUS_FAIL, STATUS_INVALID
from app.inspection.severity import severity_for_defect, max_severity, SEVERITY_MINOR, SEVERITY_MAJOR, SEVERITY_CRITICAL
from app.inspection.result import build_result, validate_result, new_inspection_id
from app.preprocessing.quality import check_brightness, check_blur, check_product_present, validate_image, QualityConfig
from app.database.database import init_db
from app.database.repository import insert_inspection, get_inspections, get_summary_stats
from app.inspection.evidence import capture_evidence


# ---------- Decision engine (rule logic) ----------

def test_decision_invalid_when_image_invalid():
    status, reasons = decide(False, "Image too dark", [], None, None)
    assert status == STATUS_INVALID
    assert "dark" in reasons[0].lower()


def test_decision_pass_with_no_defects():
    status, reasons = decide(True, None, [], None, 0.1, DecisionConfig(anomaly_score_threshold=1.0))
    assert status == STATUS_PASS


def test_decision_fail_on_critical_severity():
    status, reasons = decide(True, None, [{"class": "dent", "confidence": 0.9, "area_ratio": 0.01}], "critical", 0.1)
    assert status == STATUS_FAIL


def test_decision_fail_on_critical_defect_class():
    defects = [{"class": "crack", "confidence": 0.8, "area_ratio": 0.005}]
    status, reasons = decide(True, None, defects, "minor", 0.1, DecisionConfig(critical_defect_classes=("crack",)))
    assert status == STATUS_FAIL


def test_decision_fail_on_defect_count_exceeded():
    defects = [
        {"class": "scratch", "confidence": 0.5, "area_ratio": 0.001},
        {"class": "scratch", "confidence": 0.5, "area_ratio": 0.001},
    ]
    status, reasons = decide(True, None, defects, "minor", 0.1, DecisionConfig(max_defect_count=1))
    assert status == STATUS_FAIL


def test_decision_fail_on_area_ratio_exceeded():
    defects = [{"class": "scratch", "confidence": 0.9, "area_ratio": 0.10}]
    status, reasons = decide(True, None, defects, "major", 0.1, DecisionConfig(max_defect_area_ratio=0.04))
    assert status == STATUS_FAIL


def test_decision_fail_on_anomaly_score():
    status, reasons = decide(True, None, [], None, 5.0, DecisionConfig(anomaly_score_threshold=1.0))
    assert status == STATUS_FAIL


# ---------- Severity ----------

def test_severity_minor_small_area():
    assert severity_for_defect("scratch", 0.005) == SEVERITY_MINOR


def test_severity_major_medium_area():
    assert severity_for_defect("dent", 0.03) == SEVERITY_MAJOR


def test_severity_critical_large_area():
    assert severity_for_defect("scratch", 0.10) == SEVERITY_CRITICAL


def test_severity_crack_escalates_even_at_moderate_area():
    # crack is an inherently critical class -> at least major once outside minor band
    assert severity_for_defect("crack", 0.02) == SEVERITY_CRITICAL


def test_max_severity_picks_highest():
    assert max_severity([SEVERITY_MINOR, SEVERITY_CRITICAL, SEVERITY_MAJOR]) == SEVERITY_CRITICAL


def test_max_severity_empty_list():
    assert max_severity([]) is None


# ---------- Result schema ----------

def test_build_result_has_required_fields():
    result = build_result(
        product_type="metal_surface", model_version="test_v1", status="PASS",
        defects=[], max_severity=None, confidence=1.0, anomaly_score=0.1,
        processing_time_ms=10.0,
    )
    validate_result(result)  # should not raise
    assert result["status"] == "PASS"
    assert result["inspection_id"].startswith("INS-")


def test_build_result_rejects_invalid_status():
    with pytest.raises(ValueError):
        build_result(
            product_type="x", model_version="v1", status="MAYBE",
            defects=[], max_severity=None, confidence=1.0, anomaly_score=0.1,
            processing_time_ms=1.0,
        )


def test_inspection_ids_are_unique():
    ids = {new_inspection_id() for _ in range(100)}
    assert len(ids) == 100


# ---------- Image quality validation ----------

def test_check_brightness_flags_dark_image():
    dark_img = np.full((100, 100, 3), 5, dtype=np.uint8)
    ok, reason, val = check_brightness(dark_img)
    assert not ok
    assert "dark" in reason.lower()


def test_check_brightness_flags_bright_image():
    bright_img = np.full((100, 100, 3), 250, dtype=np.uint8)
    ok, reason, val = check_brightness(bright_img)
    assert not ok
    assert "bright" in reason.lower()


def test_check_blur_flags_flat_image():
    flat_img = np.full((100, 100, 3), 128, dtype=np.uint8)  # zero variance -> "blurred"
    ok, reason, val = check_blur(flat_img)
    assert not ok


def test_check_product_present_flags_empty_frame():
    empty_img = np.full((100, 100, 3), 128, dtype=np.uint8)
    ok, reason, val = check_product_present(empty_img)
    assert not ok


def test_validate_image_passes_normal_textured_image():
    rng = np.random.RandomState(0)
    textured = rng.normal(140, 15, (100, 100, 3)).astype(np.uint8)
    ok, reason, metrics = validate_image(textured, QualityConfig(min_laplacian_var=5.0))
    assert ok


# ---------- Database ----------

def test_database_schema_creates_tables():
    with tempfile.TemporaryDirectory() as d:
        db_path = os.path.join(d, "test.db")
        conn = init_db(db_path)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        assert "inspections" in tables
        assert "defects" in tables
        assert "model_versions" in tables


def test_insert_and_query_inspection():
    with tempfile.TemporaryDirectory() as d:
        db_path = os.path.join(d, "test.db")
        conn = init_db(db_path)
        result = build_result(
            product_type="metal_surface", model_version="v1", status="FAIL",
            defects=[{"class": "scratch", "confidence": 0.9, "bbox": [1, 1, 10, 10], "area_px": 81, "area_ratio": 0.01, "severity": "minor"}],
            max_severity="minor", confidence=0.9, anomaly_score=0.2, processing_time_ms=15.0,
            evidence_path="/tmp/evidence/INS-TEST",
        )
        insert_inspection(conn, result)
        rows = get_inspections(conn, status="FAIL")
        assert len(rows) == 1
        assert rows[0]["inspection_id"] == result["inspection_id"]


def test_summary_stats_counts_correctly():
    with tempfile.TemporaryDirectory() as d:
        db_path = os.path.join(d, "test.db")
        conn = init_db(db_path)
        for status in ["PASS", "PASS", "FAIL", "INVALID"]:
            result = build_result(
                product_type="metal_surface", model_version="v1", status=status,
                defects=[], max_severity=None, confidence=1.0, anomaly_score=0.1,
                processing_time_ms=10.0,
            )
            insert_inspection(conn, result)
        stats = get_summary_stats(conn)
        assert stats["total"] == 4
        assert stats["passed"] == 2
        assert stats["failed"] == 1
        assert stats["invalid"] == 1


# ---------- Evidence capture ----------

def test_evidence_path_generation():
    with tempfile.TemporaryDirectory() as d:
        img = np.full((64, 64, 3), 150, dtype=np.uint8)
        defects = [{"class": "scratch", "confidence": 0.8, "bbox": [10, 10, 30, 20], "severity": "minor"}]
        paths = capture_evidence("INS-TESTID", img, defects, root=d)
        assert os.path.exists(paths["original"])
        assert os.path.exists(paths["annotated"])
        assert len(paths["crops"]) == 1
        assert os.path.exists(paths["crops"][0])


def test_evidence_handles_zero_defects():
    with tempfile.TemporaryDirectory() as d:
        img = np.full((64, 64, 3), 150, dtype=np.uint8)
        paths = capture_evidence("INS-EMPTY", img, [], root=d)
        assert os.path.exists(paths["original"])
        assert paths["crops"] == []


# ---------- Missing / malformed input handling ----------

def test_missing_image_returns_invalid_via_quality_check():
    # simulate a completely blank/corrupt-like frame (all zeros)
    blank = np.zeros((50, 50, 3), dtype=np.uint8)
    ok, reason, metrics = validate_image(blank)
    assert not ok
    assert reason is not None
