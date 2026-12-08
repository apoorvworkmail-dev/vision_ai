"""Functional UI tests for VisionInspect AI Streamlit dashboard via AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.config import DEFAULT_PROJECT_ROOT


APP_PATH = str(DEFAULT_PROJECT_ROOT / "app.py")


def test_app_initial_load_and_switch_cases() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(at.tabs) == 7

    # Switch Physical Image to BG_00_TestImage.png and click Run Inspection
    phys_sb = next(sb for sb in at.sidebar.selectbox if sb.label == "Physical Image")
    phys_sb.select("BG_00_TestImage.png")
    run_btn = next(b for b in at.sidebar.button if "Run Inspection" in b.label)
    run_btn.click()
    at.run()
    assert len(at.exception) == 0
    assert "BG_00_TestImage" in at.caption[0].value

    # Switch Test Case to TestCase2 and click Run Inspection
    case_sb = next(sb for sb in at.sidebar.selectbox if sb.label == "Test Case")
    case_sb.select("TestCase2")
    at.run()
    run_btn = next(b for b in at.sidebar.button if "Run Inspection" in b.label)
    run_btn.click()
    at.run()
    assert len(at.exception) == 0
    assert "TestCase2" in at.caption[0].value


def test_app_interactive_wipe_zoom_and_table_controls() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Switch comparison mode to Interactive Wipe Slider
    comp_radio = next(r for r in at.radio if r.label == "Comparison Mode")
    comp_radio.set_value("Interactive Wipe Slider (CAD ↔ Physical)")
    at.run()
    assert len(at.exception) == 0

    wipe_sl = next(sl for sl in at.slider if "Wipe Split" in sl.label)
    wipe_sl.set_value(70)
    at.run()
    assert len(at.exception) == 0

    # Adjust Zoom Context Margin slider & select another component
    zoom_sl = next(sl for sl in at.slider if "Zoom Context Margin" in sl.label)
    zoom_sl.set_value(110)
    comp_sb = next(sb for sb in at.selectbox if sb.label == "Select Component to Inspect & Zoom")
    assert len(comp_sb.options) >= 1
    comp_sb.select(comp_sb.options[-1])
    at.run()
    assert len(at.exception) == 0

    # Filter table by status/sort order
    sort_sb = next(sb for sb in at.selectbox if sb.label == "Sort Order")
    sort_sb.select("Score (Low → High)")
    status_ms = next(ms for ms in at.multiselect if ms.label == "Filter by Detection Status")
    status_ms.select(["ABSENT", "REVIEW_REQUIRED"])
    at.run()
    assert len(at.exception) == 0


def test_app_overlay_toggles_threshold_validation_and_reset() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Toggle overlays off
    seg_cb = next(cb for cb in at.sidebar.checkbox if "Segmentation" in cb.label)
    seg_cb.uncheck()
    ret_cb = next(cb for cb in at.sidebar.checkbox if "Reticle" in cb.label)
    ret_cb.uncheck()
    at.run()
    assert len(at.exception) == 0

    # Invalid thresholds (absent > present) should show friendly error
    abs_sl = next(sl for sl in at.sidebar.slider if sl.label == "Absent Threshold")
    abs_sl.set_value(0.60)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 1

    # Reset button restores clean defaults
    reset_btn = next(b for b in at.sidebar.button if "Reset" in b.label)
    reset_btn.click()
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
