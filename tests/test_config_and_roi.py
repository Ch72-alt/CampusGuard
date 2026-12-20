from __future__ import annotations

import numpy as np

from modules.perception.roi_extractor import box_iou, extract_roi


def test_config_resolves_verified_sources(config):
    assert config.report1_root.is_dir()
    assert config.legacy_root.is_dir()
    assert config.fewshot_root.is_dir()
    assert config.static_triples.is_file()
    assert config.course_report2_root and config.course_report2_root.is_dir()


def test_extract_roi_clips_to_frame():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    result = extract_roi(frame, [-10, -5, 50, 60])
    assert result is not None
    crop, box = result
    assert box == [0, 0, 50, 60]
    assert crop.shape == (60, 50, 3)


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

