"""Safe image-region extraction for helmet-level few-shot inference."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def extract_roi(
    frame: np.ndarray,
    bbox: Sequence[float],
    *,
    padding_ratio: float = 0.0,
) -> tuple[np.ndarray, list[int]] | None:
    """Crop a finite box after clipping it to the frame.

    The input box is expected to come from the helmet detector. A person box
    is not silently substituted for a helmet region.
    """

    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise TypeError("frame 必须是三维图像数组")
    if len(bbox) != 4:
        raise ValueError("bbox 必须包含 x1,y1,x2,y2")
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox]
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox 坐标必须是数值") from exc
    if not np.isfinite([x1, y1, x2, y2]).all():
        raise ValueError("bbox 坐标必须是有限数值")
    if padding_ratio < 0 or padding_ratio > 0.5:
        raise ValueError("padding_ratio 必须在 [0, 0.5] 内")

    height, width = frame.shape[:2]
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    if box_width <= 0 or box_height <= 0:
        return None
    x1 -= box_width * padding_ratio
    x2 += box_width * padding_ratio
    y1 -= box_height * padding_ratio
    y2 += box_height * padding_ratio

    ix1 = max(0, min(width - 1, int(round(x1))))
    iy1 = max(0, min(height - 1, int(round(y1))))
    ix2 = max(0, min(width, int(round(x2))))
    iy2 = max(0, min(height, int(round(y2))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return frame[iy1:iy2, ix1:ix2].copy(), [ix1, iy1, ix2, iy2]


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != 4 or len(right) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in left]
    bx1, by1, bx2, by2 = [float(v) for v in right]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return intersection / max(1e-9, area_a + area_b - intersection)

