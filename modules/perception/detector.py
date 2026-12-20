"""YOLOv10 and V3 association adapter.

The third course-report project already exposes one conservative inference
entry point containing target detection, person-vehicle-helmet association and
R01-R06 rules. CampusGuard calls that verified entry point instead of
reimplementing its thresholds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..integration.config import SystemConfig
from ..integration.legacy import get_symbol


class ModelUnavailable(RuntimeError):
    """A required runtime model cannot be loaded."""


class HelmetDetector:
    def __init__(
        self,
        config: SystemConfig,
        *,
        road_model: Any | None = None,
        helmet_model: Any | None = None,
    ):
        self.config = config
        self._road_model = road_model
        self._helmet_model = helmet_model
        self._loaded = road_model is not None and helmet_model is not None

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return
        for label, path in (
            ("道路检测权重", self.config.road_weights),
            ("头盔检测权重", self.config.helmet_weights),
        ):
            if not path.is_file():
                raise ModelUnavailable(f"{label}不存在：{path}")
        try:
            from ultralytics import YOLO, YOLOv10

            self._road_model = YOLO(str(self.config.road_weights))
            self._helmet_model = YOLOv10(str(self.config.helmet_weights))
        except Exception as exc:
            raise ModelUnavailable(
                f"YOLO 模型加载失败：{type(exc).__name__}: {exc}"
            ) from exc
        self._loaded = True

    def detect(
        self,
        frame: np.ndarray,
        *,
        image_id: str,
        campus_scene: bool,
        conf: float = 0.25,
        high_conf: float = 0.55,
        image_size: int = 640,
        road_conf: float | None = None,
        helmet_conf: float | None = None,
        vehicle_conf: float = 0.005,
        vehicle_crop_conf: float = 0.005,
        vehicle_crop_top: float = 0.30,
        vehicle_crop_inference: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise TypeError("frame 必须是三维图像数组")
        if not isinstance(campus_scene, bool):
            raise TypeError("campus_scene 必须是布尔值")
        self.load()
        infer = get_symbol(self.config, "ebike_safety.detection", "infer")
        try:
            result = infer(
                frame,
                self._road_model,
                self._helmet_model,
                conf=conf,
                campus_scene=campus_scene,
                high_conf=high_conf,
                image_size=image_size,
                road_conf=road_conf,
                helmet_conf=helmet_conf,
                vehicle_conf=vehicle_conf,
                vehicle_crop_conf=vehicle_crop_conf,
                vehicle_crop_top=vehicle_crop_top,
                vehicle_crop_inference=vehicle_crop_inference,
            )
        except Exception as exc:
            raise RuntimeError(
                f"{image_id} 视觉检测失败：{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(result, dict):
            raise RuntimeError("旧工程 infer() 未返回字典")
        result = dict(result)
        result.setdefault("image_id", image_id)
        return result

