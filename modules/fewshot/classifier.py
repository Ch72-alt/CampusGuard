"""Adapter from helmet ROI crops to the verified HelmetML inference engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from ..integration.config import SystemConfig
from ..integration.legacy import get_symbol
from ..perception.roi_extractor import extract_roi


SUPPORTED_METHODS = ("A0", "A1", "A2", "A3", "A4", "A5")
SUPPORTED_TYPES = ("full-face", "half-face", "modular", "off-road")


def load_pil_image(path: str | Path) -> Image.Image:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"支持样本不存在：{path}")
    array = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if array is None:
        raise RuntimeError(f"支持样本无法解码：{path}")
    return Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))


def demo_support_paths(config: SystemConfig) -> tuple[list[Path], list[Path]]:
    """Return the five-shot demo support set shipped with course report 4."""

    root = config.fewshot_root / "demo_5shot_half_face"
    correct = sorted((root / "01_support_correct").glob("*.jpg"))
    incorrect = sorted((root / "02_support_incorrect").glob("*.jpg"))
    if len(correct) < 5 or len(incorrect) < 5:
        raise FileNotFoundError(
            f"五样本演示目录不完整：{root}（正确={len(correct)}，错误={len(incorrect)}）"
        )
    return correct[:5], incorrect[:5]


class HelmetFewShotClassifier:
    """Lazy CPU wrapper around ``helmet_inference.HelmetFewShotEngine``.

    The few-shot result is auxiliary evidence. It never overwrites the
    calibrated YOLO status consumed by BN, D-S or R01-R06.
    """

    def __init__(
        self,
        config: SystemConfig,
        *,
        engine: Any | None = None,
        threads: int = 4,
    ):
        self.config = config
        self._engine = engine
        self._threads = int(threads)
        self._engine_was_injected = engine is not None

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def load(self) -> None:
        if self._engine is not None:
            return
        if not self.config.fewshot_root.is_dir():
            raise FileNotFoundError(f"HelmetML 工程目录不存在：{self.config.fewshot_root}")
        engine_cls = get_symbol(
            self.config, "helmet_inference", "HelmetFewShotEngine"
        )
        self._engine = engine_cls(root=self.config.fewshot_root, threads=self._threads)

    def classify(
        self,
        frame: np.ndarray,
        v3_result: dict[str, Any],
        *,
        helmet_type: str,
        support_correct: Sequence[Path | Image.Image],
        support_incorrect: Sequence[Path | Image.Image],
        shot: int = 5,
        method: str = "A0",
        seed: int = 2026,
        padding_ratio: float = 0.08,
        include_all_methods: bool = False,
    ) -> dict[str, Any]:
        if helmet_type not in SUPPORTED_TYPES:
            raise ValueError(f"不支持的头盔类型：{helmet_type}")
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"不支持的 HelmetML 方法：{method}")
        if shot not in (1, 5):
            raise ValueError("shot 只能为 1 或 5")
        if len(support_correct) != shot or len(support_incorrect) != shot:
            raise ValueError(
                f"{shot}-shot 要求正确/错误支持图片各 {shot} 张"
            )

        def as_image(value: Path | Image.Image) -> Image.Image:
            return value if isinstance(value, Image.Image) else load_pil_image(value)

        correct_images = [as_image(value) for value in support_correct]
        incorrect_images = [as_image(value) for value in support_incorrect]
        helmets = [
            item
            for item in (v3_result.get("helmets") or [])
            if isinstance(item, dict) and item.get("box")
        ]
        if not helmets:
            return {
                "status": "skipped",
                "reason": "no_helmet_roi",
                "helmet_type": helmet_type,
                "method": method,
                "shot": shot,
                "predictions": [],
            }

        self.load()
        predictions = []
        for index, helmet in enumerate(helmets):
            extracted = extract_roi(
                frame,
                helmet["box"],
                padding_ratio=padding_ratio,
            )
            if extracted is None:
                predictions.append(
                    {
                        "roi_index": index,
                        "box": list(helmet["box"]),
                        "status": "invalid_roi",
                    }
                )
                continue
            roi_bgr, clipped_box = extracted
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            query = Image.fromarray(roi_rgb)
            try:
                all_methods = self._engine.predict_all(
                    helmet_type=helmet_type,
                    correct_support=correct_images,
                    incorrect_support=incorrect_images,
                    query=query,
                    shot=shot,
                    seed=seed,
                )
                selected = next(
                    (row for row in all_methods if row.get("method") == method),
                    None,
                )
                if selected is None:
                    raise RuntimeError(f"A0-A5 输出中缺少方法 {method}")
            except Exception as exc:
                predictions.append(
                    {
                        "roi_index": index,
                        "box": clipped_box,
                        "status": "inference_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            predictions.append(
                {
                    "roi_index": index,
                    "box": clipped_box,
                    "original_box": list(helmet["box"]),
                    "status": "ok",
                    "helmet_type": helmet_type,
                    "method": method,
                    "shot": shot,
                    **selected,
                    **(
                        {"all_methods": all_methods}
                        if include_all_methods
                        else {}
                    ),
                }
            )

        ok_count = sum(row.get("status") == "ok" for row in predictions)
        return {
            "status": "available" if ok_count else "unavailable",
            "reason": None if ok_count else "all_roi_inference_failed",
            "helmet_type": helmet_type,
            "method": method,
            "shot": shot,
            "predictions": predictions,
            "note": "相对匹配分数由类别距离转换，不是经校准概率；不覆盖YOLO风险输入。",
        }

