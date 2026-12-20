"""Unified frame-level orchestration."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..fewshot.classifier import HelmetFewShotClassifier
from ..hybrid_reasoning.reasoner import (
    HybridRiskReasoner,
    assess_fewshot_agreement,
)
from ..knowledge_graph.reasoner import SafetyKnowledgeReasoner
from ..perception.association import ObjectAssociator
from ..perception.detector import HelmetDetector
from .schemas import FrameResult, summarize_final


class CampusSafetyPipeline:
    """Run detection → association → optional few-shot → reasoning → graph."""

    def __init__(
        self,
        *,
        detector: HelmetDetector,
        associator: ObjectAssociator | None = None,
        fewshot_classifier: HelmetFewShotClassifier | None = None,
        risk_reasoner: HybridRiskReasoner,
        knowledge_reasoner: SafetyKnowledgeReasoner,
    ):
        self.detector = detector
        self.associator = associator or ObjectAssociator()
        self.fewshot_classifier = fewshot_classifier
        self.risk_reasoner = risk_reasoner
        self.knowledge_reasoner = knowledge_reasoner

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        frame_id: int,
        image_id: str | None = None,
        timestamp_seconds: float | None = None,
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
        fewshot_options: dict[str, Any] | None = None,
        source: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        image_id = image_id or f"frame_{frame_id:06d}"
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        v3 = self.detector.detect(
            frame,
            image_id=image_id,
            campus_scene=campus_scene,
            conf=conf,
            high_conf=high_conf,
            image_size=image_size,
            road_conf=road_conf,
            helmet_conf=helmet_conf,
            vehicle_conf=vehicle_conf,
            vehicle_crop_conf=vehicle_crop_conf,
            vehicle_crop_top=vehicle_crop_top,
            vehicle_crop_inference=vehicle_crop_inference,
        )
        timings["detection_association_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        association = self.associator.process(v3)
        timings["association_view_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        fewshot = {"status": "skipped", "reason": "disabled", "predictions": []}
        if fewshot_options and self.fewshot_classifier is not None:
            try:
                fewshot = self.fewshot_classifier.classify(frame, v3, **fewshot_options)
            except Exception as exc:
                fewshot = {
                    "status": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "predictions": [],
                }
        timings["fewshot_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        parallel = self.risk_reasoner.predict(
            v3,
            image_id=image_id,
            campus_scene=campus_scene,
            high_conf=high_conf,
        )
        timings["hybrid_reasoning_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        auxiliary = assess_fewshot_agreement(parallel, fewshot)
        timings["auxiliary_review_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        knowledge = self.knowledge_reasoner.explain(parallel)
        timings["knowledge_graph_ms"] = (time.perf_counter() - t0) * 1000

        final = summarize_final(
            v3=v3,
            parallel=parallel,
            fewshot=fewshot,
            auxiliary=auxiliary,
            knowledge=knowledge,
        )
        timings["total_ms"] = (time.perf_counter() - started) * 1000
        result = FrameResult(
            schema_version="campusguard-frame-v1",
            frame_id=int(frame_id),
            image_id=image_id,
            timestamp_seconds=timestamp_seconds,
            source=dict(source or {}),
            detection=v3,
            association=association,
            fewshot=fewshot,
            risk=parallel,
            auxiliary_review=auxiliary,
            knowledge=knowledge,
            final_result=final,
            timings_ms={key: round(value, 4) for key, value in timings.items()},
        )
        return result.to_dict()

    def process_v3(
        self,
        v3: dict[str, Any],
        frame: np.ndarray | None,
        *,
        frame_id: int,
        image_id: str | None = None,
        campus_scene: bool,
        high_conf: float = 0.55,
        fewshot_options: dict[str, Any] | None = None,
        source: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run downstream stages for an already computed legacy V3 record."""

        started = time.perf_counter()
        image_id = image_id or str(v3.get("image_id") or f"frame_{frame_id:06d}")
        timings: dict[str, float] = {}
        association = self.associator.process(v3)

        t0 = time.perf_counter()
        fewshot = {"status": "skipped", "reason": "disabled", "predictions": []}
        if fewshot_options and frame is not None and self.fewshot_classifier is not None:
            try:
                fewshot = self.fewshot_classifier.classify(frame, v3, **fewshot_options)
            except Exception as exc:
                fewshot = {
                    "status": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "predictions": [],
                }
        timings["fewshot_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        parallel = self.risk_reasoner.predict(
            v3,
            image_id=image_id,
            campus_scene=campus_scene,
            high_conf=high_conf,
        )
        timings["hybrid_reasoning_ms"] = (time.perf_counter() - t0) * 1000
        auxiliary = assess_fewshot_agreement(parallel, fewshot)

        t0 = time.perf_counter()
        knowledge = self.knowledge_reasoner.explain(parallel)
        timings["knowledge_graph_ms"] = (time.perf_counter() - t0) * 1000
        final = summarize_final(
            v3=v3,
            parallel=parallel,
            fewshot=fewshot,
            auxiliary=auxiliary,
            knowledge=knowledge,
        )
        timings["total_ms"] = (time.perf_counter() - started) * 1000
        return FrameResult(
            schema_version="campusguard-frame-v1",
            frame_id=int(frame_id),
            image_id=image_id,
            timestamp_seconds=None,
            source=dict(source or {}),
            detection=v3,
            association=association,
            fewshot=fewshot,
            risk=parallel,
            auxiliary_review=auxiliary,
            knowledge=knowledge,
            final_result=final,
            timings_ms={key: round(value, 4) for key, value in timings.items()},
        ).to_dict()

