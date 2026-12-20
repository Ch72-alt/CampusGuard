from __future__ import annotations

import numpy as np

from modules.hybrid_reasoning.reasoner import HybridRiskReasoner
from modules.integration.pipeline import CampusSafetyPipeline
from modules.knowledge_graph.reasoner import SafetyKnowledgeReasoner
from modules.perception.association import ObjectAssociator
from tests.conftest import make_v3


class StubDetector:
    def __init__(self, config):
        self.config = config

    def detect(self, frame, **kwargs):
        data = make_v3("without_helmet")
        data["image_id"] = kwargs["image_id"]
        return data


def test_pipeline_contract_without_models(config):
    pipeline = CampusSafetyPipeline(
        detector=StubDetector(config),
        associator=ObjectAssociator(),
        risk_reasoner=HybridRiskReasoner(config),
        knowledge_reasoner=SafetyKnowledgeReasoner(config),
    )
    result = pipeline.process_frame(
        np.zeros((100, 120, 3), dtype=np.uint8),
        frame_id=7,
        image_id="contract_case",
        campus_scene=True,
    )
    assert result["schema_version"] == "campusguard-frame-v1"
    assert result["final_result"]["official_risk_level"] == "高风险"
    assert result["final_result"]["recommended_actions"] == [
        "ACTION:safety_reminder"
    ]
    assert result["timings_ms"]["total_ms"] >= 0

