"""Construct the integrated pipeline from resolved configuration."""

from __future__ import annotations

from .config import SystemConfig
from .pipeline import CampusSafetyPipeline
from ..fewshot.classifier import HelmetFewShotClassifier
from ..hybrid_reasoning.reasoner import HybridRiskReasoner
from ..knowledge_graph.reasoner import SafetyKnowledgeReasoner
from ..perception.association import ObjectAssociator
from ..perception.detector import HelmetDetector


def build_pipeline(
    config: SystemConfig,
    *,
    with_fewshot: bool = False,
) -> CampusSafetyPipeline:
    config.validate(allow_missing_fewshot=not with_fewshot)
    return CampusSafetyPipeline(
        detector=HelmetDetector(config),
        associator=ObjectAssociator(),
        fewshot_classifier=(
            HelmetFewShotClassifier(config) if with_fewshot else None
        ),
        risk_reasoner=HybridRiskReasoner(config),
        knowledge_reasoner=SafetyKnowledgeReasoner(config),
    )

