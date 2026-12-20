from __future__ import annotations

from modules.hybrid_reasoning.reasoner import (
    HybridRiskReasoner,
    assess_fewshot_agreement,
)
from modules.knowledge_graph.reasoner import SafetyKnowledgeReasoner
from tests.conftest import make_v3


def test_high_confidence_no_helmet_is_high_risk(config):
    reasoner = HybridRiskReasoner(config)
    result = reasoner.predict(
        make_v3("without_helmet"),
        image_id="risk_case",
        campus_scene=True,
    )
    assert result["hybrid_final_decision"]["level"] == "高风险"
    assert result["rule_result"]["fired_rules"] == ["R01"]
    assert result["rider_results"][0]["bn"]["available"] is True
    assert result["rider_results"][0]["ds"]["available"] is True
    views = result["reasoning_views"]
    assert [row["id"] for row in views["available_views"]] == [
        "hybrid",
        "rule",
        "bn",
        "ds",
        "compare",
    ]
    assert views["rule"]["fired_rules"] == ["R01"]
    assert views["bn"]["available_count"] == 2
    assert views["ds"]["available_count"] == 2


def test_knowledge_path_is_derived_from_graph(config):
    parallel = HybridRiskReasoner(config).predict(
        make_v3("without_helmet"),
        image_id="kg_case",
        campus_scene=True,
    )
    knowledge = SafetyKnowledgeReasoner(config).explain(parallel)
    answers = {
        answer
        for query in knowledge["queries"]
        if query["status"] == "found"
        for answer in query["answer_entity_ids"]
    }
    assert "RISK:helmet_missing" in answers
    assert "ACTION:safety_reminder" in answers
    assert knowledge["scene_id"] == "S_kg_case"


def test_selected_hop_query_and_public_questions(config):
    reasoner = SafetyKnowledgeReasoner(config)
    parallel = HybridRiskReasoner(config).predict(
        make_v3("without_helmet"),
        image_id="kg_case",
        campus_scene=True,
    )
    selected = reasoner.execute_query(
        parallel,
        template_name="3跳：该观测提示什么风险候选",
        start_entity="S_kg_case:P01",
        method="astar_fixed",
    )["query"]
    assert selected["status"] == "found"
    assert selected["answer_entity_ids"] == ["RISK:helmet_missing"]
    assert selected["answer_entities"][0]["description"] == "未佩戴头盔风险候选"
    assert selected["query_constraints"]["min_hops"] == 3

    demo_parallel = HybridRiskReasoner(config).predict(
        make_v3("without_helmet"),
        image_id="demo",
        campus_scene=True,
    )
    public = reasoner.public_queries(demo_parallel)
    assert len(public) == 10
    assert {row["min_hops"] for row in public} == {2, 3, 4}


def test_fewshot_disagreement_only_adds_review(config):
    parallel = HybridRiskReasoner(config).predict(
        make_v3("with_helmet"),
        image_id="review_case",
        campus_scene=True,
    )
    fewshot = {
        "status": "available",
        "predictions": [
            {
                "status": "ok",
                "original_box": [100.0, 20.0, 160.0, 80.0],
                "predicted_label": 1,
                "correct_score": 0.8,
            }
        ],
    }
    review = assess_fewshot_agreement(parallel, fewshot)
    assert review["fewshot_overrode_official_risk"] is False
    assert review["mismatch_count"] == 1
    assert review["integrated_level"] == "待复核"

