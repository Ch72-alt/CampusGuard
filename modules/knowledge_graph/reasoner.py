"""Traceable multi-hop explanation over the verified safety knowledge graph."""

from __future__ import annotations

from typing import Any

from ..integration.config import SystemConfig
from ..integration.legacy import get_symbol
from .descriptions import describe_entity, describe_entities


class SafetyKnowledgeReasoner:
    def __init__(
        self,
        config: SystemConfig,
        *,
        method: str | None = None,
        max_expansions: int = 100,
    ):
        self.config = config
        self.method = method or config.default_kg_method
        self.max_expansions = int(max_expansions)

    def build_graph(self, parallel_result: dict[str, Any]):
        get_symbol(
            self.config,
            "kg_reasoning.integration.scene_adapter",
            "build_graph_from_facts",
        )
        build = get_symbol(
            self.config,
            "kg_reasoning.integration.scene_adapter",
            "build_graph_from_facts",
        )
        return build(
            {"parallel": parallel_result},
            static_triples_path=self.config.static_triples,
        )

    @staticmethod
    def _path_relations(graph, edge_ids: list[str]) -> list[str]:
        relation_by_key = {}
        for _, _, key, data in graph.edges(keys=True, data=True):
            relation_by_key[str(key)] = data.get("relation", "unknown")
        return [relation_by_key.get(str(key), "unknown") for key in edge_ids]

    def _serialize_result(
        self,
        graph,
        query,
        result,
        diagnostics,
        *,
        method: str | None = None,
    ) -> dict[str, Any]:
        relations = self._path_relations(graph, result.path_edge_ids)
        nodes = []
        for node_id in result.path_node_ids:
            attrs = graph.nodes[node_id] if node_id in graph else {}
            nodes.append(
                {
                    "id": node_id,
                    "type": attrs.get("type"),
                    "description": describe_entity(
                        node_id,
                        attrs.get("type"),
                        attrs,
                    ),
                    "scene_id": attrs.get("scene_id"),
                    "needs_review": bool(attrs.get("needs_review", False)),
                    "ownership_ambiguous": bool(
                        attrs.get("ownership_ambiguous", False)
                    ),
                }
            )
        return {
            "qid": query.qid,
            "question": query.question,
            "algorithm": method or self.method,
            "status": result.status,
            "answer_entity_ids": list(result.answer_entity_ids),
            "answer_entities": describe_entities(
                list(result.answer_entity_ids),
                nodes,
            ),
            "path_nodes": nodes,
            "path_relations": relations,
            "path_hops": result.path_hops,
            "expanded_states": result.expanded_states,
            "examined_edges": result.examined_edges,
            "guard_rejections": diagnostics.guard_rejections,
            "guard_by_rule": dict(diagnostics.guard_by_rule),
            "runtime_ms": round(float(result.runtime_ms), 4),
        }

    def explain(self, parallel_result: dict[str, Any]) -> dict[str, Any]:
        get_symbol(
            self.config,
            "kg_reasoning.integration.scene_adapter",
            "inspect_graph",
        )
        inspect_graph = get_symbol(
            self.config,
            "kg_reasoning.integration.scene_adapter",
            "inspect_graph",
        )
        list_people = get_symbol(
            self.config,
            "kg_reasoning.integration.scene_adapter",
            "list_person_candidates",
        )
        guard_cls = get_symbol(
            self.config,
            "kg_reasoning.integration.campus_guard",
            "CampusSafetyGuard",
        )
        registry_cls = get_symbol(
            self.config,
            "kg_reasoning.integration.model_registry",
            "ModelRegistry",
        )
        query_from_template = get_symbol(
            self.config,
            "kg_reasoning.integration.query_factory",
            "query_from_template",
        )
        run_selected_method = get_symbol(
            self.config,
            "kg_reasoning.integration.c_search_adapter",
            "run_selected_method",
        )

        graph = self.build_graph(parallel_result)
        registry = registry_cls(self.config.legacy_root)
        scene_id = graph.graph["scene_id"]
        people = list(list_people(graph))
        queries = []
        for person_id in people:
            templates = (
                "3跳：该观测提示什么风险候选",
                "4跳：依据证据可给出什么建议措施",
            )
            if graph.nodes[person_id].get("needs_review"):
                templates = templates + ("复核：这条证据为什么需要复核",)
            for index, template in enumerate(templates, 1):
                qid = f"CG_{scene_id}_{person_id}_{index}"
                query = query_from_template(
                    qid=qid,
                    scene_id=scene_id,
                    start_entity=person_id,
                    template_name=template,
                )
                guard = guard_cls(strict_scene_check=True)
                try:
                    run = run_selected_method(
                        graph,
                        query,
                        self.method,
                        guard,
                        registry,
                        max_expansions=self.max_expansions,
                    )
                except Exception as exc:
                    queries.append(
                        {
                            "qid": qid,
                            "question": template,
                            "algorithm": self.method,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "answer_entity_ids": [],
                            "path_nodes": [],
                            "path_relations": [],
                        }
                    )
                else:
                    queries.append(
                        self._serialize_result(
                            graph,
                            query,
                            run.result,
                            run.diagnostics,
                            method=self.method,
                        )
                    )

        found = [row for row in queries if row.get("status") == "found"]
        explanations = []
        for row in found:
            if not row.get("path_nodes"):
                continue
            chain = " → ".join(node["id"] for node in row["path_nodes"])
            relation_chain = " / ".join(row.get("path_relations") or [])
            explanations.append(f"{chain}（{relation_chain}）")
        return {
            "status": "available",
            "method": self.method,
            "scene_id": scene_id,
            "graph": inspect_graph(graph),
            "person_candidates": people,
            "queries": queries,
            "found_query_count": len(found),
            "explanations": explanations,
            "note": "路径只来自当前图谱真实关系；no_path 不等于现实中没有风险。",
        }

    def public_queries(
        self,
        parallel_result: dict[str, Any],
        *,
        split: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return public questions for the current dynamic scene."""

        load_public = get_symbol(
            self.config,
            "kg_reasoning.integration.query_factory",
            "load_public_queries",
        )
        graph = self.build_graph(parallel_result)
        path = self.config.legacy_root / "kg_data" / "qa_public.jsonl"
        return load_public(
            path,
            scene_id=str(graph.graph.get("scene_id")),
            split=split,
        )

    def execute_query(
        self,
        parallel_result: dict[str, Any],
        *,
        template_name: str | None = None,
        start_entity: str | None = None,
        public_record: dict[str, Any] | None = None,
        method: str | None = None,
        max_expansions: int | None = None,
        mcts_budget: int = 100,
        llm_budget: int = 20,
        qid: str = "CG_UI",
    ) -> dict[str, Any]:
        """Execute one user-selected template or public question.

        Selection controls which graph query is searched. The graph, Guard and
        selected BFS/A*/MCTS/GA/ML implementation remain the original verified
        third-report components.
        """

        selected_method = method or self.method
        guard_cls = get_symbol(
            self.config,
            "kg_reasoning.integration.campus_guard",
            "CampusSafetyGuard",
        )
        registry_cls = get_symbol(
            self.config,
            "kg_reasoning.integration.model_registry",
            "ModelRegistry",
        )
        query_from_template = get_symbol(
            self.config,
            "kg_reasoning.integration.query_factory",
            "query_from_template",
        )
        query_from_public = get_symbol(
            self.config,
            "kg_reasoning.integration.query_factory",
            "query_from_public_record",
        )
        inspect_graph = get_symbol(
            self.config,
            "kg_reasoning.integration.scene_adapter",
            "inspect_graph",
        )
        run_selected_method = get_symbol(
            self.config,
            "kg_reasoning.integration.c_search_adapter",
            "run_selected_method",
        )

        graph = self.build_graph(parallel_result)
        if public_record is not None:
            query = query_from_public(public_record)
        else:
            if not template_name:
                raise ValueError("本体模板查询必须提供 template_name")
            if not start_entity:
                raise ValueError("本体模板查询必须提供 start_entity")
            query = query_from_template(
                qid=qid,
                scene_id=str(graph.graph["scene_id"]),
                start_entity=start_entity,
                template_name=template_name,
            )
        guard = guard_cls(strict_scene_check=True)
        registry = registry_cls(self.config.legacy_root)
        run = run_selected_method(
            graph,
            query,
            selected_method,
            guard,
            registry,
            max_expansions=int(max_expansions or self.max_expansions),
            mcts_budget=int(mcts_budget),
            llm_budget=int(llm_budget),
        )
        serialized = self._serialize_result(
            graph,
            query,
            run.result,
            run.diagnostics,
            method=selected_method,
        )
        serialized["query_constraints"] = {
            "scene_id": query.scene_id,
            "start_entity": query.start_entity,
            "target_type": query.target_type,
            "min_hops": query.min_hops,
            "max_hops": query.max_hops,
            "allowed_relations": list(query.allowed_relations),
            "required_relations": list(query.required_relations),
        }
        return {
            "status": "completed",
            "query": serialized,
            "graph": inspect_graph(graph),
        }

