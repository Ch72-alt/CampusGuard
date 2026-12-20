"""CampusGuard unified Streamlit system.

One application exposes four course-report modules and an integrated view:
1. YOLOv10 helmet detection and V3 association.
2. Rule / Bayesian / D-S hybrid risk reasoning.
3. Knowledge-graph multi-hop explanation.
4. HelmetML few-shot recognition and consistency review.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from modules.fewshot.classifier import (
    HelmetFewShotClassifier,
    demo_support_paths,
)
from modules.integration.config import SystemConfig
from modules.integration.factory import build_pipeline
from modules.integration.legacy import get_symbol
from modules.experiments.loader import load_all_results
from modules.experiments import charts as experiment_charts
from modules.experiments.error_cases import (
    episode_method_metrics,
    load_episode_record,
    typical_episode_table,
)
from modules.knowledge_graph.descriptions import describe_entity, describe_entities


ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="CampusGuard 校园头盔安全检测系统",
    page_icon="🛵",
    layout="wide",
)
st.title("CampusGuard：校园电动车头盔安全检测系统")
st.caption(
    "第一次 YOLOv10 检测 · 第二次混合风险推理 · 第三次知识图谱 · 第四次小样本识别"
)


@st.cache_resource(show_spinner="正在读取系统配置")
def get_config() -> SystemConfig:
    return SystemConfig.load(project_root=ROOT)


@st.cache_resource(show_spinner="正在准备 CampusGuard 综合链路")
def get_pipeline(with_fewshot: bool):
    return build_pipeline(get_config(), with_fewshot=with_fewshot)


@st.cache_resource(show_spinner="正在准备 HelmetML 小样本模块")
def get_fewshot_classifier() -> HelmetFewShotClassifier:
    return HelmetFewShotClassifier(get_config())


def decode_image(raw: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def pil_from_upload(upload) -> Image.Image | None:
    try:
        return Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
    except Exception:
        return None


def dot_quote(value: str) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def graph_to_dot(graph: nx.MultiDiGraph) -> str:
    colors = {
        "Scene": "#dbeafe",
        "PersonCandidate": "#dcfce7",
        "VehicleCandidate": "#fef3c7",
        "HeadEvidence": "#f3e8ff",
        "ObservationType": "#e0f2fe",
        "RiskCandidate": "#fee2e2",
        "ReviewReason": "#ffedd5",
        "ActionRecommendation": "#ccfbf1",
        "Rule": "#e5e7eb",
    }
    lines = [
        "digraph CampusGuard {",
        'rankdir=LR; graph [fontname="Microsoft YaHei", bgcolor="white"];',
        'node [shape=box, style="rounded,filled", fontname="Microsoft YaHei", '
        'fontsize=9, color="#8aa0b2"];',
        'edge [fontname="Microsoft YaHei", fontsize=8, color="#657b8c"];',
    ]
    for node_id, attrs in graph.nodes(data=True):
        node_type = str(attrs.get("type", "Unknown"))
        lines.append(
            f"{dot_quote(node_id)} [label={dot_quote(node_id)}, "
            f"fillcolor={dot_quote(colors.get(node_type, '#f3f4f6'))}];"
        )
    for source, target, _, attrs in graph.edges(keys=True, data=True):
        relation = str(attrs.get("relation", "unknown"))
        lines.append(
            f"{dot_quote(source)} -> {dot_quote(target)} "
            f"[label={dot_quote(relation)}];"
        )
    lines.append("}")
    return "\n".join(lines)


def execute_selected_kg_query(
    reasoner_obj,
    parallel_result: dict[str, Any],
    *,
    template_name: str | None,
    start_entity: str | None,
    public_record: dict[str, Any] | None,
    method: str,
    max_expansions: int,
) -> dict[str, Any]:
    """Execute a selected query with a fallback for stale Streamlit modules."""

    if hasattr(reasoner_obj, "execute_query"):
        return reasoner_obj.execute_query(
            parallel_result,
            template_name=template_name,
            start_entity=start_entity,
            public_record=public_record,
            method=method,
            max_expansions=max_expansions,
        )

    # Compatibility path for a long-running Streamlit process that still has
    # the previous SafetyKnowledgeReasoner class in sys.modules.
    graph = reasoner_obj.build_graph(parallel_result)
    query_from_template = get_symbol(
        config,
        "kg_reasoning.integration.query_factory",
        "query_from_template",
    )
    query_from_public = get_symbol(
        config,
        "kg_reasoning.integration.query_factory",
        "query_from_public_record",
    )
    guard_cls = get_symbol(
        config,
        "kg_reasoning.integration.campus_guard",
        "CampusSafetyGuard",
    )
    registry_cls = get_symbol(
        config,
        "kg_reasoning.integration.model_registry",
        "ModelRegistry",
    )
    run_selected_method = get_symbol(
        config,
        "kg_reasoning.integration.c_search_adapter",
        "run_selected_method",
    )
    inspect_graph = get_symbol(
        config,
        "kg_reasoning.integration.scene_adapter",
        "inspect_graph",
    )
    if public_record is not None:
        query = query_from_public(public_record)
    else:
        query = query_from_template(
            qid="CG_UI",
            scene_id=str(graph.graph["scene_id"]),
            start_entity=start_entity,
            template_name=template_name,
        )
    run = run_selected_method(
        graph,
        query,
        method,
        guard_cls(strict_scene_check=True),
        registry_cls(config.legacy_root),
        max_expansions=int(max_expansions),
    )
    relation_by_key = {
        str(key): str(attrs.get("relation", "unknown"))
        for _, _, key, attrs in graph.edges(keys=True, data=True)
    }
    nodes = []
    for node_id in run.result.path_node_ids:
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
    serialized = {
        "qid": query.qid,
        "question": query.question,
        "algorithm": method,
        "status": run.result.status,
        "answer_entity_ids": list(run.result.answer_entity_ids),
        "answer_entities": describe_entities(
            list(run.result.answer_entity_ids),
            nodes,
        ),
        "path_nodes": nodes,
        "path_relations": [
            relation_by_key.get(str(key), "unknown")
            for key in run.result.path_edge_ids
        ],
        "path_hops": run.result.path_hops,
        "expanded_states": run.result.expanded_states,
        "examined_edges": run.result.examined_edges,
        "guard_rejections": run.diagnostics.guard_rejections,
        "guard_by_rule": dict(run.diagnostics.guard_by_rule),
        "runtime_ms": round(float(run.result.runtime_ms), 4),
        "query_constraints": {
            "scene_id": query.scene_id,
            "start_entity": query.start_entity,
            "target_type": query.target_type,
            "min_hops": query.min_hops,
            "max_hops": query.max_hops,
            "allowed_relations": list(query.allowed_relations),
            "required_relations": list(query.required_relations),
        },
    }
    return {
        "status": "completed",
        "query": serialized,
        "graph": inspect_graph(graph),
    }


def risk_style(level: str | None):
    if level == "高风险":
        return st.error, "高风险"
    if level == "待复核" or not level:
        return st.warning, "待复核"
    return st.success, level


def show_chart(figure) -> None:
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


config = get_config()
missing = config.missing_runtime_resources()
if missing:
    st.error("运行资源不完整：" + "；".join(f"{key}: {value}" for key, value in missing.items()))
    st.stop()


NAVIGATION = [
    "综合工作台",
    "① YOLOv10 头盔检测",
    "② 混合风险推理",
    "③ 知识图谱多跳推理",
    "④ HelmetML 小样本",
    "实验结果与消融分析",
    "系统模块与运行状态",
]

with st.sidebar:
    st.header("系统导航")
    page = st.radio("选择模块", NAVIGATION, label_visibility="collapsed")
    st.divider()
    st.subheader("统一检测参数")
    campus_scene = st.checkbox("已确认校园电动车场景", value=True)
    conf = st.slider("人员检测阈值", 0.10, 0.70, 0.25, 0.05)
    high_conf = st.slider("高风险头盔阈值", 0.40, 0.95, 0.55, 0.05)
    image_size = st.select_slider("推理尺寸", [320, 416, 512, 640], value=640)
    integrated_fewshot = st.toggle(
        "综合运行时启用第四模块",
        value=False,
        help="开启后，对每个检测到的头盔 ROI 调用 HelmetML；仅作一致性复核。",
    )
    integrated_method = st.selectbox(
        "综合运行小样本方法",
        ["A0", "A1", "A2", "A3", "A4", "A5"],
        index=0,
    )


with st.container(border=True):
    st.markdown("### 上传待检测图片")
    st.caption("支持 JPG、JPEG、PNG。上传后点击右侧按钮，四个模块会依次执行。")
    upload_col, button_col, clear_col = st.columns([5, 1.4, 1.2], vertical_alignment="bottom")
    with upload_col:
        upload = st.file_uploader(
            "选择校园电动车图片",
            type=["jpg", "jpeg", "png"],
            key="campusguard_image",
            label_visibility="collapsed",
        )
    with button_col:
        run_clicked = st.button(
            "运行综合检测",
            type="primary",
            use_container_width=True,
            disabled=upload is None,
        )
    with clear_col:
        clear_clicked = st.button(
            "清除结果",
            use_container_width=True,
            disabled=st.session_state.get("cg_result") is None,
        )
    if clear_clicked:
        for key in ("cg_result", "cg_frame", "cg_hash", "cg_name", "cg_fewshot_run"):
            st.session_state.pop(key, None)
        st.rerun()


current_hash = hashlib.sha256(upload.getvalue()).hexdigest() if upload else None
if run_clicked and upload is not None:
    frame = decode_image(upload.getvalue())
    if frame is None:
        st.error("上传图片无法解码")
    else:
        fewshot_options = None
        if integrated_fewshot:
            try:
                correct, incorrect = demo_support_paths(config)
                fewshot_options = {
                    "helmet_type": "half-face",
                    "support_correct": correct,
                    "support_incorrect": incorrect,
                    "shot": 5,
                    "method": integrated_method,
                    "seed": 2026,
                }
            except Exception as exc:
                st.warning(f"小样本演示支持集不可用：{exc}")
        with st.spinner("正在执行检测、风险推理、图谱解释和小样本复核"):
            result = get_pipeline(integrated_fewshot).process_frame(
                frame,
                frame_id=1,
                image_id=Path(upload.name).stem,
                campus_scene=campus_scene,
                conf=conf,
                high_conf=high_conf,
                image_size=image_size,
                fewshot_options=fewshot_options,
                source={
                    "input_type": "streamlit_image",
                    "filename": upload.name,
                },
            )
        st.session_state["cg_result"] = result
        st.session_state["cg_frame"] = frame
        st.session_state["cg_hash"] = current_hash
        st.session_state["cg_name"] = upload.name


def current_result() -> dict[str, Any] | None:
    if upload is None or st.session_state.get("cg_hash") != current_hash:
        return None
    return st.session_state.get("cg_result")


def no_result_prompt() -> None:
    st.info("请在上方“上传待检测图片”区域选择图片，然后点击“运行综合检测”。")


def render_image_pair(frame: np.ndarray, result: dict[str, Any]) -> None:
    annotate_fn = get_symbol(config, "ebike_safety.detection", "annotate")
    annotated = annotate_fn(frame, result["detection"])
    left, right = st.columns(2)
    with left:
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="原始输入", use_column_width=True)
    with right:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="YOLOv10＋V3 标注", use_column_width=True)


result = current_result()
frame = st.session_state.get("cg_frame")


if page == "综合工作台":
    st.subheader("四模块统一工作台")
    st.write(
        "同一张输入图片依次进入：第一次 YOLOv10 检测与关联、第二次规则/BN/D-S 混合推理、"
        "第三次知识图谱解释，以及可选的第四次 HelmetML 小样本一致性复核。"
    )
    if result is None:
        no_result_prompt()
    else:
        render_image_pair(frame, result)
        final = result["final_result"]
        risk = result["risk"].get("hybrid_final_decision") or {}
        fewshot = result["fewshot"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("① 人员 / 候选骑行者", f"{final['person_count']} / {final['rider_candidate_count']}")
        c2.metric("② 综合风险", final["official_risk_level"] or "待复核")
        c3.metric("③ 图谱命中路径", final["reasoning_path_count"])
        c4.metric("④ 小样本状态", fewshot.get("status", "skipped"))
        warn_ui, level = risk_style(final["official_risk_level"])
        warn_ui(f"最终风险级别：{level}")
        st.write("触发规则：", "、".join(final.get("fired_rules") or []) or "无")
        st.write("建议动作：", "、".join(final.get("recommended_actions") or []) or "无")
        if result["auxiliary_review"].get("mismatch_count", 0):
            st.warning(
                f"小样本与 YOLO 存在 {result['auxiliary_review']['mismatch_count']} 处不一致，"
                "已增加人工复核标记。"
            )
        with st.expander("查看四模块完整结构化结果"):
            st.json(
                {
                    "first_perception": {
                        "persons": final["person_count"],
                        "vehicles": final["vehicle_count"],
                        "helmets": final["helmet_box_count"],
                    },
                    "second_risk": risk,
                    "third_knowledge": result["knowledge"],
                    "fourth_fewshot": result["fewshot"],
                    "auxiliary_review": result["auxiliary_review"],
                }
            )
        st.download_button(
            "下载完整 JSON",
            json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
            "campusguard_four_modules.json",
            "application/json",
        )


elif page == "① YOLOv10 头盔检测":
    st.subheader("第一次汇报：YOLOv10 目标检测与 V3 空间关联")
    st.caption("回答：画面中检测到什么目标，以及人员—两轮车—头盔之间能否形成可靠关联。")
    if result is None:
        no_result_prompt()
    else:
        render_image_pair(frame, result)
        detection = result["detection"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("人员框", result["final_result"]["person_count"])
        m2.metric("车辆框", result["detection"]["diagnostics"].get("vehicle_boxes", 0))
        m3.metric("头盔状态框", len(detection.get("helmets") or []))
        m4.metric("候选骑行者", len(detection.get("riders") or []))
        with st.expander("人员与车辆检测框", expanded=True):
            rows = [
                {
                    "类别": item.get("class_name"),
                    "置信度": item.get("confidence"),
                    "x1": item.get("box", [None] * 4)[0],
                    "y1": item.get("box", [None] * 4)[1],
                    "x2": item.get("box", [None] * 4)[2],
                    "y2": item.get("box", [None] * 4)[3],
                }
                for item in detection.get("roads") or []
                if isinstance(item, dict)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        with st.expander("头盔状态框与未归属证据", expanded=True):
            st.dataframe(
                pd.DataFrame(detection.get("helmets") or []),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                f"未关联头盔框：{len(detection.get('unmatched_helmets') or [])}；"
                "未关联证据不会直接触发高风险。"
            )
        with st.expander("V3 人员—车辆—头盔关联", expanded=True):
            rider_rows = [
                {
                    "佩戴状态": rider.get("status"),
                    "人车评分": rider.get("vehicle_score"),
                    "头部归属评分": rider.get("helmet_evidence_score"),
                    "头盔框置信度": (rider.get("helmet") or {}).get("confidence"),
                    "说明": rider.get("reason"),
                }
                for rider in detection.get("riders") or []
            ]
            st.dataframe(pd.DataFrame(rider_rows), use_container_width=True, hide_index=True)
        triples = get_symbol(config, "ebike_safety.knowledge", "TRIPLES")
        rules = get_symbol(config, "ebike_safety.knowledge", "RULES")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**第一次汇报：语义网络三元组**")
            st.dataframe(
                pd.DataFrame(triples, columns=["主体", "关系", "客体"]),
                use_container_width=True,
                hide_index=True,
            )
        with col2:
            st.markdown("**安全规则定义**")
            st.dataframe(
                pd.DataFrame(rules, columns=["编号", "条件", "结论"]),
                use_container_width=True,
                hide_index=True,
            )


elif page == "② 混合风险推理":
    st.subheader("第二次汇报：规则、贝叶斯网络、D-S 与混合风险决策")
    st.caption(
        "原始逻辑是规则、BN、D-S 并行分析后再执行选择性混合决策。"
        "这里可以选择查看某一个模型/方法，不会改变底层算法或最终结论。"
    )
    if result is None:
        no_result_prompt()
    else:
        risk = result["risk"]
        views = risk.get("reasoning_views") or {}
        rule = risk.get("rule_result") or {}
        hybrid = risk.get("hybrid_final_decision") or {}
        view_labels = {
            "hybrid": "混合选择性决策（最终）",
            "rule": "确定性规则 R01–R06",
            "bn": "贝叶斯网络（BN）",
            "ds": "D-S 证据理论",
            "compare": "全部推理方法并行对比",
        }
        selected_view = st.selectbox(
            "选择要查看的推理模型 / 方法",
            options=list(view_labels),
            format_func=lambda key: view_labels[key],
            index=0,
        )

        if selected_view == "hybrid":
            st.markdown("#### 选择性混合决策")
            a, b, c, d = st.columns(4)
            a.metric("最终级别", hybrid.get("level") or "待复核")
            b.metric("需要复核", "是" if hybrid.get("needs_review") else "否")
            c.metric("阈值版本", hybrid.get("threshold_version") or "未知")
            d.metric("独立证据融合", "是" if hybrid.get("independent_evidence_fusion") else "否")
            warn_ui, level = risk_style(hybrid.get("level"))
            warn_ui(f"混合推理最终结论：{level}")
            st.write("决策方法：", hybrid.get("method") or "未返回")
            st.write(
                "决策依据：",
                "、".join(hybrid.get("decision_basis") or []) or "无",
            )
            if hybrid.get("reasons"):
                st.markdown("**综合判断理由**")
                for reason in hybrid["reasons"]:
                    st.write("• " + str(reason))
            if hybrid.get("review_reasons"):
                st.markdown("**人工复核原因**")
                for reason in hybrid["review_reasons"]:
                    st.write("• " + str(reason))
            rider_decisions = hybrid.get("rider_decisions") or []
            if rider_decisions:
                st.markdown("**逐候选骑行者决策**")
                decision_rows = [
                    {
                        "候选": row.get("sample_id"),
                        "级别": row.get("level"),
                        "需复核": row.get("needs_review"),
                        "理由": "；".join(row.get("reasons") or []),
                    }
                    for row in rider_decisions
                ]
                st.dataframe(
                    pd.DataFrame(decision_rows),
                    use_container_width=True,
                    hide_index=True,
                )
            st.caption(
                "混合决策不是把规则、BN、D-S 分数简单平均，而是采用 R01/R05 等规则约束、"
                "证据可用性检查和选择性复核。"
            )

        elif selected_view == "rule":
            st.markdown("#### 确定性规则推理 R01–R06")
            rule_view = views.get("rule") or {
                "level": rule.get("level"),
                "fired_rules": rule.get("fired_rules") or [],
                "reasons": rule.get("reasons") or [],
                "facts": rule.get("facts") or {},
                "derivation_trace": rule.get("derivation_trace") or [],
            }
            a, b, c, d = st.columns(4)
            a.metric("规则级别", rule_view.get("level") or "未知")
            b.metric("触发规则", "、".join(rule_view.get("fired_rules") or []) or "无")
            c.metric("解释条数", len(rule_view.get("reasons") or []))
            d.metric("候选骑行者", (rule_view.get("facts") or {}).get("rider_count", 0))
            st.write("触发规则：", "、".join(rule_view.get("fired_rules") or []) or "无")
            if rule_view.get("reasons"):
                st.markdown("**规则解释**")
                for reason in rule_view["reasons"]:
                    st.write("• " + str(reason))
            trace = rule_view.get("derivation_trace") or []
            if trace:
                st.markdown("**前向推理推导轨迹**")
                st.dataframe(
                    pd.DataFrame(trace),
                    use_container_width=True,
                    hide_index=True,
                )
            with st.expander("查看规则事实与完整结果"):
                st.json(
                    {
                        "facts": rule_view.get("facts"),
                        "rule_result": rule,
                    }
                )

        elif selected_view == "bn":
            st.markdown("#### 贝叶斯网络（BN）后验概率")
            bn_view = views.get("bn") or {"rows": [], "available_count": 0, "total_count": 0}
            a, b = st.columns(2)
            a.metric("可用 BN 结果", bn_view.get("available_count", 0))
            b.metric("待评估证据", bn_view.get("total_count", 0))
            bn_rows = bn_view.get("rows") or []
            if bn_rows:
                st.dataframe(
                    pd.DataFrame(bn_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                st.markdown("**如何阅读概率**")
                st.write(
                    "“未戴概率”表示：在给定当前头盔观测和校准后的条件概率表下，"
                    "模型对“未佩戴头盔”状态给出的后验概率；“佩戴概率”与其互补。"
                )
            else:
                st.info("当前没有可用的 BN 评估对象。")
            st.caption(
                "BN 只在头盔状态、归属和模型参数有效时可计算；缺失或歧义证据不会被伪造为概率。"
            )

        elif selected_view == "ds":
            st.markdown("#### Dempster–Shafer（D-S）证据评估")
            ds_view = views.get("ds") or {"rows": [], "available_count": 0, "total_count": 0}
            a, b = st.columns(2)
            a.metric("可用 D-S 结果", ds_view.get("available_count", 0))
            b.metric("待评估证据", ds_view.get("total_count", 0))
            ds_rows = ds_view.get("rows") or []
            if ds_rows:
                st.dataframe(
                    pd.DataFrame(ds_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                st.markdown("**如何阅读质量分配**")
                st.write(
                    "m(未戴)、m(佩戴)、m(未知) 构成基本概率分配；Belief 是某假设的确定下界，"
                    "Plausibility 是上界，[Bel, Pl] 区间保留“无法判断”的质量。"
                )
            else:
                st.info("当前没有可用的 D-S 评估对象。")
            st.caption(
                "当前 BN 与 D-S 读取同一 YOLO 观测，因此不把两者宣称为独立证据源；"
                "conflict_k 只在真正的多源组合场景中才有意义。"
            )

        else:
            st.markdown("#### 规则、BN、D-S 与混合决策并行对比")
            comparison_rows = []
            for row in views.get("comparison") or []:
                comparison_rows.append(
                    {
                        "方法/模型": row.get("方法/模型"),
                        "本次输出": json.dumps(
                            row.get("本次输出") or {},
                            ensure_ascii=False,
                        ),
                        "状态": row.get("状态"),
                        "主要作用": row.get("定位"),
                    }
                )
            st.dataframe(
                pd.DataFrame(comparison_rows),
                use_container_width=True,
                hide_index=True,
            )
            st.info(views.get("note") or (
                "规则、BN 与 D-S 并行运行，最后由混合决策选择风险、无明确违规或待复核。"
            ))
            a, b, c, d = st.columns(4)
            a.metric("规则", rule.get("level") or "未知")
            a.caption("、".join(rule.get("fired_rules") or []) or "无触发")
            b.metric("BN 可用", f"{(views.get('bn') or {}).get('available_count', 0)} / {(views.get('bn') or {}).get('total_count', 0)}")
            c.metric("D-S 可用", f"{(views.get('ds') or {}).get('available_count', 0)} / {(views.get('ds') or {}).get('total_count', 0)}")
            d.metric("混合决策", hybrid.get("level") or "待复核")

        with st.expander("查看原始规则、BN、D-S 与混合决策 JSON"):
            st.json(
                {
                    "rule_result": rule,
                    "rider_results": risk.get("rider_results"),
                    "head_results": risk.get("head_results"),
                    "hybrid_final_decision": hybrid,
                    "reasoning_views": views,
                }
            )


elif page == "③ 知识图谱多跳推理":
    st.subheader("第三次汇报：动态场景图谱、A* 多跳搜索与专家 Guard")
    st.caption("回答：风险或复核结论对应哪些真实实体、关系和可追溯路径。")
    if result is None:
        no_result_prompt()
    else:
        knowledge = result["knowledge"]
        graph_info = knowledge.get("graph") or {}
        a, b, c, d = st.columns(4)
        a.metric("场景", knowledge.get("scene_id"))
        b.metric("节点 / 边", f"{graph_info.get('node_count', 0)} / {graph_info.get('edge_count', 0)}")
        c.metric("候选人员", len(knowledge.get("person_candidates") or []))
        d.metric("命中查询", knowledge.get("found_query_count", 0))
        try:
            graph = get_pipeline(integrated_fewshot).knowledge_reasoner.build_graph(result["risk"])
            st.graphviz_chart(graph_to_dot(graph), use_container_width=True)
        except Exception as exc:
            st.caption(f"交互图暂不可用：{exc}")

        st.markdown("#### 选择几跳问答并执行搜索")
        source = st.radio(
            "问答来源",
            ["按跳数选择问答（本体模板）", "公开问答集（无 Gold）"],
            horizontal=True,
            key="kg_query_source",
        )
        hop_choice = st.selectbox(
            "选择跳数",
            ["2 跳", "3 跳", "4 跳", "辅助复核（1–2 跳）"],
            key="kg_hop_choice",
        )
        template_labels = {
            "2跳：头部证据属于什么观测": "2跳问答：头部证据属于什么观测类型？",
            "3跳：该观测提示什么风险候选": "3跳问答：该观测可能提示什么风险？",
            "4跳：依据证据可给出什么建议措施": "4跳问答：依据证据应给出什么建议措施？",
            "复核：这条证据为什么需要复核": "辅助复核：这条证据为什么需要人工复核？",
        }
        templates = get_symbol(
            config,
            "kg_reasoning.integration.query_factory",
            "QUERY_TEMPLATES",
        )
        if hop_choice == "2 跳":
            filtered_templates = [
                name for name in templates
                if 2 <= templates[name]["min_hops"] <= templates[name]["max_hops"] <= 2
                and not name.startswith("复核")
            ]
        elif hop_choice == "3 跳":
            filtered_templates = [
                name for name in templates
                if 3 <= templates[name]["min_hops"] <= templates[name]["max_hops"] <= 3
                and not name.startswith("复核")
            ]
        elif hop_choice == "4 跳":
            filtered_templates = [
                name for name in templates
                if 4 <= templates[name]["min_hops"] <= templates[name]["max_hops"] <= 4
                and not name.startswith("复核")
            ]
        else:
            filtered_templates = [
                name for name in templates if name.startswith("复核")
            ]

        selected_template = None
        selected_record = None
        selected_entity = None
        if source.startswith("按跳数"):
            start_entities = list(knowledge.get("person_candidates") or [])
            if not start_entities:
                st.warning("当前场景没有可作为查询起点的人员候选实体。")
            elif not filtered_templates:
                st.warning("当前跳数没有可用的问答模板。")
            else:
                q1, q2 = st.columns(2)
                with q1:
                    selected_entity = st.selectbox(
                        "起点实体",
                        start_entities,
                        key="kg_start_entity",
                    )
                with q2:
                    selected_template = st.selectbox(
                        "对应问题",
                        filtered_templates,
                        format_func=lambda name: template_labels.get(name, name),
                        key="kg_template_question",
                    )
                template_cfg = templates.get(selected_template) or {}
                st.caption(
                    f"跳数范围：{template_cfg.get('min_hops')}–{template_cfg.get('max_hops')}；"
                    f"目标类型：{template_cfg.get('target_type')}；"
                    "必需关系："
                    + " → ".join(template_cfg.get("required_relations") or ())
                )
        else:
            try:
                public_records = get_pipeline(
                    integrated_fewshot
                ).knowledge_reasoner.public_queries(result["risk"])
            except Exception as exc:
                public_records = []
                st.caption(f"公开问答读取失败：{exc}")
            if hop_choice.startswith("辅助复核"):
                public_records = []
            elif hop_choice == "2 跳":
                public_records = [
                    row for row in public_records
                    if row.get("min_hops") == row.get("max_hops") == 2
                ]
            elif hop_choice == "3 跳":
                public_records = [
                    row for row in public_records
                    if row.get("min_hops") == row.get("max_hops") == 3
                ]
            elif hop_choice == "4 跳":
                public_records = [
                    row for row in public_records
                    if row.get("min_hops") == row.get("max_hops") == 4
                ]
            if not public_records:
                st.info(
                    "当前场景没有该跳数的公开问答。公开问答主要覆盖 S_demo、S_03、S_08、S_16；"
                    "其他演示图片可使用左侧“本体模板”。"
                )
            else:
                selected_index = st.selectbox(
                    "对应公开问题",
                    list(range(len(public_records))),
                    format_func=lambda idx: (
                        f"{public_records[idx]['qid']}｜"
                        f"{public_records[idx]['question']}"
                    ),
                    key="kg_public_question",
                )
                selected_record = public_records[selected_index]
                st.caption(
                    f"起点：{selected_record.get('start_entity')}；"
                    f"目标：{selected_record.get('target_type')}；"
                    f"跳数：{selected_record.get('min_hops')}–{selected_record.get('max_hops')}"
                )

        methods = get_symbol(
            config,
            "kg_reasoning.integration.c_search_adapter",
            "METHODS",
        )
        registry_cls = get_symbol(
            config,
            "kg_reasoning.integration.model_registry",
            "ModelRegistry",
        )
        model_registry = registry_cls(config.legacy_root)
        ml_status = model_registry.ml_status()
        llm_status = model_registry.llm_status()
        method_col, budget_col, run_col = st.columns(
            [2.2, 1.2, 1.2],
            vertical_alignment="bottom",
        )
        with method_col:
            search_method = st.selectbox(
                "搜索方法 / 模型",
                list(methods),
                index=list(methods).index("astar_fixed")
                if "astar_fixed" in methods else 0,
                format_func=lambda key: methods[key],
                key="kg_search_method",
            )
        with budget_col:
            max_expansions = st.number_input(
                "最大扩展节点",
                min_value=10,
                max_value=2000,
                value=200,
                step=10,
                key="kg_max_expansions",
            )
        uses_llm = "llm" in search_method
        confirm_llm = False
        if uses_llm:
            st.warning("当前方法需要本地 Ollama 真实 LLM，必须明确允许真实请求。")
            confirm_llm = st.checkbox(
                "允许执行真实 LLM 请求（不发送 Gold）",
                value=False,
                key="kg_confirm_llm",
            )
        if "ml" in search_method and not ml_status.get("available"):
            st.error("ML 模型文件不可用，不能执行该方法。")
        if uses_llm and not llm_status.get("available"):
            st.error(
                "真实 LLM 配置不可用："
                + str(llm_status.get("reason", "未配置 Ollama 或模型"))
            )
        method_unavailable = (
            ("ml" in search_method and not ml_status.get("available"))
            or (
                uses_llm
                and (
                    not confirm_llm
                    or not llm_status.get("available")
                )
            )
        )
        with run_col:
            run_query_clicked = st.button(
                "执行选择的多跳搜索",
                type="primary",
                use_container_width=True,
                disabled=(
                    method_unavailable
                    or (
                        selected_record is None
                        and (not selected_template or not selected_entity)
                    )
                ),
            )

        query_signature = json.dumps(
            {
                "source": source,
                "hop": hop_choice,
                "template": selected_template,
                "start_entity": selected_entity,
                "public_qid": (selected_record or {}).get("qid"),
                "method": search_method,
                "max_expansions": int(max_expansions),
                "confirm_llm": bool(confirm_llm),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if run_query_clicked:
            try:
                outcome = execute_selected_kg_query(
                    get_pipeline(integrated_fewshot).knowledge_reasoner,
                    result["risk"],
                    template_name=selected_template,
                    start_entity=selected_entity,
                    public_record=selected_record,
                    method=search_method,
                    max_expansions=int(max_expansions),
                )
            except Exception as exc:
                st.error(f"多跳搜索失败：{type(exc).__name__}: {exc}")
            else:
                st.session_state["cg_kg_query_run"] = outcome
                st.session_state["cg_kg_query_signature"] = query_signature

        if (
            st.session_state.get("cg_kg_query_run")
            and st.session_state.get("cg_kg_query_signature") == query_signature
        ):
            active = st.session_state["cg_kg_query_run"]["query"]
            st.markdown("#### 本次选择问答的搜索结果")
            st.write("问题：", active.get("question") or active.get("qid"))
            st.write(
                "状态：",
                active.get("status"),
                "；算法：",
                active.get("algorithm"),
                "；跳数：",
                active.get("path_hops") if active.get("path_hops") is not None else "未命中",
            )
            st.write(
                "答案实体：",
                "、".join(active.get("answer_entity_ids") or []) or "无",
            )
            answer_entities = active.get("answer_entities") or describe_entities(
                list(active.get("answer_entity_ids") or []),
                list(active.get("path_nodes") or []),
            )
            if answer_entities:
                st.markdown("**答案实体的自然语言说明**")
                for item in answer_entities:
                    st.write(
                        f"• **{item.get('id')}**：{item.get('description')}"
                    )
            if active.get("path_nodes"):
                path_text = " → ".join(
                    node.get("id") for node in active["path_nodes"]
                )
                relations_text = " / ".join(active.get("path_relations") or [])
                st.code(f"{path_text}\n关系：{relations_text}", language=None)
            st.caption(
                f"扩展状态 {active.get('expanded_states')} 个，"
                f"检查边 {active.get('examined_edges')} 条，"
                f"Guard 拒绝 {active.get('guard_rejections')} 次。"
            )

        st.markdown("#### 搜索查询与 Guard 结果")
        query_rows = []
        for query in knowledge.get("queries") or []:
            answers = list(query.get("answer_entity_ids") or [])
            answer_descriptions = describe_entities(
                answers,
                list(query.get("path_nodes") or []),
            )
            query_rows.append(
                {
                    "查询": query.get("question"),
                    "状态": query.get("status"),
                    "答案实体编号": "、".join(answers),
                    "答案实体中文含义": "；".join(
                        str(row.get("description"))
                        for row in answer_descriptions
                    ),
                    "路径关系": " → ".join(query.get("path_relations") or []),
                    "跳数": query.get("path_hops"),
                    "扩展状态": query.get("expanded_states"),
                    "检查边数": query.get("examined_edges"),
                    "Guard拒绝规则": json.dumps(query.get("guard_by_rule") or {}, ensure_ascii=False),
                }
            )
        st.dataframe(pd.DataFrame(query_rows), use_container_width=True, hide_index=True)
        if knowledge.get("explanations"):
            st.markdown("#### 真实推理路径")
            for explanation in knowledge["explanations"]:
                st.code(explanation, language=None)
        else:
            st.warning("当前没有找到合法路径；no_path 不等于现实中没有风险。")
        st.caption(knowledge.get("note"))


elif page == "④ HelmetML 小样本":
    st.subheader("第四次汇报：HelmetML A0–A5 小样本识别")
    st.caption(
        "沿用第四次汇报流程：选择头盔类型和 1-shot/5-shot，提供正确/错误佩戴支持图片，"
        "再上传一张查询图片，比较 A0–A5 的原型分类结果。"
    )
    st.info(
        "第四次汇报是独立的 2-way 小样本 Episode：正确佩戴与错误佩戴各提供 1 张（1-shot）"
        "或各提供 5 张（5-shot）支持图片，然后只判断 1 张查询图片属于哪一类。"
        "建议演示顺序：① 半盔 1-shot；② 全盔 5-shot。"
    )
    if result is not None and (result["fewshot"] or {}).get("status") != "skipped":
        st.info(
            "综合任务已启用第四模块："
            f"状态={result['fewshot'].get('status')}，"
            f"方法={result['fewshot'].get('method')}，"
            f"冲突={result['auxiliary_review'].get('mismatch_count', 0)}"
        )
    helmet_folds = get_symbol(config, "helmet_inference", "HELMET_FOLDS")
    helmet_names_zh = get_symbol(config, "helmet_inference", "HELMET_NAMES_ZH")
    method_names = get_symbol(config, "helmet_inference", "METHOD_NAMES")
    type_options = list(helmet_folds.keys())

    st.markdown("#### 一、任务设置")
    col_type, col_shot, col_display = st.columns([1.35, 1.0, 1.65])
    with col_type:
        helmet_type = st.selectbox(
            "选择头盔类型",
            type_options,
            index=type_options.index("half-face"),
            format_func=lambda key: f"{helmet_names_zh[key]}（{key}）",
        )
    with col_shot:
        shot_label = st.radio(
            "支持样本数量",
            ["1-shot", "5-shot"],
            horizontal=True,
        )
        shot = 1 if shot_label == "1-shot" else 5
    with col_display:
        result_display_options = ["全部算法对比"] + [
            f"{code} · {method_names[code]}"
            for code in ("A0", "A1", "A2", "A3", "A4", "A5")
        ]
        result_display = st.selectbox(
            "结果展示方式",
            result_display_options,
        )

    run_mode = st.radio(
        "运行模式",
        ["普通识别", "测试评估"],
        horizontal=True,
        key="cg_fewshot_mode",
        help="普通识别不需要真实标签；测试评估需要人工填写查询图片的真实类别。",
    )
    fold = helmet_folds[helmet_type]
    st.caption(
        f"当前选择：{helmet_names_zh[helmet_type]}，对应 Fold {fold}；"
        f"支持样本数量：{shot_label}。支持图片应与所选头盔类型一致。"
    )
    st.caption(
        "报告中的两轮演示可这样完成：第一轮选择半盔＋1-shot＋内置支持集；"
        "第二轮选择全盔＋5-shot，并分别上传 5 张正确佩戴和 5 张错误佩戴支持图片。"
    )

    st.markdown("#### 二、支持样本集")
    support_source = st.radio(
        "支持集来源",
        ["使用仓库内置演示支持集", "上传自定义支持图片"],
        horizontal=True,
        key="cg_fewshot_support_source",
    )
    correct_images: list[Image.Image] = []
    incorrect_images: list[Image.Image] = []
    correct_names: list[str] = []
    incorrect_names: list[str] = []

    if support_source == "使用仓库内置演示支持集":
        if helmet_type != "half-face":
            st.warning(
                "仓库内置演示只包含半盔（half-face）。全盔、揭面盔和越野盔请上传自定义支持图片。"
            )
        else:
            demo_correct, demo_incorrect = demo_support_paths(config)
            selected_correct = demo_correct[:shot]
            selected_incorrect = demo_incorrect[:shot]
            correct_images = [
                Image.open(path).convert("RGB") for path in selected_correct
            ]
            incorrect_images = [
                Image.open(path).convert("RGB") for path in selected_incorrect
            ]
            correct_names = [path.name for path in selected_correct]
            incorrect_names = [path.name for path in selected_incorrect]
    else:
        correct_uploads = st.file_uploader(
            f"上传 {shot} 张正确佩戴支持图片（标签 0）",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key=f"cg_correct_support_{shot}",
        )
        incorrect_uploads = st.file_uploader(
            f"上传 {shot} 张错误佩戴支持图片（标签 1）",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key=f"cg_incorrect_support_{shot}",
        )
        correct_images = []
        incorrect_images = []
        correct_names = []
        incorrect_names = []
        for item in correct_uploads:
            parsed = pil_from_upload(item)
            if parsed is not None:
                correct_images.append(parsed)
                correct_names.append(item.name)
        for item in incorrect_uploads:
            parsed = pil_from_upload(item)
            if parsed is not None:
                incorrect_images.append(parsed)
                incorrect_names.append(item.name)
        if len(correct_images) > shot:
            correct_images = correct_images[:shot]
            correct_names = correct_names[:shot]
        if len(incorrect_images) > shot:
            incorrect_images = incorrect_images[:shot]
            incorrect_names = incorrect_names[:shot]

    support_col_1, support_col_2 = st.columns(2)
    with support_col_1:
        st.markdown("**正确佩戴支持样本（标签 0）**")
        if correct_images:
            preview_columns = st.columns(min(5, len(correct_images)))
            for idx, image in enumerate(correct_images):
                with preview_columns[idx % len(preview_columns)]:
                    st.image(
                        image,
                        caption=correct_names[idx],
                        use_column_width=True,
                    )
        st.caption(f"当前有效样本：{len(correct_images)} / {shot} 张")
    with support_col_2:
        st.markdown("**错误佩戴支持样本（标签 1）**")
        if incorrect_images:
            preview_columns = st.columns(min(5, len(incorrect_images)))
            for idx, image in enumerate(incorrect_images):
                with preview_columns[idx % len(preview_columns)]:
                    st.image(
                        image,
                        caption=incorrect_names[idx],
                        use_column_width=True,
                    )
        st.caption(f"当前有效样本：{len(incorrect_images)} / {shot} 张")

    st.markdown("#### 三、选择待识别查询图片")
    query_source_options = []
    demo_supports_active = (
        support_source == "使用仓库内置演示支持集"
        and helmet_type == "half-face"
    )
    if demo_supports_active:
        query_source_options.append("使用半盔演示查询图片")
    query_source_options.append("上传独立头盔图片")
    if result is not None:
        query_source_options.append("使用当前综合检测得到的头盔框")
    query_source = st.radio(
        "查询图片来源",
        query_source_options,
        horizontal=True,
    )
    query_frame = None
    query_name = ""
    synthetic_v3 = None
    if query_source == "使用半盔演示查询图片":
        demo_root = config.fewshot_root / "demo_5shot_half_face"
        query_correct = sorted((demo_root / "03_query_correct").glob("03_query_correct_*.jpg"))
        query_incorrect = sorted((demo_root / "04_query_incorrect").glob("04_query_incorrect_*.jpg"))
        demo_queries = [
            ("演示组：正确佩戴", path) for path in query_correct
        ] + [
            ("演示组：错误佩戴", path) for path in query_incorrect
        ]
        if not demo_queries:
            st.warning("演示查询图片目录为空，请改为上传独立头盔图片。")
        else:
            query_index = st.selectbox(
                "选择半盔演示查询图片",
                list(range(len(demo_queries))),
                format_func=lambda idx: (
                    f"{demo_queries[idx][0]}｜{demo_queries[idx][1].name}"
                ),
                key="cg_fewshot_demo_query",
            )
            query_group, query_path = demo_queries[query_index]
            with Image.open(query_path) as pil_query:
                query_rgb = np.asarray(pil_query.convert("RGB"))
            query_frame = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
            query_name = query_path.name
            h, w = query_frame.shape[:2]
            synthetic_v3 = {
                "helmets": [
                    {
                        "class_name": "ROI",
                        "confidence": 1.0,
                        "box": [0, 0, w, h],
                    }
                ]
            }
            st.caption(
                f"{query_group}；该分组只用于课堂演示，不自动当作测试评估的真实标签。"
            )
    elif query_source == "使用当前综合检测得到的头盔框":
        if result is None:
            st.info("请先在上方上传图片并运行综合检测。")
        else:
            helmets = (result.get("detection") or {}).get("helmets") or []
            if not helmets:
                st.warning("当前图片没有检测到头盔框，无法自动裁剪 ROI。")
            else:
                helmet_index = st.selectbox(
                    "选择头盔 ROI",
                    list(range(len(helmets))),
                    format_func=lambda idx: (
                        f"ROI {idx + 1} · "
                        f"{helmets[idx].get('class_name')} · "
                        f"{float(helmets[idx].get('confidence', 0)):.3f}"
                    ),
                )
                query_frame = frame
                query_name = st.session_state.get("cg_name") or "综合检测头盔 ROI"
                synthetic_v3 = {"helmets": [helmets[helmet_index]]}
    else:
        query_upload = st.file_uploader(
            "上传一张需要识别的头盔图片",
            type=["jpg", "jpeg", "png"],
            key="cg_fewshot_query",
        )
        if query_upload is not None:
            query_frame = decode_image(query_upload.getvalue())
            query_name = query_upload.name
            if query_frame is not None:
                h, w = query_frame.shape[:2]
                synthetic_v3 = {
                    "helmets": [
                        {
                            "class_name": "ROI",
                            "confidence": 1.0,
                            "box": [0, 0, w, h],
                        }
                    ]
                }

    if query_frame is not None:
        query_col, info_col = st.columns([1, 1.5], gap="large")
        with query_col:
            st.image(
                cv2.cvtColor(query_frame, cv2.COLOR_BGR2RGB),
                caption=f"待识别图片：{query_name}",
                use_column_width=True,
            )
        with info_col:
            with st.container(border=True):
                st.markdown("**图片与任务信息**")
                st.write(f"查询图片：{query_name}")
                st.write(f"头盔类型：{helmet_names_zh[helmet_type]}（{helmet_type}）")
                st.write(f"测试折：Fold {fold}")
                st.write(f"支持样本：{shot_label}")
                st.write("分类目标：正确佩戴 / 错误佩戴")
                st.caption(
                    "模型判断所选头盔类型的佩戴状态，不负责自动识别头盔类型。"
                )

    true_label = None
    true_label_name = None
    if run_mode == "测试评估":
        st.markdown("#### 四、填写人工真实标签")
        st.warning(
            "测试评估模式必须根据人工标注填写真实类别；查询图片不要同时放入支持集，"
            "否则会造成信息泄漏。"
        )
        true_label_name = st.selectbox(
            "待识别图片的真实类别",
            ["请选择真实标签", "正确佩戴", "错误佩戴"],
            index=0,
            key="cg_fewshot_true_label",
        )
        if true_label_name == "请选择真实标签":
            true_label_name = None
        true_label = (
            0
            if true_label_name == "正确佩戴"
            else 1
            if true_label_name == "错误佩戴"
            else None
        )

    can_run = (
        query_frame is not None
        and synthetic_v3 is not None
        and len(correct_images) == shot
        and len(incorrect_images) == shot
        and (run_mode != "测试评估" or true_label is not None)
    )
    if st.button(
        "开始小样本识别",
        type="primary",
        use_container_width=True,
        disabled=not can_run,
    ):
        with st.spinner("正在提取 ResNet12 特征并比较 A0–A5"):
            outcome = get_fewshot_classifier().classify(
                query_frame,
                synthetic_v3,
                helmet_type=helmet_type,
                support_correct=correct_images,
                support_incorrect=incorrect_images,
                shot=shot,
                method="A0",
                seed=2026,
                include_all_methods=True,
            )
        st.session_state["cg_fewshot_run"] = {
            "outcome": outcome,
            "query_name": query_name,
            "helmet_type": helmet_type,
            "shot": shot,
            "mode": run_mode,
            "true_label": true_label,
            "true_label_name": true_label_name,
            "fold": fold,
        }

    stored = st.session_state.get("cg_fewshot_run")
    if stored:
        outcome = stored.get("outcome") or {}
        first = next(
            (
                row
                for row in outcome.get("predictions") or []
                if row.get("status") == "ok"
            ),
            None,
        )
        if first is None:
            st.error(f"小样本推理未返回有效结果：{outcome.get('reason')}")
        else:
            outputs = list(first.get("all_methods") or [])
            result_mode = stored.get("mode") or run_mode
            stored_true_label = stored.get("true_label")
            stored_true_name = stored.get("true_label_name")
            st.markdown("#### 五、识别结果")
            st.caption(
                f"查询图片：{stored.get('query_name')}；"
                f"头盔类型：{helmet_names_zh.get(stored.get('helmet_type'), stored.get('helmet_type'))}；"
                f"Fold {stored.get('fold')}；{stored.get('shot')}-shot；{result_mode}"
            )

            rows = []
            for item in outputs:
                row = {
                    "算法": item.get("method"),
                    "方法": item.get("method_name"),
                    "预测结果": item.get("predicted_name"),
                    "正确佩戴匹配分数": f"{float(item.get('correct_score', 0)) * 100:.2f}%",
                    "错误佩戴匹配分数": f"{float(item.get('incorrect_score', 0)) * 100:.2f}%",
                    "正确类距离": item.get("distance_correct"),
                    "错误类距离": item.get("distance_incorrect"),
                }
                if result_mode == "测试评估" and stored_true_label is not None:
                    is_correct = int(item.get("predicted_label", -1)) == int(stored_true_label)
                    row["真实标签"] = stored_true_name
                    row["是否正确"] = "正确" if is_correct else "错误"
                rows.append(row)
            result_df = pd.DataFrame(rows)

            if result_mode == "测试评估" and stored_true_label is not None:
                correct_count = sum(
                    int(item.get("predicted_label", -1)) == int(stored_true_label)
                    for item in outputs
                )
                metric_a, metric_b = st.columns(2)
                metric_a.metric(
                    "本张图片预测正确的方法数",
                    f"{correct_count} / {len(outputs)}",
                )
                metric_b.metric("人工标注真实标签", str(stored_true_name))
                st.caption("该指标只针对当前这一张查询图片，不是测试集总体准确率。")

            if result_display == "全部算法对比":
                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True,
                )
                chart_df = pd.DataFrame(
                    {
                        "算法": [item.get("method") for item in outputs],
                        "正确佩戴": [item.get("correct_score") for item in outputs],
                        "错误佩戴": [item.get("incorrect_score") for item in outputs],
                    }
                ).set_index("算法")
                st.markdown("**六种方法的相对匹配分数**")
                st.bar_chart(chart_df)
                if result_mode == "测试评估" and stored_true_label is not None:
                    correct_methods = [
                        item.get("method")
                        for item in outputs
                        if int(item.get("predicted_label", -1)) == int(stored_true_label)
                    ]
                    wrong_methods = [
                        item.get("method")
                        for item in outputs
                        if int(item.get("predicted_label", -1)) != int(stored_true_label)
                    ]
                    st.success(
                        "预测正确：" + ("、".join(correct_methods) if correct_methods else "无")
                    )
                    if wrong_methods:
                        st.error("预测错误：" + "、".join(wrong_methods))
            else:
                method_code = result_display.split(" · ")[0]
                chosen = next(
                    (
                        item
                        for item in outputs
                        if item.get("method") == method_code
                    ),
                    outputs[0],
                )
                left, right = st.columns([1, 2])
                with left:
                    if chosen.get("predicted_label") == 0:
                        st.success("预测结果：正确佩戴")
                    else:
                        st.warning("预测结果：错误佩戴")
                    st.metric(
                        "相对匹配分数",
                        f"{max(float(chosen.get('correct_score', 0)), float(chosen.get('incorrect_score', 0))) * 100:.2f}%",
                    )
                with right:
                    st.write(
                        f"方法：{chosen.get('method')} · {chosen.get('method_name')}"
                    )
                    st.write(
                        f"正确佩戴相对分数：{float(chosen.get('correct_score', 0)) * 100:.2f}%"
                    )
                    st.progress(float(chosen.get("correct_score", 0)))
                    st.write(
                        f"错误佩戴相对分数：{float(chosen.get('incorrect_score', 0)) * 100:.2f}%"
                    )
                    st.progress(float(chosen.get("incorrect_score", 0)))

            if result_mode == "测试评估":
                st.download_button(
                    "下载本次测试结果 CSV",
                    data=result_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="helmet_single_image_test_result.csv",
                    mime="text/csv",
                )
            st.caption(
                "匹配分数由类别距离经指数归一化得到，只表示当前两类之间的相对接近程度，"
                "不是校准概率；单张图片结果也不等同于多 Episode 统计准确率。"
            )

    with st.expander("查看第四次汇报的模型资源与算法流程"):
        resource_rows = [
            {
                "资源": "ResNet12 权重",
                "路径": str(config.fewshot_root / "checkpoints" / "resnet12" / "feat-1-shot.pth"),
                "可用": (config.fewshot_root / "checkpoints" / "resnet12" / "feat-1-shot.pth").is_file(),
            },
            {
                "资源": "HelmetML 特征缓存",
                "路径": str(config.fewshot_root / "features" / "helmetml" / "helmetml_resnet12_feat1shot.npz"),
                "可用": (config.fewshot_root / "features" / "helmetml" / "helmetml_resnet12_feat1shot.npz").is_file(),
            },
            {
                "资源": "A5 aligned_v2 适配器目录",
                "路径": str(config.fewshot_root / "results" / "member_B" / "adapters"),
                "可用": (config.fewshot_root / "results" / "member_B" / "adapters").is_dir(),
            },
            {
                "资源": "A5 验证配置",
                "路径": str(config.fewshot_root / "results" / "member_B" / "selected_validation_config.json"),
                "可用": (config.fewshot_root / "results" / "member_B" / "selected_validation_config.json").is_file(),
            },
        ]
        st.dataframe(
            pd.DataFrame(resource_rows),
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            pd.DataFrame(
                [
                    ["A0", "ProtoNet基线", "两类支持样本特征均值原型＋欧氏距离"],
                    ["A1", "均值校准", "利用参考类别均值校正支持样本原型"],
                    ["A2", "方差校准", "利用类内方差调整特征距离"],
                    ["A3", "均值＋方差", "同时利用参考均值和方差校准"],
                    ["A4", "自适应原型", "按参考分布距离自适应更新原型"],
                    ["A5", "残差适配器", "ResNet12特征加轻量残差映射（aligned_v2）"],
                ],
                columns=["方法", "名称", "核心逻辑"],
            ),
            use_container_width=True,
            hide_index=True,
        )


elif page == "实验结果与消融分析":
    st.subheader("历史实验结果与消融分析")
    st.caption(
        "本页只读取第一次至第四次工程保存的 CSV/JSON 实验结果，不在页面中重新训练或伪造指标。"
    )
    try:
        all_results = load_all_results(config)
    except Exception as exc:
        st.error(f"实验结果读取失败：{type(exc).__name__}: {exc}")
    else:
        helmet_results = all_results["helmet"]
        other_results = all_results["other"]
        main_aligned = helmet_results["main_aligned"]
        main_no_align = helmet_results["main_no_align"]
        long_average = helmet_results["long_average"]
        yolo_metrics = other_results["yolo_metrics"]
        hybrid_proxy = other_results["hybrid_proxy"]
        kg_final = other_results["kg_final"]
        kg_baseline = other_results["kg_baseline_test"]

        best_5 = long_average[
            (long_average["shot"] == 5)
        ].sort_values("accuracy", ascending=False).iloc[0]
        fixed_astar = kg_final[
            kg_final["method"].astype(str) == "astar_fixed"
        ].iloc[0]
        full_hybrid = hybrid_proxy[
            hybrid_proxy["method"].astype(str) == "full_hybrid_proxy"
        ]
        if full_hybrid.empty:
            full_hybrid = hybrid_proxy.tail(1)
        full_hybrid = full_hybrid.iloc[0]

        overview_1, overview_2, overview_3, overview_4 = st.columns(4)
        overview_1.metric(
            "YOLO mAP@0.5",
            f"{float(yolo_metrics['mAP50']) * 100:.2f}%",
        )
        overview_2.metric(
            "HelmetML最佳5-shot",
            f"{best_5['method']} · {float(best_5['accuracy']) * 100:.2f}%",
        )
        overview_3.metric(
            "知识图谱固定A*",
            f"{int(fixed_astar['correct'])}/{int(fixed_astar['questions'])}",
        )
        overview_4.metric(
            "混合代理自动准确率",
            f"{float(full_hybrid['decided_accuracy']) * 100:.2f}%",
        )

        experiment_tabs = st.tabs(
            [
                "④ HelmetML 消融（重点）",
                "③ 知识图谱实验",
                "② 混合推理对比",
                "① YOLO检测结果",
                "跨模块结论",
            ]
        )

        # ------------------------------------------------------------
        # HelmetML detailed ablation
        # ------------------------------------------------------------
        with experiment_tabs[0]:
            st.markdown("### 0. HelmetML 数据清洗与去重")
            st.dataframe(
                helmet_results["helmet_data_stats"],
                use_container_width=True,
                hide_index=True,
            )
            show_chart(
                experiment_charts.helmet_data_quality_chart(
                    helmet_results["helmet_data_stats"]
                )
            )
            st.caption(
                "原始重复文件较多；正式特征缓存对应 11,478 条清洗后的图片记录。"
                "支持集与查询集还需要按 source_group 和角色隔离，避免重复图片泄漏。"
            )

            st.markdown("#### A0–A5 方法结构对照")
            method_structure = pd.DataFrame(
                [
                    ["A0", "ProtoNet", "原型构建", "无额外校准", "建立基础原型分类基线"],
                    ["A1", "均值校准", "特征/原型", "均值调整", "检验中心校准作用"],
                    ["A2", "方差校准", "距离/特征", "方差调整", "检验类内变化信息"],
                    ["A3", "联合校准", "特征/原型", "均值＋方差", "检验两类校准是否互补"],
                    ["A4", "自适应原型", "原型更新", "自适应系数", "检验原型动态调整"],
                    ["A5", "残差适配器", "特征映射", "适配器参数", "独立残差映射路线，不是A4简单加项"],
                ],
                columns=["方法", "方法类别", "处理位置", "主要变量", "对照目的"],
            )
            st.dataframe(
                method_structure,
                use_container_width=True,
                hide_index=True,
            )
            method_notes = {
                "A0": "ProtoNet基线：支持集特征均值构成类别原型，采用平方欧氏距离。",
                "A1": "均值校准：利用参考均值调整类别表示，重点观察原型中心校正。",
                "A2": "方差校准：利用参考类内方差调整距离度量，保留原支持原型。",
                "A3": "联合校准：同时利用均值与方差参考信息。",
                "A4": "自适应原型：根据支持原型与参考分布的距离控制更新幅度。",
                "A5": "残差适配器：在ResNet12特征上加入轻量残差映射，使用aligned_v2权重。",
            }
            selected_method_detail = st.selectbox(
                "选择方法查看设计说明",
                ["A0", "A1", "A2", "A3", "A4", "A5"],
                key="ablation_method_detail",
            )
            st.info(method_notes[selected_method_detail])
            st.caption(
                "表中的结构概括用于阅读；具体公式、系数与边界以第四次工程推理函数为准。"
            )

            st.markdown("#### 1-shot / 5-shot 指标筛选")
            selected_shot_label = st.radio(
                "单独查看支持样本数量",
                ["1-shot", "5-shot"],
                horizontal=True,
                key="ablation_shot",
            )
            shot_value = 1 if selected_shot_label == "1-shot" else 5
            shot_df = long_average[
                pd.to_numeric(long_average["shot"], errors="coerce") == shot_value
            ].copy()
            shot_df = shot_df.sort_values("method")
            shot_display = shot_df[
                [
                    "method",
                    "method_name",
                    "accuracy",
                    "macro_f1",
                    "incorrect_recall",
                    "fnr",
                ]
            ].copy()
            for column in ("accuracy", "macro_f1", "incorrect_recall", "fnr"):
                shot_display[column] = shot_display[column] * 100
            shot_display = shot_display.rename(
                columns={
                    "method": "方法",
                    "method_name": "方法说明",
                    "accuracy": "Accuracy(%)",
                    "macro_f1": "Macro-F1(%)",
                    "incorrect_recall": "错误类召回(%)",
                    "fnr": "漏判率FNR(%)",
                }
            )
            st.dataframe(
                shot_display.round(3),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### 1. HelmetML 2-way 四折平均主结果")
            st.caption(
                "A0–A5 均在相同的 2-way、1-shot/5-shot、四折留一类型协议下比较；"
                "Accuracy、Macro-F1 和漏判率(FNR)越高或越低需按指标含义解释。"
            )
            main_display = main_aligned.copy()
            percent_columns = [
                "1shot_Accuracy",
                "1shot_MacroF1",
                "1shot_漏判率FNR",
                "5shot_Accuracy",
                "5shot_MacroF1",
                "5shot_漏判率FNR",
            ]
            for column in percent_columns:
                main_display[column] = pd.to_numeric(
                    main_display[column], errors="coerce"
                ) * 100
            main_display = main_display.rename(
                columns={
                    "方法": "方法",
                    "方法说明": "说明",
                    "1shot_Accuracy": "1-shot Acc(%)",
                    "1shot_MacroF1": "1-shot F1(%)",
                    "1shot_漏判率FNR": "1-shot FNR(%)",
                    "1shot_相对A0提升(pp)": "1-shot ΔA0(pp)",
                    "5shot_Accuracy": "5-shot Acc(%)",
                    "5shot_MacroF1": "5-shot F1(%)",
                    "5shot_漏判率FNR": "5-shot FNR(%)",
                    "5shot_相对A0提升(pp)": "5-shot ΔA0(pp)",
                }
            )
            st.dataframe(
                main_display.round(3),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("**A0–A5 Accuracy 对比图（%）**")
            show_chart(
                experiment_charts.helmet_metric_chart(
                    long_average,
                    "accuracy",
                    "HelmetML A0–A5：Accuracy",
                    "Accuracy（%）",
                )
            )
            show_chart(
                experiment_charts.helmet_metric_chart(
                    long_average,
                    "macro_f1",
                    "HelmetML A0–A5：Macro-F1",
                    "Macro-F1（%）",
                )
            )
            show_chart(
                experiment_charts.helmet_metric_chart(
                    long_average,
                    "fnr",
                    "HelmetML A0–A5：错误佩戴漏判率",
                    "漏判率 FNR（%）",
                )
            )
            show_chart(
                experiment_charts.helmet_delta_chart(main_aligned)
            )

            one_best = long_average[
                long_average["shot"] == 1
            ].sort_values("accuracy", ascending=False).iloc[0]
            five_best = long_average[
                long_average["shot"] == 5
            ].sort_values("accuracy", ascending=False).iloc[0]
            a0_1 = long_average[
                (long_average["shot"] == 1) & (long_average["method"] == "A0")
            ].iloc[0]
            a0_5 = long_average[
                (long_average["shot"] == 5) & (long_average["method"] == "A0")
            ].iloc[0]
            a5_1 = long_average[
                (long_average["shot"] == 1) & (long_average["method"] == "A5")
            ].iloc[0]
            a5_5 = long_average[
                (long_average["shot"] == 5) & (long_average["method"] == "A5")
            ].iloc[0]
            st.info(
                f"1-shot最高为 {one_best['method']}（{float(one_best['accuracy']) * 100:.2f}%），"
                f"5-shot最高为 {five_best['method']}（{float(five_best['accuracy']) * 100:.2f}%）。"
                f"A5 相对 A0 的四折平均变化为 "
                f"1-shot {(float(a5_1['accuracy']) - float(a0_1['accuracy'])) * 100:+.2f} 个百分点、"
                f"5-shot {(float(a5_5['accuracy']) - float(a0_5['accuracy'])) * 100:+.2f} 个百分点。"
                "当前 HelmetML 汇总中，A5 并没有优于 A0，不能把更复杂等同于更准确。"
            )
            st.markdown(
                """
                **结果分析：**

                1. **支持样本数量的影响大于当前校准方法间差异。** A0 从 1-shot 的约 54.10% 提升到 5-shot 的约 60.85%，
                   说明每类支持样本从 1 张增加到 5 张后，类别原型对类内变化的覆盖明显改善。
                2. **校准收益依 shot 而异。** A3 在 1-shot 排名第一，A2/A4 在 5-shot 略优于 A0；
                   但提升通常只有零点几个百分点，不能表述为全面、稳定的大幅提高。
                3. **错误佩戴漏判率仍偏高。** 即使 5-shot，最佳方法的错误佩戴漏判率仍在约 36.7% 左右，
                   高于 Accuracy 数字给人的直觉，原因是 Accuracy 同时受两类样本和类别分布影响。
                4. **A5 的优势假设没有在当前 HelmetML 四折汇总中成立。** 因此系统默认展示 A0 或全部对比，
                   不把 A5 设为默认模型；A5 更适合作为消融对象而非无条件选用的最优方法。
                """
            )

            st.markdown("### 2. 逐折 Accuracy 与单个消融结果")
            fold_accuracy = helmet_results["fold_accuracy"].copy()
            for column in ("1shot_Accuracy", "5shot_Accuracy"):
                fold_accuracy[column] = (
                    pd.to_numeric(fold_accuracy[column], errors="coerce") * 100
                )
            st.dataframe(
                fold_accuracy.round(3),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(
                experiment_charts.helmet_fold_heatmaps(
                    helmet_results["fold_accuracy"]
                )
            )
            fold_raw = helmet_results["fold_accuracy"].copy()
            fold_win_rows = []
            for shot_value_fold, column in [
                (1, "1shot_Accuracy"),
                (5, "5shot_Accuracy"),
            ]:
                pivot = fold_raw.pivot(
                    index="折",
                    columns="方法",
                    values=column,
                )
                if "A0" not in pivot.columns:
                    continue
                for method in ["A1", "A2", "A3", "A4", "A5"]:
                    if method not in pivot.columns:
                        continue
                    delta = pivot[method] - pivot["A0"]
                    fold_win_rows.append(
                        {
                            "shot": shot_value_fold,
                            "method": method,
                            "Win": int((delta > 1e-12).sum()),
                            "Tie": int((delta.abs() <= 1e-12).sum()),
                            "Loss": int((delta < -1e-12).sum()),
                            "平均差值(pp)": float(delta.mean() * 100),
                        }
                    )
            win_loss_df = pd.DataFrame(fold_win_rows)
            st.markdown("**相对 A0 的逐 Fold Win / Tie / Loss**")
            st.dataframe(
                win_loss_df.round(4),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(
                experiment_charts.fold_win_loss_chart(win_loss_df)
            )
            st.caption(
                "四折只有4个观测，Win/Tie/Loss用于描述方向稳定性，不是统计显著性检验。"
            )
            selected_fold = st.selectbox(
                "查看某一折的完整逐方法指标",
                [1, 2, 3, 4],
                format_func=lambda fold: {
                    1: "Fold 1 · 全盔 full-face",
                    2: "Fold 2 · 半盔 half-face",
                    3: "Fold 3 · 揭面盔 modular",
                    4: "Fold 4 · 越野盔 off-road",
                }[fold],
                key="experiment_fold_select",
            )
            fold_details = helmet_results["fold_details"]
            fold_subset = fold_details[
                pd.to_numeric(fold_details["折"], errors="coerce") == selected_fold
            ].copy()
            st.dataframe(
                fold_subset,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### 3. aligned 与 no-align 消融")
            st.caption(
                "A0–A4 不依赖对齐损失；两组配置的差异主要体现在 A5 残差适配器。"
                "以下比较直接读取 aligned_v2 与 no_align 的原始汇总和配对审计表。"
            )
            aligned_a5 = main_aligned[
                main_aligned["方法"].astype(str) == "A5"
            ].iloc[0]
            noalign_a5 = main_no_align[
                main_no_align["方法"].astype(str) == "A5"
            ].iloc[0]
            alignment_table = pd.DataFrame(
                [
                    {
                        "配置": "A5 aligned_v2",
                        "1-shot Acc(%)": float(aligned_a5["1shot_Accuracy"]) * 100,
                        "5-shot Acc(%)": float(aligned_a5["5shot_Accuracy"]) * 100,
                    },
                    {
                        "配置": "A5 no-align",
                        "1-shot Acc(%)": float(noalign_a5["1shot_Accuracy"]) * 100,
                        "5-shot Acc(%)": float(noalign_a5["5shot_Accuracy"]) * 100,
                    },
                ]
            )
            alignment_table.loc[len(alignment_table)] = {
                "配置": "aligned − no-align (pp)",
                "1-shot Acc(%)": (
                    float(aligned_a5["1shot_Accuracy"])
                    - float(noalign_a5["1shot_Accuracy"])
                )
                * 100,
                "5-shot Acc(%)": (
                    float(aligned_a5["5shot_Accuracy"])
                    - float(noalign_a5["5shot_Accuracy"])
                )
                * 100,
            }
            st.dataframe(
                alignment_table.round(4),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("**A5 aligned 与 no-align 总体配对结果**")
            st.dataframe(
                helmet_results["paired_overall"].round(4),
                use_container_width=True,
                hide_index=True,
            )
            paired_shot = helmet_results["paired_shot"].copy()
            st.markdown("**A5 aligned/no-align 配对 Bootstrap**")
            st.dataframe(
                paired_shot.round(4),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(
                experiment_charts.paired_alignment_chart(paired_shot)
            )
            st.caption(
                "差值定义为 aligned_v2 − no-align；误差线为配对 Bootstrap 95% 置信区间。"
                "区间跨越 0 时，不能据此认定存在明确稳定差异。"
            )
            st.markdown("**逐折 win/tie/loss（A5 aligned 对 no-align）**")
            paired_wtl = helmet_results["paired_fold_win_tie_loss"]
            st.dataframe(
                paired_wtl.round(4),
                use_container_width=True,
                hide_index=True,
            )
            st.warning(
                "配对结果显示：在本组 HelmetML 四折实验里，aligned_v2 没有带来稳定正收益；"
                "5-shot Accuracy 的点估计甚至低于 no-align。该结论只适用于当前数据与协议，"
                "不能外推为对齐损失在所有小样本任务中都无效。"
            )

            st.markdown("### 4. 典型差异 Episode 查看器")
            st.caption(
                "现有正式结果文件保存了逐 Episode 的 Accuracy/Macro-F1，但没有保存逐 Query 的预测标签。"
                "因此下面展示真实 Episode 的六方法结果差异和支持/查询图片集合；"
                "不会把某一张查询图片捏造成“已确认预测错误样本”。"
            )
            case_col_1, case_col_2 = st.columns(2)
            with case_col_1:
                error_fold = st.selectbox(
                    "差异样本 Fold",
                    [1, 2, 3, 4],
                    format_func=lambda value: {
                        1: "Fold 1 · 全盔",
                        2: "Fold 2 · 半盔",
                        3: "Fold 3 · 揭面盔",
                        4: "Fold 4 · 越野盔",
                    }[value],
                    key="error_case_fold",
                )
            with case_col_2:
                error_shot = st.selectbox(
                    "差异样本 shot",
                    [1, 5],
                    format_func=lambda value: f"{value}-shot",
                    key="error_case_shot",
                )
            typical_episodes = typical_episode_table(
                config.fewshot_root,
                fold=error_fold,
                shot=error_shot,
            )
            if typical_episodes.empty:
                st.info("当前 Fold/shot 没有找到校准方法优于 A0 的 Episode。")
            else:
                case_table = typical_episodes.head(20).copy()
                st.dataframe(
                    case_table.round(4),
                    use_container_width=True,
                    hide_index=True,
                )
                selected_episode = st.selectbox(
                    "选择 Episode 查看真实方法结果与图片集合",
                    case_table["episode_id"].astype(int).tolist(),
                    key="typical_episode_id",
                )
                case_row = typical_episodes[
                    typical_episodes["episode_id"].astype(int)
                    == int(selected_episode)
                ].iloc[0]
                cm1, cm2, cm3 = st.columns(3)
                cm1.metric("A0 Accuracy", f"{float(case_row['A0']) * 100:.2f}%")
                cm2.metric(
                    f"最佳 {case_row['最佳校准方法']}",
                    f"{float(case_row['最佳Accuracy']) * 100:.2f}%",
                )
                cm3.metric("提升", f"{float(case_row['提升(pp)']):+.2f} pp")
                method_metrics = episode_method_metrics(
                    config.fewshot_root,
                    fold=error_fold,
                    shot=error_shot,
                    episode_id=int(selected_episode),
                )
                method_metrics_show = method_metrics.copy()
                for column in (
                    "accuracy",
                    "macro_f1",
                    "incorrect_recall",
                    "missed_incorrect_rate",
                ):
                    if column in method_metrics_show:
                        method_metrics_show[column] = (
                            method_metrics_show[column] * 100
                        )
                st.dataframe(
                    method_metrics_show.round(3),
                    use_container_width=True,
                    hide_index=True,
                )
                episode_record = load_episode_record(
                    config.fewshot_root,
                    fold=error_fold,
                    shot=error_shot,
                    episode_id=int(selected_episode),
                )
                support_records = episode_record.get("support") or []
                query_records = episode_record.get("query") or []
                st.markdown("**当前 Episode 的真实支持样本**")
                for label_value, label_name in ((0, "正确佩戴"), (1, "错误佩戴")):
                    samples = [
                        row for row in support_records
                        if int(row.get("label", -1)) == label_value
                    ]
                    st.caption(f"{label_name}支持样本：{len(samples)} 张")
                    if samples:
                        cols = st.columns(min(5, len(samples)))
                        for idx, row in enumerate(samples):
                            image_path = config.fewshot_root / row["path"]
                            with cols[idx % len(cols)]:
                                if image_path.is_file():
                                    st.image(
                                        str(image_path),
                                        caption=Path(row["path"]).name,
                                        use_column_width=True,
                                    )
                st.markdown("**当前 Episode 的查询图片集合（每类示例前 3 张）**")
                for label_value, label_name in ((0, "正确佩戴"), (1, "错误佩戴")):
                    samples = [
                        row for row in query_records
                        if int(row.get("label", -1)) == label_value
                    ][:3]
                    st.caption(
                        f"{label_name}查询组共 {sum(int(r.get('label', -1)) == label_value for r in query_records)} 张，"
                        "以下仅展示前3张"
                    )
                    if samples:
                        cols = st.columns(3)
                        for idx, row in enumerate(samples):
                            image_path = config.fewshot_root / row["path"]
                            with cols[idx]:
                                if image_path.is_file():
                                    st.image(
                                        str(image_path),
                                        caption=Path(row["path"]).name,
                                        use_column_width=True,
                                    )
                st.warning(
                    "逐 Episode Accuracy 表明30个查询样本中有多少比例预测正确，"
                    "但现有文件无法定位其中具体哪一张Query被误判，因此页面只展示真实结果与样本集合。"
                )

            st.markdown("### 5. 预训练特征与逐折微调对照")
            finetune = helmet_results["finetune_comparison"].copy()
            finetune_show = pd.DataFrame(
                {
                    "shot": finetune["shot"],
                    "方法": finetune["method"],
                    "预训练 Acc(%)": finetune["accuracy_pre_mean"] * 100,
                    "微调 Acc(%)": finetune["accuracy_ft_mean"] * 100,
                    "变化(pp)": finetune["accuracy_delta_mean"] * 100,
                    "预训练 F1": finetune["macro_f1_pre_mean"],
                    "微调 F1": finetune["macro_f1_ft_mean"],
                    "F1变化": finetune["macro_f1_delta_mean"],
                }
            )
            st.dataframe(
                finetune_show.round(4),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(
                experiment_charts.finetune_delta_chart(
                    helmet_results["finetune_comparison"]
                )
            )
            st.caption(
                "这里比较的是预训练 ResNet12 特征与在基础训练折上进一步微调后的编码器，"
                "不是重新训练 A0–A5 校准规则。"
            )

            st.markdown("### 6. mini-ImageNet 独立小样本对照（5-way）")
            mini = helmet_results["mini_imagenet"].copy()
            mini_show = mini.copy()
            mini_show["accuracy"] = mini_show["accuracy"] * 100
            mini_show["macro_f1"] = mini_show["macro_f1"] * 100
            mini_show = mini_show.rename(
                columns={
                    "shot": "shot",
                    "method": "方法",
                    "backbone": "主干/配置",
                    "accuracy": "Accuracy(%)",
                    "macro_f1": "Macro-F1(%)",
                    "episodes": "Episode数",
                    "accuracy_95ci_naive_descriptive": "Accuracy 95%CI",
                }
            )
            st.dataframe(
                mini_show.round(3),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(experiment_charts.mini_imagenet_chart(mini))
            st.info(
                "mini-ImageNet 是 5-way 独立数据对照，必须与 HelmetML 2-way 分开解释。"
                "C 组 MAML 使用独立 Conv4 从头元训练，和冻结预训练 ResNet12 的主干、"
                "预算与训练方式不同，不能把分数差单独归因于某一个算法。"
            )

            st.download_button(
                "下载 HelmetML 主结果 CSV",
                data=main_display.to_csv(index=False).encode("utf-8-sig"),
                file_name="helmetml_main_ablation_results.csv",
                mime="text/csv",
            )
            download_1, download_2, download_3 = st.columns(3)
            with download_1:
                st.download_button(
                    "下载逐 Fold 实验结果",
                    data=helmet_results["fold_details"]
                    .to_csv(index=False)
                    .encode("utf-8-sig"),
                    file_name="helmetml_fold_details.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with download_2:
                st.download_button(
                    "下载 A5 配对 Bootstrap",
                    data=paired_shot.to_csv(index=False).encode("utf-8-sig"),
                    file_name="A5_paired_bootstrap_by_shot.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with download_3:
                st.download_button(
                    "下载逐 Fold 胜负统计",
                    data=win_loss_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="A0_fold_win_tie_loss.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        # ------------------------------------------------------------
        # Knowledge graph
        # ------------------------------------------------------------
        with experiment_tabs[1]:
            st.markdown("### 知识图谱基础搜索：冻结 Test")
            baseline_show = kg_baseline[
                [
                    "algorithm",
                    "qa_count",
                    "found_count",
                    "no_path_count",
                    "human_accuracy",
                    "mean_expanded_states",
                    "mean_examined_edges",
                    "mean_runtime_ms",
                ]
            ].copy()
            st.dataframe(
                baseline_show.round(4),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(experiment_charts.kg_baseline_chart(kg_baseline))
            st.caption(
                "human_accuracy 是当前图谱问答 Gold 的一致率，不是现实违规识别准确率；"
                "Test 仅包含一个场景。"
            )

            st.markdown("### GA、ML、LLM 冻结 Test 对比")
            kg_show = kg_final.copy()
            kg_show["accuracy"] = kg_show["accuracy"] * 100
            st.dataframe(
                kg_show.round(3),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(experiment_charts.kg_runtime_chart(kg_final))
            st.warning(
                "固定 A*、GA-A*、GA-A*+ML 和两种真实 LLM 方法均为 10/10，"
                "没有观察到正确率提升；真实 LLM 带来明显推理时间。"
                "该结果不能证明 LLM 绝对无效，只说明在该 43 题、有限竞争分支的数据设置下未带来收益。"
            )

        # ------------------------------------------------------------
        # Hybrid reasoning
        # ------------------------------------------------------------
        with experiment_tabs[2]:
            st.markdown("### 第二次汇报：103 个已匹配头盔框的选择性混合策略")
            hybrid_show = hybrid_proxy.copy()
            percent_hybrid = [
                "coverage_on_matched",
                "review_rate_on_matched",
                "decided_accuracy",
                "selective_error_rate",
                "high_risk_recall_with_review_as_missed",
                "high_risk_precision",
            ]
            for column in percent_hybrid:
                if column in hybrid_show:
                    hybrid_show[column] = pd.to_numeric(
                        hybrid_show[column], errors="coerce"
                    ) * 100
            st.dataframe(
                hybrid_show[
                    [
                        "method",
                        "n_matched",
                        "automatic_decided",
                        "review",
                        "coverage_on_matched",
                        "decided_accuracy",
                        "high_risk_recall_with_review_as_missed",
                        "high_risk_precision",
                    ]
                ].round(2),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(experiment_charts.hybrid_metric_chart(hybrid_proxy))
            show_chart(experiment_charts.hybrid_counts_chart(hybrid_proxy))
            st.info(
                "原始观测方法自动判定 103/103，条件准确率 84.47%；"
                "完整混合策略只自动判定 68/103，把 35 个样本交给复核，"
                "条件准确率提高到 89.71%。代价是覆盖率从 100% 降到 66.02%，"
                "且把复核视作未检出时，高风险召回率下降。"
            )
            st.caption(
                "该表是已匹配头盔框代理分析，不是包含人—车—头盔归属人工真值的端到端测试。"
            )
            with st.expander("查看 TP / FP / FN / TN / 复核计数明细"):
                st.dataframe(
                    hybrid_proxy[
                        [
                            "method",
                            "tp",
                            "fp",
                            "fn_decided",
                            "tn",
                            "review_positive",
                            "review_negative",
                            "coverage_on_all_gt",
                            "high_risk_recall_all_gt_with_missing_as_not_alerted",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        # ------------------------------------------------------------
        # YOLO
        # ------------------------------------------------------------
        with experiment_tabs[3]:
            st.markdown("### 第一次汇报：YOLOv10 头盔检测测试指标")
            yolo_rows = pd.DataFrame(
                [
                    {"指标": "Precision", "数值(%)": float(yolo_metrics["precision"]) * 100},
                    {"指标": "Recall", "数值(%)": float(yolo_metrics["recall"]) * 100},
                    {"指标": "mAP@0.5", "数值(%)": float(yolo_metrics["mAP50"]) * 100},
                    {"指标": "mAP@0.5:0.95", "数值(%)": float(yolo_metrics["mAP50_95"]) * 100},
                ]
            )
            st.dataframe(
                yolo_rows.round(2),
                use_container_width=True,
                hide_index=True,
            )
            show_chart(experiment_charts.yolo_metrics_chart(yolo_metrics))
            show_chart(
                experiment_charts.yolo_training_chart(
                    other_results["yolo_training"]
                )
            )
            training = other_results["yolo_training"].copy()
            training.columns = [str(c).strip() for c in training.columns]
            st.caption(
                f"训练记录包含 {len(training)} 个 epoch；"
                f"最后一个 epoch 的验证 mAP@0.5 为 "
                f"{float(training.iloc[-1]['metrics/mAP50(B)']) * 100:.2f}%。"
                "训练曲线反映验证集过程，应与独立测试集指标分开理解。"
            )
            st.info(
                "这些是头盔检测器的目标级指标，不是最终骑行违规判断准确率；"
                "人车关联、头部归属和规则触发会继续改变系统级结果。"
            )

        # ------------------------------------------------------------
        # Conclusions
        # ------------------------------------------------------------
        with experiment_tabs[4]:
            st.markdown("### 可以写进报告的结论")
            st.markdown(
                """
                1. **HelmetML 的主要收益来自支持样本数量**：从 1-shot 到 5-shot，各主要方法都有明显提升。
                2. **A0–A5 的增益与 shot 设置相关**：当前 HelmetML 四折汇总中，A3 的 1-shot 最好，A2 的 5-shot 最好；A5 并没有稳定优于 A0。
                3. **aligned/no-align 要看配对实验**：本次结果中 aligned_v2 的相对点估计为负，且没有稳定优势，应如实报告。
                4. **mini-ImageNet 与 HelmetML 不能混表**：前者是 5-way 对照，后者是头盔类型下的 2-way 分类。
                5. **知识图谱方法当前正确率饱和**：基础方法均为 10/10，GA/ML/LLM 未体现额外正确率收益；LLM 的额外耗时明显。
                6. **混合策略提高选择性准确率但降低覆盖率**：适合输出复核而不是强迫所有样本给确定结论。
                """
            )
            st.warning(
                "所有指标必须连同数据划分、样本单位、代理标签和统计口径一起报告；"
                "不能把不同模块的单模块指标相乘或拼接成虚构的端到端准确率。"
            )

        with st.expander("查看本页读取的原始结果文件位置"):
            st.code(
                "\n".join(
                    [
                        str(config.fewshot_root / "results" / "member_B" / "tables_aligned_v2"),
                        str(config.fewshot_root / "results" / "member_B" / "tables_no_align"),
                        str(config.fewshot_root / "results" / "member_B" / "paired_adapter_audit"),
                        str(config.fewshot_root / "results" / "member_A_finetune" / "comparison"),
                        str(config.fewshot_root / "results" / "member_C" / "report"),
                        str(config.legacy_root / "outputs" / "evaluation"),
                        str(config.legacy_root / "paper_figures" / "figure_inputs"),
                        str(config.legacy_root / "audit_pack"),
                        str(config.legacy_root / "kg_results" / "tables"),
                    ]
                ),
                language=None,
            )


else:
    st.subheader("系统模块来源与运行状态")
    source_rows = [
        {
            "课程汇报": "第一次·YOLOv10头盔检测",
            "代码目录": str(config.report1_root),
            "存在": config.report1_root.is_dir(),
            "当前运行模块": "modules/perception",
        },
        {
            "课程汇报": "第二次·混合风险推理",
            "代码目录": str(config.course_report2_root),
            "存在": bool(
                config.course_report2_root and config.course_report2_root.is_dir()
            ),
            "当前运行模块": "modules/hybrid_reasoning（采用第三次目录中的修正版接口）",
        },
        {
            "课程汇报": "第三次·知识图谱多跳推理",
            "代码目录": str(config.legacy_root),
            "存在": config.legacy_root.is_dir(),
            "当前运行模块": "modules/knowledge_graph",
        },
        {
            "课程汇报": "第四次·HelmetML小样本",
            "代码目录": str(config.fewshot_root),
            "存在": config.fewshot_root.is_dir(),
            "当前运行模块": "modules/fewshot",
        },
    ]
    st.dataframe(pd.DataFrame(source_rows), use_container_width=True, hide_index=True)
    st.markdown("#### 资源与依赖")
    resource_rows = [
        {"资源": key, "路径": str(value), "可用": Path(value).exists()}
        for key, value in config.as_dict().items()
        if key.endswith("_root")
        or key in {
            "road_weights",
            "helmet_weights",
            "bn_params",
            "ds_params",
            "static_triples",
        }
    ]
    st.dataframe(pd.DataFrame(resource_rows), use_container_width=True, hide_index=True)
    deps = {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "cv2",
            "numpy",
            "pandas",
            "networkx",
            "PIL",
            "torch",
            "torchvision",
            "ultralytics",
            "streamlit",
        )
    }
    st.json({"dependencies": deps, "configuration": config.as_dict()})
