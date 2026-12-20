"""Archived simple interface for the integrated CampusGuard pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from modules.fewshot.classifier import demo_support_paths
from modules.integration.config import SystemConfig
from modules.integration.factory import build_pipeline
from modules.integration.legacy import get_symbol
from modules.integration.reporting import run_video


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CampusGuard 校园头盔安全检测", layout="wide")
st.title("CampusGuard：校园电动车头盔安全检测")
st.caption("YOLOv10 · 空间关联 · HelmetML 小样本 · 混合风险推理 · 知识图谱解释")


@st.cache_resource(show_spinner="正在准备集成链路")
def get_config() -> SystemConfig:
    return SystemConfig.load(project_root=ROOT)


@st.cache_resource(show_spinner="正在加载模型与知识图谱")
def get_pipeline(with_fewshot: bool):
    return build_pipeline(get_config(), with_fewshot=with_fewshot)


config = get_config()
missing = config.missing_runtime_resources()
if missing:
    st.error("运行资源不完整：" + "；".join(f"{k}: {v}" for k, v in missing.items()))
    st.stop()

with st.sidebar:
    st.subheader("场景与检测参数")
    campus_scene = st.checkbox("已确认画面属于校园电动车场景", value=True)
    conf = st.slider("检测置信度", 0.10, 0.70, 0.25, 0.05)
    high_conf = st.slider("高风险头盔置信度", 0.40, 0.95, 0.55, 0.05)
    image_size = st.select_slider("检测尺寸", [320, 416, 512, 640], value=640)
    use_fewshot = st.toggle("启用 HelmetML 小样本辅助复核", value=False)
    fewshot_method = st.selectbox(
        "A0–A5 方法", ["A0", "A1", "A2", "A3", "A4", "A5"], index=0
    )
    st.caption("默认关闭以保证 CPU 视频速度；单图演示可使用 half-face 5-shot。")

pipeline = get_pipeline(use_fewshot)
tab_image, tab_video, tab_contract = st.tabs(
    ["单图安全检测", "短视频检测", "结果结构"]
)

fewshot_options = None
if use_fewshot:
    try:
        correct, incorrect = demo_support_paths(config)
        fewshot_options = {
            "helmet_type": "half-face",
            "support_correct": correct,
            "support_incorrect": incorrect,
            "shot": 5,
            "method": fewshot_method,
            "seed": 2026,
        }
    except Exception as exc:
        st.warning(f"演示支持集不可用，小样本模块将跳过：{exc}")

with tab_image:
    upload = st.file_uploader("上传 JPG / PNG", type=["jpg", "jpeg", "png"])
    if upload is not None:
        frame = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            st.error("图片解码失败")
        else:
            with st.spinner("正在执行完整链路"):
                result = pipeline.process_frame(
                    frame,
                    frame_id=1,
                    image_id=Path(upload.name).stem,
                    campus_scene=campus_scene,
                    conf=conf,
                    high_conf=high_conf,
                    image_size=image_size,
                    fewshot_options=fewshot_options,
                    source={"input_type": "upload_image", "filename": upload.name},
                )
            annotate_fn = get_symbol(
                config, "ebike_safety.detection", "annotate"
            )
            annotated = annotate_fn(frame, result["detection"])
            left, right = st.columns(2)
            with left:
                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    use_column_width=True,
                )
            with right:
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    use_column_width=True,
                )
            final = result["final_result"]
            a, b, c, d = st.columns(4)
            a.metric("人员框", final["person_count"])
            b.metric("车辆框", final["vehicle_count"])
            c.metric("候选骑行者", final["rider_candidate_count"])
            d.metric("图谱路径", final["reasoning_path_count"])
            level = final["official_risk_level"] or "待复核"
            if level == "高风险":
                st.error(f"风险级别：{level}")
            elif level == "待复核":
                st.warning(f"风险级别：{level}")
            else:
                st.success(f"风险级别：{level}")
            st.write("触发规则：", "、".join(final.get("fired_rules") or []) or "无")
            st.write("建议动作：", "、".join(final.get("recommended_actions") or []) or "无")
            with st.expander("各阶段结果"):
                st.json(
                    {
                        "fewshot": result["fewshot"],
                        "auxiliary_review": result["auxiliary_review"],
                        "knowledge": result["knowledge"],
                    }
                )
            st.download_button(
                "下载完整 JSON",
                json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
                "campusguard_result.json",
                "application/json",
            )

with tab_video:
    upload_video = st.file_uploader(
        "上传 MP4 / AVI / MOV", type=["mp4", "avi", "mov"]
    )
    max_frames = st.number_input("最多处理帧数", 1, 300, 30, 5)
    save_video = st.checkbox("保存标注视频", value=False)
    if upload_video is not None and st.button("开始处理", type="primary"):
        with tempfile.TemporaryDirectory(prefix="campusguard_") as temp_dir:
            temp = Path(temp_dir)
            source = temp / f"input{Path(upload_video.name).suffix.lower()}"
            source.write_bytes(upload_video.getvalue())
            try:
                outcome = run_video(
                    source,
                    temp / "output",
                    pipeline,
                    campus_scene=campus_scene,
                    conf=conf,
                    high_conf=high_conf,
                    image_size=image_size,
                    max_frames=int(max_frames),
                    fewshot_options=fewshot_options,
                    save_video=save_video,
                )
            except Exception as exc:
                st.error(f"视频处理失败：{exc}")
            else:
                st.success(f"已处理 {outcome['frames_processed']} 帧")
                rows = [row["final_result"] for row in outcome["results"]]
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "下载逐帧 CSV",
                    Path(outcome["csv"]).read_bytes(),
                    "campusguard_video_summary.csv",
                    "text/csv",
                )

with tab_contract:
    st.markdown(
        """
        每帧遵循 `campusguard-frame-v1`：

        `detection → association → fewshot（可选）→ risk → auxiliary_review → knowledge → final_result`

        小样本结果只做一致性复核，不覆盖由 YOLO 观测校准的规则、BN 与 D-S 结果；
        所有图谱解释都来自当前动态场景图和静态领域三元组的真实路径。
        """
    )

