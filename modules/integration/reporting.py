"""JSON/CSV export and video orchestration."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2

from .pipeline import CampusSafetyPipeline


SUMMARY_FIELDS = [
    "frame_id",
    "image_id",
    "timestamp_seconds",
    "rule_level",
    "official_risk_level",
    "integrated_level",
    "needs_review",
    "fired_rules",
    "person_count",
    "vehicle_count",
    "helmet_box_count",
    "rider_candidate_count",
    "fewshot_status",
    "fewshot_mismatch_count",
    "reasoning_path_count",
    "recommended_actions",
    "total_ms",
]


def save_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return path


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    final = result.get("final_result") or {}
    timings = result.get("timings_ms") or {}
    return {
        "frame_id": result.get("frame_id"),
        "image_id": result.get("image_id"),
        "timestamp_seconds": result.get("timestamp_seconds"),
        "rule_level": final.get("rule_level"),
        "official_risk_level": final.get("official_risk_level"),
        "integrated_level": final.get("integrated_level"),
        "needs_review": final.get("needs_review"),
        "fired_rules": ";".join(final.get("fired_rules") or []),
        "person_count": final.get("person_count"),
        "vehicle_count": final.get("vehicle_count"),
        "helmet_box_count": final.get("helmet_box_count"),
        "rider_candidate_count": final.get("rider_candidate_count"),
        "fewshot_status": final.get("fewshot_status"),
        "fewshot_mismatch_count": final.get("fewshot_mismatch_count"),
        "reasoning_path_count": final.get("reasoning_path_count"),
        "recommended_actions": ";".join(final.get("recommended_actions") or []),
        "total_ms": timings.get("total_ms"),
    }


def write_summary_csv(path: str | Path, results: list[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_row(row) for row in results)
    return path


def run_video(
    video_path: str | Path,
    output_dir: str | Path,
    pipeline: CampusSafetyPipeline,
    *,
    campus_scene: bool,
    conf: float = 0.25,
    high_conf: float = 0.55,
    image_size: int = 640,
    max_frames: int = 30,
    frame_step: int = 1,
    fewshot_options: dict[str, Any] | None = None,
    save_video: bool = True,
) -> dict[str, Any]:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在：{video_path}")
    if max_frames < 1 or frame_step < 1:
        raise ValueError("max_frames 与 frame_step 必须大于0")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not (0 < fps <= 240):
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    movie_path = output_dir / "annotated.mp4"
    if save_video and width > 0 and height > 0:
        writer = cv2.VideoWriter(
            str(movie_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / frame_step,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"视频写出失败：{movie_path}")

    from ..integration.legacy import get_symbol

    annotate = get_symbol(
        pipeline.detector.config, "ebike_safety.detection", "annotate"
    )
    results: list[dict[str, Any]] = []
    raw_index = 0
    jsonl_path = output_dir / "frames.jsonl"
    try:
        with jsonl_path.open("w", encoding="utf-8") as handle:
            while len(results) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_index += 1
                if (raw_index - 1) % frame_step != 0:
                    continue
                result = pipeline.process_frame(
                    frame,
                    frame_id=raw_index,
                    image_id=f"{video_path.stem}:frame{raw_index:06d}",
                    timestamp_seconds=(raw_index - 1) / fps,
                    campus_scene=campus_scene,
                    conf=conf,
                    high_conf=high_conf,
                    image_size=image_size,
                    fewshot_options=fewshot_options,
                    source={"video": str(video_path)},
                )
                results.append(result)
                handle.write(
                    json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                )
                if writer is not None:
                    writer.write(annotate(frame, result["detection"]))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not results:
        raise RuntimeError("视频未读取到任何帧")
    csv_path = write_summary_csv(output_dir / "summary.csv", results)
    return {
        "frames_processed": len(results),
        "fps": fps,
        "jsonl": str(jsonl_path),
        "csv": str(csv_path),
        "video": str(movie_path) if save_video and writer is not None else None,
        "results": results,
    }

