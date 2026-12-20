"""CampusGuard command line entry point.

Examples:
    python main.py check
    python main.py image --input assets/demo.jpg --campus-scene --fewshot-demo
    python main.py video --input assets/demo.mp4 --campus-scene --max-frames 30
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.fewshot.classifier import demo_support_paths
from modules.integration.config import ConfigurationError, SystemConfig
from modules.integration.factory import build_pipeline
from modules.integration.reporting import run_video, save_json


ROOT = Path(__file__).resolve().parent


def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"图片不存在：{path}")
    array = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if array is None:
        raise RuntimeError(f"图片解码失败：{path}")
    return array


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("输出图片扩展名必须为 jpg/jpeg/png")
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError("标注图片编码失败")
    encoded.tofile(str(path))


def annotate(config: SystemConfig, frame: np.ndarray, v3: dict[str, Any]) -> np.ndarray:
    from modules.integration.legacy import get_symbol

    annotate_fn = get_symbol(config, "ebike_safety.detection", "annotate")
    return annotate_fn(frame, v3)


def make_fewshot_options(
    args: argparse.Namespace,
    config: SystemConfig,
) -> dict[str, Any] | None:
    if not args.fewshot and not args.fewshot_demo:
        return None
    shot = int(args.shot)
    if args.fewshot_demo:
        if shot != 5:
            raise ValueError("仓库自带演示支持集是 5-shot；请设置 --shot 5")
        if args.helmet_type != "half-face":
            raise ValueError("仓库自带演示支持集只覆盖 half-face")
        correct, incorrect = demo_support_paths(config)
    else:
        if not args.support_correct_dir or not args.support_incorrect_dir:
            raise ValueError(
                "启用 --fewshot 时必须同时提供正确/错误支持样本目录"
            )
        correct_dir = Path(args.support_correct_dir)
        incorrect_dir = Path(args.support_incorrect_dir)
        correct = sorted(
            p
            for p in correct_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        incorrect = sorted(
            p
            for p in incorrect_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if len(correct) < shot or len(incorrect) < shot:
            raise ValueError(
                f"{shot}-shot 支持样本不足：正确={len(correct)}，错误={len(incorrect)}"
            )
        correct, incorrect = correct[:shot], incorrect[:shot]
    return {
        "helmet_type": args.helmet_type,
        "support_correct": correct,
        "support_incorrect": incorrect,
        "shot": shot,
        "method": args.fewshot_method,
        "seed": int(args.seed),
    }


def command_check(args: argparse.Namespace) -> int:
    config = SystemConfig.load(args.config, project_root=ROOT)
    status = {
        "project_root": str(config.project_root),
        "config": config.as_dict(),
        "missing": config.missing_runtime_resources(),
        "python": sys.version.split()[0],
        "package_availability": {
            name: importlib.util.find_spec(name) is not None
            for name in (
                "cv2",
                "numpy",
                "yaml",
                "networkx",
                "PIL",
                "torch",
                "streamlit",
            )
        },
    }
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if not status["missing"] else 2


def command_image(args: argparse.Namespace) -> int:
    config = SystemConfig.load(args.config, project_root=ROOT)
    options = make_fewshot_options(args, config)
    pipeline = build_pipeline(config, with_fewshot=options is not None)
    frame = read_image(Path(args.input))
    result = pipeline.process_frame(
        frame,
        frame_id=1,
        image_id=Path(args.input).stem,
        campus_scene=bool(args.campus_scene),
        conf=args.conf,
        high_conf=args.high_conf,
        image_size=args.image_size,
        fewshot_options=options,
        source={"input_type": "image", "input_file": str(Path(args.input))},
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    json_path = save_json(out / "result.json", result)
    image_path = out / "annotated.jpg"
    write_image(image_path, annotate(config, frame, result["detection"]))
    print(
        json.dumps(
            {
                "result": str(json_path),
                "annotated_image": str(image_path),
                "final_result": result["final_result"],
                "timings_ms": result["timings_ms"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def command_video(args: argparse.Namespace) -> int:
    config = SystemConfig.load(args.config, project_root=ROOT)
    options = make_fewshot_options(args, config)
    pipeline = build_pipeline(config, with_fewshot=options is not None)
    outcome = run_video(
        args.input,
        args.output,
        pipeline,
        campus_scene=bool(args.campus_scene),
        conf=args.conf,
        high_conf=args.high_conf,
        image_size=args.image_size,
        max_frames=args.max_frames,
        frame_step=args.frame_step,
        fewshot_options=options,
        save_video=args.save_video,
    )
    printable = {key: value for key, value in outcome.items() if key != "results"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="默认优先读取 configs/system.local.yaml，否则读取 system.yaml",
    )
    scene = parser.add_mutually_exclusive_group(required=True)
    scene.add_argument(
        "--campus-scene",
        dest="campus_scene",
        action="store_true",
        help="人工确认输入属于校园相关场景",
    )
    scene.add_argument(
        "--scene-unconfirmed",
        dest="campus_scene",
        action="store_false",
        help="场景未确认，系统保守输出待复核",
    )
    parser.set_defaults(campus_scene=False)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--high-conf", type=float, default=0.55)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--fewshot", action="store_true", help="启用小样本头盔分类")
    parser.add_argument(
        "--fewshot-demo",
        action="store_true",
        help="启用第四次报告自带的 half-face 5-shot 演示支持集",
    )
    parser.add_argument(
        "--helmet-type",
        choices=("full-face", "half-face", "modular", "off-road"),
        default="half-face",
    )
    parser.add_argument(
        "--fewshot-method",
        choices=("A0", "A1", "A2", "A3", "A4", "A5"),
        default="A0",
    )
    parser.add_argument("--shot", type=int, choices=(1, 5), default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--support-correct-dir")
    parser.add_argument("--support-incorrect-dir")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CampusGuard 校园头盔安全检测")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="检查配置、资源和依赖")
    check.add_argument("--config", default=None)
    check.set_defaults(func=command_check)

    image = sub.add_parser("image", help="处理单张图片")
    add_common(image)
    image.add_argument("--input", required=True)
    image.add_argument("--output", default="results/image")
    image.set_defaults(func=command_image)

    video = sub.add_parser("video", help="处理短视频")
    add_common(video)
    video.add_argument("--input", required=True)
    video.add_argument("--output", default="results/video")
    video.add_argument("--max-frames", type=int, default=30)
    video.add_argument("--frame-step", type=int, default=1)
    video.add_argument("--save-video", action="store_true")
    video.set_defaults(func=command_video)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigurationError, FileNotFoundError, RuntimeError, ValueError, TypeError) as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

