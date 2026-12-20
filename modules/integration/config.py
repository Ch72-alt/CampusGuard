"""Configuration loading and path resolution for the integrated system."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Any


class ConfigurationError(ValueError):
    """Raised when a required path or setting is missing."""


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"配置文件不存在：{path}")
    text = path.read_text(encoding="utf-8-sig")
    try:
        import yaml

        data = yaml.safe_load(text) or {}
    except ImportError:  # JSON is valid YAML and keeps the loader usable without PyYAML.
        import json

        data = json.loads(text)
    if not isinstance(data, dict):
        raise ConfigurationError("配置文件根对象必须是映射")
    return data


def _resolve_path(value: str | os.PathLike | None, base: Path) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


@dataclass(frozen=True)
class SystemConfig:
    """Resolved paths used by the CampusGuard adapters.

    Algorithm implementations remain in the three verified course-report
    projects. This object only describes where those projects and their
    runtime resources are located.
    """

    project_root: Path
    report1_root: Path
    legacy_root: Path
    fewshot_root: Path
    course_report2_root: Path | None
    road_weights: Path
    helmet_weights: Path
    bn_params: Path
    ds_params: Path
    static_triples: Path
    results_dir: Path
    default_fewshot_type: str = "half-face"
    default_fewshot_method: str = "A0"
    default_kg_method: str = "astar_fixed"

    @classmethod
    def load(
        cls,
        config_path: str | os.PathLike | None = None,
        *,
        project_root: str | os.PathLike | None = None,
    ) -> "SystemConfig":
        root = (
            Path(project_root).expanduser().resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        if config_path is None:
            local = root / "configs" / "system.local.yaml"
            config_path = local if local.is_file() else root / "configs" / "system.yaml"
        cfg_path = Path(config_path).expanduser().resolve()
        raw = _read_yaml(cfg_path)
        base = cfg_path.parent.parent

        legacy_root = (
            _resolve_path(os.getenv("CAMPUSGUARD_LEGACY_ROOT"), root)
            or _resolve_path(raw.get("legacy_root"), base)
        )
        fewshot_root = (
            _resolve_path(os.getenv("CAMPUSGUARD_FEWSHOT_ROOT"), root)
            or _resolve_path(raw.get("fewshot_root"), base)
        )
        if legacy_root is None:
            raise ConfigurationError("未配置 legacy_root")
        if fewshot_root is None:
            raise ConfigurationError("未配置 fewshot_root")
        report1_root = _resolve_path(raw.get("report1_root"), base)
        if report1_root is None:
            raise ConfigurationError("未配置 report1_root（第一次汇报源码目录）")

        def under_legacy(key: str, default: str) -> Path:
            explicit = _resolve_path(raw.get(key), base)
            return explicit or (legacy_root / default).resolve()

        return cls(
            project_root=root,
            report1_root=report1_root,
            legacy_root=legacy_root,
            fewshot_root=fewshot_root,
            course_report2_root=_resolve_path(raw.get("course_report2_root"), base),
            road_weights=under_legacy("road_weights", "models/yolov10n.pt"),
            helmet_weights=under_legacy(
                "helmet_weights", "outputs/train/ebike_v10n/weights/best.pt"
            ),
            bn_params=under_legacy("bn_params", "reasoning/models/bn_cpt.json"),
            ds_params=under_legacy("ds_params", "reasoning/models/ds_reliability.json"),
            static_triples=under_legacy("static_triples", "kg_data/static_triples.jsonl"),
            results_dir=_resolve_path(raw.get("results_dir"), base)
            or (root / "results").resolve(),
            default_fewshot_type=str(raw.get("default_fewshot_type", "half-face")),
            default_fewshot_method=str(raw.get("default_fewshot_method", "A0")),
            default_kg_method=str(raw.get("default_kg_method", "astar_fixed")),
        )

    def missing_runtime_resources(self) -> dict[str, str]:
        resources = {
            "report1_root": self.report1_root,
            "legacy_root": self.legacy_root,
            "fewshot_root": self.fewshot_root,
            "road_weights": self.road_weights,
            "helmet_weights": self.helmet_weights,
            "bn_params": self.bn_params,
            "ds_params": self.ds_params,
            "static_triples": self.static_triples,
        }
        return {name: str(path) for name, path in resources.items() if not path.exists()}

    def validate(self, *, allow_missing_fewshot: bool = False) -> None:
        missing = self.missing_runtime_resources()
        if allow_missing_fewshot:
            missing.pop("fewshot_root", None)
        if missing:
            detail = "；".join(f"{name}={path}" for name, path in missing.items())
            raise ConfigurationError(f"运行资源缺失：{detail}")

    def as_dict(self) -> dict[str, str | None]:
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in self.__dict__.items()
        }

