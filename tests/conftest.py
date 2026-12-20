from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.integration.config import SystemConfig


@pytest.fixture(scope="session")
def config() -> SystemConfig:
    return SystemConfig.load(project_root=ROOT)


def make_v3(status: str, confidence: float = 0.9) -> dict:
    class_name = "With Helmet" if status == "with_helmet" else "Without Helmet"
    helmet = {
        "class_name": class_name,
        "confidence": confidence,
        "box": [100.0, 20.0, 160.0, 80.0],
    }
    person = {"class_name": "person", "confidence": 0.9, "box": [80, 50, 200, 300]}
    vehicle = {"class_name": "bicycle", "confidence": 0.9, "box": [50, 200, 250, 360]}
    level = "高风险" if status == "without_helmet" else "未发现明确违规"
    rules = ["R01"] if status == "without_helmet" else ["R02"]
    return {
        "roads": [person, vehicle],
        "helmets": [helmet],
        "riders": [
            {
                "person": person,
                "vehicle": vehicle,
                "helmet": helmet,
                "vehicle_score": 0.8,
                "helmet_evidence_score": 0.9,
                "status": status,
                "reason": "synthetic fixture",
            }
        ],
        "unmatched_helmets": [],
        "decision": {
            "level": level,
            "fired_rules": rules,
            "reasons": ["synthetic fixture"],
            "facts": {},
        },
        "diagnostics": {"vehicle_boxes": 1},
    }

