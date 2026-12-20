"""Read-only association view over the legacy V3 result."""

from __future__ import annotations

from typing import Any


class ObjectAssociator:
    """Expose person-vehicle-helmet links already produced by V3.

    Detection and association are deliberately not recomputed here. The
    upstream ``ebike_safety.detection.infer`` function performs both in one
    audited call, so a second association pass could change its conservative
    ambiguity semantics.
    """

    def process(self, v3_result: dict[str, Any]) -> dict[str, Any]:
        associations = []
        for index, rider in enumerate(v3_result.get("riders") or [], 1):
            if not isinstance(rider, dict):
                continue
            associations.append(
                {
                    "rider_id": f"rider{index}",
                    "person": rider.get("person"),
                    "vehicle": rider.get("vehicle"),
                    "helmet": rider.get("helmet"),
                    "vehicle_score": rider.get("vehicle_score"),
                    "helmet_evidence_score": rider.get("helmet_evidence_score"),
                    "status": rider.get("status", "unknown"),
                    "reason": rider.get("reason", ""),
                }
            )
        return {
            "associations": associations,
            "unmatched_helmets": list(v3_result.get("unmatched_helmets") or []),
            "rider_count": len(associations),
            "diagnostics": v3_result.get("diagnostics") or {},
        }

