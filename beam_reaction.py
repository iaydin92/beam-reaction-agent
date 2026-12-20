from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, Field


class PointLoad(BaseModel):
    position: float
    magnitude: float


class DistributedLoad(BaseModel):
    start: float
    end: float
    intensity: float


class BeamInput(BaseModel):
    span: float
    point_loads: list[PointLoad] = Field(default_factory=list)
    distributed_loads: list[DistributedLoad] = Field(default_factory=list)
    force_unit: str
    length_unit: str


class BeamInputError(ValueError):
    pass


@dataclass(frozen=True)
class BeamResult:
    span: float
    reaction_a: float
    reaction_b: float
    total_applied_load: float
    total_applied_moment: float
    force_balance_residual: float
    moment_balance_residual: float
    force_unit: str
    length_unit: str

    def as_dict(self) -> dict[str, object]:
        force_tolerance = 1e-9 * max(
            1.0,
            abs(self.total_applied_load),
            abs(self.reaction_a),
            abs(self.reaction_b),
        )
        moment_tolerance = 1e-9 * max(1.0, abs(self.total_applied_moment))
        return {
            "geometry": {
                "span": self.span,
                "support_A_position": 0.0,
                "support_B_position": self.span,
            },
            "reactions": {
                "A": self.reaction_a,
                "B": self.reaction_b,
            },
            "units": {
                "force": self.force_unit,
                "length": self.length_unit,
                "distributed_load": f"{self.force_unit}/{self.length_unit}",
            },
            "load_checks": {
                "total_applied_load": self.total_applied_load,
                "total_applied_moment_about_A": self.total_applied_moment,
            },
            "equilibrium": {
                "force_balance_residual": self.force_balance_residual,
                "moment_balance_residual": self.moment_balance_residual,
                "passed": abs(self.force_balance_residual) <= force_tolerance
                and abs(self.moment_balance_residual) <= moment_tolerance,
            },
            "sign_convention": "Reactions are positive upward; applied loads are positive downward.",
        }


def _require_finite(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise BeamInputError(f"{label} must be finite.")


def calculate_reactions(beam: BeamInput) -> BeamResult:
    _require_finite(beam.span, "Span")
    if beam.span <= 0:
        raise BeamInputError("Span must be greater than zero.")

    force_unit = beam.force_unit.strip()
    length_unit = beam.length_unit.strip()
    if not force_unit or not length_unit:
        raise BeamInputError("Units must not be blank.")

    resultants: list[tuple[float, float]] = []
    for index, load in enumerate(beam.point_loads, start=1):
        _require_finite(load.position, f"Point load {index} position")
        _require_finite(load.magnitude, f"Point load {index} magnitude")
        if not 0 <= load.position <= beam.span:
            raise BeamInputError(
                f"Point load {index} position must be between 0 and the span."
            )
        resultants.append((load.magnitude, load.position))

    for index, load in enumerate(beam.distributed_loads, start=1):
        _require_finite(load.start, f"Distributed load {index} start")
        _require_finite(load.end, f"Distributed load {index} end")
        _require_finite(load.intensity, f"Distributed load {index} intensity")
        if not 0 <= load.start < load.end <= beam.span:
            raise BeamInputError(
                f"Distributed load {index} must satisfy 0 <= start < end <= span."
            )
        magnitude = load.intensity * (load.end - load.start)
        centroid = (load.start + load.end) / 2
        resultants.append((magnitude, centroid))

    total_load = math.fsum(magnitude for magnitude, _ in resultants)
    total_moment = math.fsum(
        magnitude * position for magnitude, position in resultants
    )
    reaction_b = total_moment / beam.span
    reaction_a = total_load - reaction_b
    force_balance_residual = reaction_a + reaction_b - total_load
    moment_balance_residual = reaction_b * beam.span - total_moment

    return BeamResult(
        span=beam.span,
        reaction_a=reaction_a,
        reaction_b=reaction_b,
        total_applied_load=total_load,
        total_applied_moment=total_moment,
        force_balance_residual=force_balance_residual,
        moment_balance_residual=moment_balance_residual,
        force_unit=force_unit,
        length_unit=length_unit,
    )
