"""Versioned rule profiles and system-driven rule-switch arbitration contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


class UnknownRuleVersionError(LookupError):
    """Raised when a rule switch targets a rule version absent from the profile registry."""


class RuleSwitchRejectedError(RuntimeError):
    """Raised when a caller forces a cutover that the system arbiter deferred or rejected."""


@dataclass(frozen=True)
class RuleProfile:
    """Numerical and gating parameters bound to one immutable quality-control rule version.

    ``target_calibration_factor`` scales the measured linear-shrinkage target before
    gradient accumulation, so different rule versions genuinely produce different
    shrinkage/weight results while sharing the same deterministic arithmetic path.
    Drift-gate thresholds and the temperature-critical window are versioned too,
    guaranteeing that quality control and weight bookkeeping always run one rule set.
    """

    rule_version: str
    target_calibration_factor: Decimal
    max_warp_threshold: Decimal
    outlier_z_threshold: Decimal
    quarantine_residual_limit: Decimal
    gate_temperature: Decimal
    # Kiln cars whose peak temperature (in Celsius) lies within this symmetric
    # margin of the vitrification critical point are temperature-critical.
    temp_critical_center_c: Decimal
    temp_critical_margin_c: Decimal
    # Minimum quiescent window (no in-flight cars, no critical cars) for a safe cutover.
    min_quiescent_cars: int = 1
    decimal_prec: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")

    def is_temperature_critical(self, peak_temp_c: Decimal) -> bool:
        """Return whether a peak-temperature reading sits inside the critical window."""
        return abs(peak_temp_c - self.temp_critical_center_c) <= self.temp_critical_margin_c


@dataclass(frozen=True)
class InFlightCycle:
    """A kiln cycle currently running quality-control computation but not yet committed."""

    batch_key: str
    rule_version: str
    generation: int
    epoch: int
    peak_temps_c: tuple[Decimal, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RuleSwitchDecision:
    """System verdict on when to cut over, with a machine code and an explanatory reason."""

    requested_rule_version: str
    active_rule_version: str
    action: str  # "switch_now" | "defer" | "reject"
    reason_code: str
    reason: str
    in_flight_cycles: int
    temperature_critical_cars: tuple[str, ...]
    quorum_required: int

    def to_dict(self) -> dict[str, object]:
        """Serialize the arbitration verdict into JSON-compatible primitives."""
        return {
            "requested_rule_version": self.requested_rule_version,
            "active_rule_version": self.active_rule_version,
            "action": self.action,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "in_flight_cycles": self.in_flight_cycles,
            "temperature_critical_cars": list(self.temperature_critical_cars),
            "quorum_required": self.quorum_required,
        }


@dataclass(frozen=True)
class RuleCutoverRecord:
    """Ledger-level outcome of cutting the active head over to another rule version."""

    from_generation: int
    to_generation: int
    from_rule_version: str
    to_rule_version: str
    epoch: int
    fenced_commits: int
    decision: RuleSwitchDecision
