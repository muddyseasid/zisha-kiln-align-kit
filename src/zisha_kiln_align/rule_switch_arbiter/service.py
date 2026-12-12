"""System-driven rule-version switch arbiter and versioned rule-profile registry."""

from __future__ import annotations

from decimal import Decimal
from typing import Mapping, Sequence

from .contracts import (
    InFlightCycle,
    RuleProfile,
    RuleSwitchDecision,
    UnknownRuleVersionError,
)


def build_default_rule_profiles(
    decimal_prec: int = 34,
    quantize_scale: Decimal = Decimal("0.000000000001"),
) -> dict[str, RuleProfile]:
    """Register the two supported quality-control rule versions.

    v1 reproduces the historical shrinkage calibration and drift thresholds;
    v2 tightens the calibration factor, warp threshold, and narrows the
    temperature-critical window so the two versions yield distinct, testable
    numerical results while keeping the same deterministic reduction contracts.
    """
    return {
        "kiln-rule-v1": RuleProfile(
            rule_version="kiln-rule-v1",
            target_calibration_factor=Decimal("1.000"),
            max_warp_threshold=Decimal("1.25"),
            outlier_z_threshold=Decimal("3.0"),
            quarantine_residual_limit=Decimal("2.40"),
            gate_temperature=Decimal("1.0"),
            temp_critical_center_c=Decimal("1220.0"),
            temp_critical_margin_c=Decimal("12.0"),
            decimal_prec=decimal_prec,
            quantize_scale=quantize_scale,
        ),
        "kiln-rule-v2": RuleProfile(
            rule_version="kiln-rule-v2",
            target_calibration_factor=Decimal("1.035"),
            max_warp_threshold=Decimal("1.05"),
            outlier_z_threshold=Decimal("2.6"),
            quarantine_residual_limit=Decimal("2.10"),
            gate_temperature=Decimal("0.9"),
            temp_critical_center_c=Decimal("1220.0"),
            temp_critical_margin_c=Decimal("8.0"),
            decimal_prec=decimal_prec,
            quantize_scale=quantize_scale,
        ),
    }


class RuleSwitchArbiter:
    """Decides *when* a quality-control rule version may be cut over.

    The decision is made by the system rather than the operator: an immediate
    switch is only granted while no cycles are in flight and no temperature-
    critical kiln cars are unresolved, which prevents fast-switch misjudgement
    near the vitrification point without blocking production scheduling on a
    full tail-car wait when the kiln is genuinely quiescent.
    """

    def __init__(self, profiles: Mapping[str, RuleProfile] | None = None) -> None:
        self._profiles: dict[str, RuleProfile] = dict(profiles or build_default_rule_profiles())

    @property
    def profiles(self) -> dict[str, RuleProfile]:
        """Return a copy of the registered rule profiles keyed by rule version."""
        return dict(self._profiles)

    def get_profile(self, rule_version: str) -> RuleProfile:
        """Look up a registered rule profile or raise for an unknown version."""
        try:
            return self._profiles[rule_version]
        except KeyError as exc:
            raise UnknownRuleVersionError(
                f"Rule version '{rule_version}' is not registered"
            ) from exc

    def evaluate_switch(
        self,
        target_rule_version: str,
        active_rule_version: str,
        in_flight: Sequence[InFlightCycle],
    ) -> RuleSwitchDecision:
        """Evaluate a requested cutover and return a reason-annotated verdict."""
        if target_rule_version not in self._profiles:
            return RuleSwitchDecision(
                requested_rule_version=target_rule_version,
                active_rule_version=active_rule_version,
                action="reject",
                reason_code="unknown_rule_version",
                reason=(
                    f"目标规则版本 '{target_rule_version}' 未在规则注册表中登记，"
                    "系统拒绝切换以避免无规则质控入账。"
                ),
                in_flight_cycles=len(in_flight),
                temperature_critical_cars=(),
                quorum_required=0,
            )

        if target_rule_version == active_rule_version:
            return RuleSwitchDecision(
                requested_rule_version=target_rule_version,
                active_rule_version=active_rule_version,
                action="reject",
                reason_code="already_active",
                reason=(
                    f"规则版本 '{target_rule_version}' 已是当前生效版本，"
                    "无需切换，避免产生冗余世代。"
                ),
                in_flight_cycles=len(in_flight),
                temperature_critical_cars=(),
                quorum_required=0,
            )

        target_profile = self._profiles[target_rule_version]
        quorum = max(1, target_profile.min_quiescent_cars)

        critical_cars = self._collect_temperature_critical_cars(in_flight, target_profile)
        if in_flight and critical_cars:
            return RuleSwitchDecision(
                requested_rule_version=target_rule_version,
                active_rule_version=active_rule_version,
                action="defer",
                reason_code="temperature_critical_in_flight",
                reason=(
                    f"检测到 {len(critical_cars)} 个处于温度临界窗"
                    f"({target_profile.temp_critical_center_c}±"
                    f"{target_profile.temp_critical_margin_c}℃) 的在途窑次 "
                    f"{list(critical_cars)}，且仍有 {len(in_flight)} 个质控周期在途；"
                    "立即快切会让同一窑次混用两版线缩率，系统暂缓切换，"
                    "待临界窑次核清后自动放行，无需等待全部尾车。"
                ),
                in_flight_cycles=len(in_flight),
                temperature_critical_cars=critical_cars,
                quorum_required=quorum,
            )

        if in_flight:
            return RuleSwitchDecision(
                requested_rule_version=target_rule_version,
                active_rule_version=active_rule_version,
                action="defer",
                reason_code="in_flight_cycles_unsettled",
                reason=(
                    f"当前有 {len(in_flight)} 个质控周期在途未入账，"
                    "此刻切换会使在途新版结果与旧版账本交错；"
                    "系统暂缓切换，待在途周期提交或回滚结清后放行。"
                ),
                in_flight_cycles=len(in_flight),
                temperature_critical_cars=(),
                quorum_required=quorum,
            )

        return RuleSwitchDecision(
            requested_rule_version=target_rule_version,
            active_rule_version=active_rule_version,
            action="switch_now",
            reason_code="quiescent_window_clear",
            reason=(
                "无在途质控周期且无温度临界窑车，满足静默窗口仲裁条件，"
                f"系统批准立即由 '{active_rule_version}' 切换至 '{target_rule_version}'，"
                "切换后质控与权重入账统一使用新版规则。"
            ),
            in_flight_cycles=0,
            temperature_critical_cars=(),
            quorum_required=quorum,
        )

    def _collect_temperature_critical_cars(
        self,
        in_flight: Sequence[InFlightCycle],
        profile: RuleProfile,
    ) -> tuple[str, ...]:
        """Return the sorted batch keys whose readings enter the critical window."""
        critical = {
            cycle.batch_key
            for cycle in in_flight
            if any(profile.is_temperature_critical(temp) for temp in cycle.peak_temps_c)
        }
        return tuple(sorted(critical))
