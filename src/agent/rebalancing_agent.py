"""AI-powered Mutual Fund Rebalancing Agent module.

Implements deterministic, policy-driven portfolio rebalancing recommendations
based on quantitative pairwise overlap, stock exposure, and sector exposure
reports produced by ``PortfolioAnalyzer``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import pandas as pd

from src.exceptions import AgentExecutionError
from src.portfolio_analyzer import PortfolioOverlapReport


@dataclass(frozen=True)
class RiskProfilePolicy:
    """Explicit rebalancing thresholds and step controls for a risk profile.

    Attributes:
        overlap_threshold_multiplier: Multiplier applied to the request's
            ``max_overlap_threshold_pct`` (clamped to ``[0, 100]``). Values
            below ``1.0`` enforce stricter overlap limits; values above ``1.0``
            tolerate higher overlap.
        max_sector_exposure_pct: Maximum acceptable tracked portfolio exposure
            to any single sector (%).
        max_stock_exposure_pct: Maximum acceptable tracked portfolio exposure
            to any single stock (%).
        max_single_fund_weight_pct: Maximum target weight for any single fund (%).
        min_fund_weight_pct: Minimum target floor for an existing fund (%).
        rebalance_strength: Fraction in ``(0, 1]`` controlling how aggressively
            excess concentration/overlap is shifted in one rebalancing step.
        min_actionable_delta_pct: Minimum per-fund weight change (%) required
            to propose an active rebalancing trade instead of holding.
    """

    overlap_threshold_multiplier: float
    max_sector_exposure_pct: float
    max_stock_exposure_pct: float
    max_single_fund_weight_pct: float
    min_fund_weight_pct: float
    rebalance_strength: float
    min_actionable_delta_pct: float = 1.0


DEFAULT_RISK_POLICIES: dict[str, RiskProfilePolicy] = {
    "conservative": RiskProfilePolicy(
        overlap_threshold_multiplier=0.60,
        max_sector_exposure_pct=25.0,
        max_stock_exposure_pct=8.0,
        max_single_fund_weight_pct=45.0,
        min_fund_weight_pct=5.0,
        rebalance_strength=0.60,
        min_actionable_delta_pct=1.0,
    ),
    "moderate": RiskProfilePolicy(
        overlap_threshold_multiplier=0.85,
        max_sector_exposure_pct=35.0,
        max_stock_exposure_pct=12.0,
        max_single_fund_weight_pct=55.0,
        min_fund_weight_pct=5.0,
        rebalance_strength=0.40,
        min_actionable_delta_pct=1.0,
    ),
    "aggressive": RiskProfilePolicy(
        overlap_threshold_multiplier=1.25,
        max_sector_exposure_pct=45.0,
        max_stock_exposure_pct=18.0,
        max_single_fund_weight_pct=70.0,
        min_fund_weight_pct=5.0,
        rebalance_strength=0.25,
        min_actionable_delta_pct=1.0,
    ),
}


@dataclass(frozen=True)
class RebalancingRequest:
    """Input payload passed to the rebalancing agent.

    Attributes:
        current_allocations: Current mapping of ``fund_id`` to portfolio weight (%)
            or positive invested monetary amount.
        overlap_report: Quantitative overlap analysis from ``PortfolioAnalyzer``.
        risk_profile: Investor risk preference (``'conservative'``, ``'moderate'``,
            or ``'aggressive'``).
        max_overlap_threshold_pct: Desired upper limit for pairwise fund overlap
            in ``[0, 100]``.
    """

    current_allocations: Mapping[str, float]
    overlap_report: PortfolioOverlapReport | None = None
    risk_profile: str = "moderate"
    max_overlap_threshold_pct: float = 30.0


@dataclass(frozen=True)
class RebalancingRecommendation:
    """Output produced by the rebalancing agent.

    Attributes:
        summary: High-level natural-language assessment of the portfolio.
        suggested_actions: Ordered list of concrete rebalancing steps explaining
            the fund, proposed change, and quantitative reason.
        target_allocations: Suggested target weights (%) per ``fund_id``,
            non-negative and summing to ``100.0``.
        warnings: Risk or data caveats (e.g., simulated or incomplete holdings).
        target_amounts: Target monetary allocations per ``fund_id`` preserving
            the sum of ``current_allocations``.
    """

    summary: str
    suggested_actions: list[str] = field(default_factory=list)
    target_allocations: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    target_amounts: dict[str, float] = field(default_factory=dict)


class RebalancingAgent:
    """Coordinates portfolio diagnostics and generates deterministic recommendations."""

    SUPPORTED_RISK_PROFILES = {"conservative", "moderate", "aggressive"}

    def __init__(
        self,
        model_name: str | None = None,
        policy_overrides: Mapping[str, RiskProfilePolicy] | None = None,
    ) -> None:
        """Initialize the rebalancing agent with optional policy overrides.

        Args:
            model_name: Optional identifier retained for interface compatibility.
            policy_overrides: Optional mapping from risk profile name to custom
                ``RiskProfilePolicy`` thresholds.
        """
        self.model_name = model_name
        self._policies: dict[str, RiskProfilePolicy] = dict(DEFAULT_RISK_POLICIES)
        if policy_overrides:
            for profile_name, policy in policy_overrides.items():
                normalized = profile_name.strip().lower()
                if normalized not in self.SUPPORTED_RISK_PROFILES:
                    raise AgentExecutionError(
                        f"Cannot override unsupported risk profile '{profile_name}'."
                    )
                self._policies[normalized] = policy

    def get_policy(self, risk_profile: str) -> RiskProfilePolicy:
        """Return the active ``RiskProfilePolicy`` for a validated risk profile."""
        normalized = risk_profile.strip().lower()
        if normalized not in self._policies:
            supported = ", ".join(sorted(self.SUPPORTED_RISK_PROFILES))
            raise AgentExecutionError(
                f"Unsupported risk profile '{risk_profile}'. "
                f"Expected one of: {supported}."
            )
        return self._policies[normalized]

    @staticmethod
    def _validate_finite_number(value: object, label: str) -> float:
        """Validate a finite numeric value while rejecting booleans."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AgentExecutionError(
                f"{label} must be numeric, got {type(value).__name__}."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise AgentExecutionError(f"{label} must be finite, got {value}.")
        return numeric

    def validate_request(self, request: RebalancingRequest) -> None:
        """Validate allocations, risk profile, overlap threshold, and report consistency.

        Args:
            request: The ``RebalancingRequest`` to validate.

        Raises:
            AgentExecutionError: If any input is invalid or inconsistent with
                the supplied ``overlap_report``.
        """
        if not request.current_allocations:
            raise AgentExecutionError(
                "Cannot generate rebalancing advice without current fund allocations."
            )

        for fund_id, raw_amount in request.current_allocations.items():
            if not isinstance(fund_id, str) or not fund_id.strip():
                raise AgentExecutionError("Fund ID must be a non-empty string.")
            amount = self._validate_finite_number(
                raw_amount, f"Allocation for fund '{fund_id}'"
            )
            if amount <= 0:
                raise AgentExecutionError(
                    f"Allocation for fund '{fund_id}' must be greater than zero "
                    f"(got {raw_amount})."
                )

        if not isinstance(request.risk_profile, str):
            raise AgentExecutionError("Risk profile must be a string.")
        normalized_profile = request.risk_profile.strip().lower()
        if normalized_profile not in self.SUPPORTED_RISK_PROFILES:
            supported = ", ".join(sorted(self.SUPPORTED_RISK_PROFILES))
            raise AgentExecutionError(
                f"Unsupported risk profile '{request.risk_profile}'. "
                f"Expected one of: {supported}."
            )

        threshold = self._validate_finite_number(
            request.max_overlap_threshold_pct, "max_overlap_threshold_pct"
        )
        if threshold < 0.0 or threshold > 100.0:
            raise AgentExecutionError(
                "max_overlap_threshold_pct must be between 0 and 100 "
                f"(got {request.max_overlap_threshold_pct})."
            )

        if request.overlap_report is not None:
            report_funds = list(request.overlap_report.selected_fund_ids)
            if not report_funds:
                raise AgentExecutionError(
                    "Supplied overlap_report contains no selected_fund_ids."
                )

            alloc_set = set(request.current_allocations.keys())
            report_set = set(report_funds)

            extra_in_alloc = sorted(alloc_set - report_set)
            if extra_in_alloc:
                raise AgentExecutionError(
                    "Current allocations contain fund(s) absent from overlap_report: "
                    + ", ".join(extra_in_alloc)
                )

            missing_in_alloc = sorted(report_set - alloc_set)
            if missing_in_alloc:
                raise AgentExecutionError(
                    "overlap_report contains fund(s) missing from current allocations: "
                    + ", ".join(missing_in_alloc)
                )

    @staticmethod
    def _round_preserving_total(
        weights: Mapping[str, float],
        ordered_funds: list[str],
        target_total: float,
        decimals: int = 2,
    ) -> dict[str, float]:
        """Round values to ``decimals`` while preserving exact ``target_total``."""
        rounded = {
            fid: max(0.0, round(float(weights[fid]), decimals)) for fid in ordered_funds
        }
        diff = round(target_total - sum(rounded.values()), decimals)
        if diff != 0.0 and ordered_funds:
            # Adjust the largest positive allocation so non-negativity is preserved.
            anchor = max(ordered_funds, key=lambda fid: (rounded[fid], fid))
            adjusted = round(rounded[anchor] + diff, decimals)
            if adjusted >= 0.0:
                rounded[anchor] = adjusted
        return rounded

    @classmethod
    def _constrain_target_allocations(
        cls,
        weights: Mapping[str, float],
        ordered_funds: list[str],
        policy: RiskProfilePolicy,
    ) -> dict[str, float]:
        """Project target weights into policy bounds while preserving 100% total."""
        minimum = float(policy.min_fund_weight_pct)
        maximum = float(policy.max_single_fund_weight_pct)
        fund_count = len(ordered_funds)
        if (
            not math.isfinite(minimum)
            or not math.isfinite(maximum)
            or minimum < 0.0
            or maximum > 100.0
            or minimum > maximum
            or fund_count * minimum > 100.0 + 1e-9
            or fund_count * maximum < 100.0 - 1e-9
        ):
            raise AgentExecutionError(
                "The active policy's minimum and maximum fund weights cannot "
                f"accommodate a 100% allocation across {fund_count} selected funds."
            )

        bounded = {
            fid: min(max(float(weights[fid]), minimum), maximum)
            for fid in ordered_funds
        }
        difference = 100.0 - sum(bounded.values())
        if difference > 1e-9:
            adjustments = cls._distribute_with_caps(
                total_amount=difference,
                scores={fid: 1.0 for fid in ordered_funds},
                caps={fid: maximum - bounded[fid] for fid in ordered_funds},
                ordered_ids=ordered_funds,
            )
            bounded = {
                fid: bounded[fid] + adjustments[fid] for fid in ordered_funds
            }
        elif difference < -1e-9:
            adjustments = cls._distribute_with_caps(
                total_amount=-difference,
                scores={fid: 1.0 for fid in ordered_funds},
                caps={fid: bounded[fid] - minimum for fid in ordered_funds},
                ordered_ids=ordered_funds,
            )
            bounded = {
                fid: bounded[fid] - adjustments[fid] for fid in ordered_funds
            }

        scale = 100
        minimum_units = math.ceil(minimum * scale - 1e-9)
        maximum_units = math.floor(maximum * scale + 1e-9)
        total_units = 100 * scale
        if (
            fund_count * minimum_units > total_units
            or fund_count * maximum_units < total_units
        ):
            raise AgentExecutionError(
                "The active policy's minimum and maximum fund weights cannot "
                "preserve a 100% total at two-decimal precision."
            )

        units = {
            fid: min(
                max(int(round(bounded[fid] * scale)), minimum_units),
                maximum_units,
            )
            for fid in ordered_funds
        }
        remaining = total_units - sum(units.values())
        if remaining > 0:
            for fid in ordered_funds:
                adjustment = min(remaining, maximum_units - units[fid])
                units[fid] += adjustment
                remaining -= adjustment
                if remaining == 0:
                    break
        elif remaining < 0:
            for fid in reversed(ordered_funds):
                adjustment = min(-remaining, units[fid] - minimum_units)
                units[fid] -= adjustment
                remaining += adjustment
                if remaining == 0:
                    break

        if remaining != 0:
            raise AgentExecutionError(
                "Could not preserve a 100% allocation within the active policy limits."
            )
        return {fid: units[fid] / scale for fid in ordered_funds}

    @staticmethod
    def _extract_fund_names(report: PortfolioOverlapReport) -> dict[str, str]:
        """Extract fund_id -> fund_name mapping if present in report.fund_allocations."""
        if (
            not report.fund_allocations.empty
            and "fund_id" in report.fund_allocations.columns
            and "fund_name" in report.fund_allocations.columns
        ):
            return {
                str(row["fund_id"]): str(row["fund_name"])
                for _, row in report.fund_allocations.iterrows()
            }
        return {}

    @staticmethod
    def _extract_warnings(report: PortfolioOverlapReport) -> list[str]:
        """Collect data-quality and disclaimer warnings deterministically."""
        warnings: list[str] = []
        seen: set[str] = set()
        for note in report.notes:
            if note not in seen:
                seen.add(note)
                warnings.append(note)

        joined = " ".join(warnings).lower()
        if "simulated" in joined:
            disclaimer = (
                "Simulated holdings warning: recommendations are strictly educational "
                "and do not guarantee returns or substitute for financial advice."
            )
            if disclaimer not in seen:
                warnings.append(disclaimer)
        return warnings

    @staticmethod
    def _has_sufficient_report_data(report: PortfolioOverlapReport) -> bool:
        """Verify required quantitative tables are present and non-empty."""
        return (
            not report.overlap_matrix.empty
            and not report.stock_exposure.empty
            and not report.sector_exposure.empty
        )

    def _compute_fund_pressures(
        self,
        fund_ids: list[str],
        current_pct: dict[str, float],
        report: PortfolioOverlapReport,
        policy: RiskProfilePolicy,
        effective_overlap_limit: float,
    ) -> tuple[dict[str, float], dict[str, list[str]], dict[str, float]]:
        """Score overlap, sector, stock, and single-fund pressures per fund."""
        pressures: dict[str, float] = {fid: 0.0 for fid in fund_ids}
        reasons: dict[str, list[str]] = {fid: [] for fid in fund_ids}
        max_overlap_per_fund: dict[str, float] = {fid: 0.0 for fid in fund_ids}

        # 1. Pairwise overlap pressure
        overlap_matrix = report.overlap_matrix
        for fid in fund_ids:
            if fid not in overlap_matrix.index:
                continue
            other_overlaps: list[tuple[str, float]] = [
                (other, float(overlap_matrix.loc[fid, other]))
                for other in fund_ids
                if other != fid and other in overlap_matrix.columns
            ]
            if not other_overlaps:
                continue
            worst_other, worst_val = max(
                other_overlaps, key=lambda item: (item[1], item[0])
            )
            max_overlap_per_fund[fid] = worst_val
            if worst_val > effective_overlap_limit:
                excess = worst_val - effective_overlap_limit
                # Weight pressure slightly higher for heavier portfolio positions.
                weight_factor = 0.5 + (current_pct[fid] / 100.0)
                pressures[fid] += excess * weight_factor
                reasons[fid].append(
                    f"pairwise overlap of {worst_val:.2f}% with {worst_other} "
                    f"exceeds {effective_overlap_limit:.2f}% policy limit"
                )

        # 2. Sector concentration pressure
        stock_df = report.stock_exposure
        has_fund_weights = "fund_holding_weights_pct" in stock_df.columns
        over_sectors = report.sector_exposure[
            report.sector_exposure["portfolio_exposure_pct"]
            > policy.max_sector_exposure_pct
        ].sort_values(by=["portfolio_exposure_pct", "sector"], ascending=[False, True])

        if has_fund_weights and not over_sectors.empty:
            for _, sec_row in over_sectors.iterrows():
                sector_name = str(sec_row["sector"])
                sector_exp = float(sec_row["portfolio_exposure_pct"])
                sector_excess = sector_exp - policy.max_sector_exposure_pct
                sector_stocks = stock_df[stock_df["sector"] == sector_name]

                fund_sector_weights: dict[str, float] = {fid: 0.0 for fid in fund_ids}
                for _, s_row in sector_stocks.iterrows():
                    weights_map = s_row["fund_holding_weights_pct"]
                    if isinstance(weights_map, Mapping):
                        for fid in fund_ids:
                            fund_sector_weights[fid] += float(weights_map.get(fid, 0.0))

                total_sec_w = sum(fund_sector_weights.values())
                if total_sec_w > 0:
                    for fid in fund_ids:
                        share = fund_sector_weights[fid] / total_sec_w
                        if share > 0:
                            pressures[fid] += sector_excess * share
                            reasons[fid].append(
                                f"contributes to {sector_name} sector exposure "
                                f"({sector_exp:.2f}% > {policy.max_sector_exposure_pct:.2f}% limit)"
                            )

        # 3. Single-stock concentration pressure
        over_stocks = stock_df[
            stock_df["portfolio_exposure_pct"] > policy.max_stock_exposure_pct
        ].sort_values(
            by=["portfolio_exposure_pct", "stock_symbol"], ascending=[False, True]
        )
        if has_fund_weights and not over_stocks.empty:
            for _, st_row in over_stocks.iterrows():
                symbol = str(st_row["stock_symbol"])
                stock_exp = float(st_row["portfolio_exposure_pct"])
                stock_excess = stock_exp - policy.max_stock_exposure_pct
                weights_map = st_row["fund_holding_weights_pct"]
                if not isinstance(weights_map, Mapping):
                    continue
                total_stk_w = sum(float(weights_map.get(fid, 0.0)) for fid in fund_ids)
                if total_stk_w > 0:
                    for fid in fund_ids:
                        fw = float(weights_map.get(fid, 0.0))
                        if fw > 0:
                            pressures[fid] += stock_excess * (fw / total_stk_w)
                            reasons[fid].append(
                                f"drives {symbol} concentration "
                                f"({stock_exp:.2f}% > {policy.max_stock_exposure_pct:.2f}% limit)"
                            )

        # 4. Single-fund allocation concentration pressure
        for fid in fund_ids:
            if current_pct[fid] > policy.max_single_fund_weight_pct:
                alloc_excess = current_pct[fid] - policy.max_single_fund_weight_pct
                pressures[fid] += alloc_excess
                reasons[fid].append(
                    f"fund allocation ({current_pct[fid]:.2f}%) exceeds "
                    f"{policy.max_single_fund_weight_pct:.2f}% single-fund cap"
                )

        return pressures, reasons, max_overlap_per_fund

    def generate_recommendations(
        self, request: RebalancingRequest
    ) -> RebalancingRecommendation:
        """Generate deterministic portfolio rebalancing recommendations.

        Args:
            request: Validated ``RebalancingRequest`` with an attached
                ``PortfolioOverlapReport``.

        Returns:
            ``RebalancingRecommendation`` with non-negative target percentages
            summing to ``100.0``, preserved total monetary amounts, explainable
            actions, and data-quality warnings.

        Raises:
            AgentExecutionError: If request validation fails or ``overlap_report``
                is missing.
        """
        self.validate_request(request)

        if request.overlap_report is None:
            raise AgentExecutionError(
                "A PortfolioOverlapReport is required to generate rebalancing "
                "recommendations safely."
            )

        report = request.overlap_report
        fund_ids = list(report.selected_fund_ids)
        normalized_profile = request.risk_profile.strip().lower()
        policy = self.get_policy(normalized_profile)
        effective_overlap_limit = min(
            100.0,
            float(request.max_overlap_threshold_pct)
            * policy.overlap_threshold_multiplier,
        )

        total_input = sum(float(request.current_allocations[fid]) for fid in fund_ids)
        current_pct = {
            fid: (float(request.current_allocations[fid]) / total_input) * 100.0
            for fid in fund_ids
        }
        is_monetary = not math.isclose(total_input, 100.0, rel_tol=1e-6, abs_tol=1e-4)

        warnings = self._extract_warnings(report)
        fund_names = self._extract_fund_names(report)

        def _build_hold_recommendation(
            summary_msg: str, action_reason: str
        ) -> RebalancingRecommendation:
            target_pct = self._constrain_target_allocations(
                current_pct, fund_ids, policy
            )
            constrained_funds = [
                fid
                for fid in fund_ids
                if not math.isclose(
                    target_pct[fid], current_pct[fid], rel_tol=0.0, abs_tol=1e-9
                )
            ]
            if constrained_funds:
                changes = "; ".join(
                    f"{fund_names.get(fid, fid)}: {current_pct[fid]:.2f}% to "
                    f"{target_pct[fid]:.2f}%"
                    for fid in constrained_funds
                )
                action_reason = f"Apply policy fund-weight limits: {changes}."
            target_amt = {
                fid: round((target_pct[fid] / 100.0) * total_input, 2)
                for fid in fund_ids
            }
            target_amt = self._round_preserving_total(
                target_amt, fund_ids, round(total_input, 2)
            )
            return RebalancingRecommendation(
                summary=summary_msg,
                suggested_actions=[action_reason],
                target_allocations=target_pct,
                warnings=warnings,
                target_amounts=target_amt,
            )

        if len(fund_ids) < 2 or not self._has_sufficient_report_data(report):
            insufficient_warning = (
                "Insufficient portfolio analysis data to propose allocation changes; "
                "maintaining current weights without inventing holdings."
            )
            if insufficient_warning not in warnings:
                warnings.append(insufficient_warning)
            return _build_hold_recommendation(
                summary_msg=(
                    f"No rebalancing changes proposed ({normalized_profile} profile): "
                    "insufficient multi-fund exposure data in the overlap report."
                ),
                action_reason=(
                    "Hold all current fund allocations: quantitative overlap/exposure "
                    "tables are incomplete for automated rebalancing."
                ),
            )

        pressures, reasons, max_overlap = self._compute_fund_pressures(
            fund_ids=fund_ids,
            current_pct=current_pct,
            report=report,
            policy=policy,
            effective_overlap_limit=effective_overlap_limit,
        )

        # No thresholds breached anywhere -> clean hold recommendation.
        if all(p <= 1e-9 for p in pressures.values()):
            return _build_hold_recommendation(
                summary_msg=(
                    f"Portfolio aligns with your {normalized_profile} profile "
                    f"(effective overlap limit {effective_overlap_limit:.2f}%): "
                    "no rebalancing required."
                ),
                action_reason=(
                    "Hold current allocations across all selected funds: pairwise "
                    "overlap, sector exposure, stock concentration, and fund weights "
                    "are within policy limits."
                ),
            )

        min_pressure = min(pressures.values())
        avg_pressure = sum(pressures.values()) / len(fund_ids)
        donor_cutoff = (
            min_pressure + 1e-9
            if min_pressure <= 1e-9
            else max(min_pressure + 1e-9, avg_pressure - 1e-9)
        )
        recipient_cutoff = 1e-9 if min_pressure <= 1e-9 else avg_pressure + 1e-9

        # Donors: funds with strictly higher pressure than the portfolio floor.
        donors = [
            fid
            for fid in fund_ids
            if pressures[fid] > donor_cutoff
            and current_pct[fid] > policy.min_fund_weight_pct
        ]
        # Recipients: zero-pressure funds (when available) or lowest-pressure funds.
        recipients = [
            fid
            for fid in fund_ids
            if fid not in donors
            and pressures[fid] <= recipient_cutoff
            and current_pct[fid] < policy.max_single_fund_weight_pct
        ]

        if not donors or not recipients:
            no_internal_warning = (
                "Policy thresholds were exceeded, but all selected funds carry "
                "similar overlap/concentration pressure or capacity limits; "
                "no internal shift among existing funds can resolve this without "
                "evaluating an external diversifying fund."
            )
            if no_internal_warning not in warnings:
                warnings.append(no_internal_warning)
            return _build_hold_recommendation(
                summary_msg=(
                    f"No internal rebalancing shift recommended ({normalized_profile} "
                    "profile): existing funds share similar concentration or overlap "
                    "constraints."
                ),
                action_reason=(
                    "Hold current allocations: internal shifts among the report's "
                    "funds would not materially improve diversification."
                ),
            )

        desired_reductions: dict[str, float] = {}
        for fid in donors:
            excess_over_min = pressures[fid] - min_pressure
            max_reducible = max(0.0, current_pct[fid] - policy.min_fund_weight_pct)
            desired_reductions[fid] = min(
                max_reducible, excess_over_min * policy.rebalance_strength
            )

        recipient_headroom = {
            fid: max(0.0, policy.max_single_fund_weight_pct - current_pct[fid])
            for fid in recipients
        }
        total_desired_shift = sum(desired_reductions.values())
        total_headroom = sum(recipient_headroom.values())
        actual_shift = min(total_desired_shift, total_headroom)

        if actual_shift < policy.min_actionable_delta_pct:
            return _build_hold_recommendation(
                summary_msg=(
                    f"Portfolio is close to {normalized_profile} policy limits: "
                    "computed adjustments are below the minimum actionable threshold."
                ),
                action_reason=(
                    "Hold current allocations: indicated adjustments are smaller than "
                    f"{policy.min_actionable_delta_pct:.2f}%."
                ),
            )

        # Scale donor reductions to match actual_shift.
        donor_deltas = {
            fid: actual_shift * (desired_reductions[fid] / total_desired_shift)
            for fid in donors
        }

        # Score recipients favoring zero/lowest pressure and lower overlap, capped by headroom.
        raw_scores = {
            fid: max(0.1, (avg_pressure - pressures[fid]) + 1.0)
            / (1.0 + max_overlap[fid] / 100.0)
            for fid in recipients
        }
        recipient_deltas = self._distribute_with_caps(
            total_amount=actual_shift,
            scores=raw_scores,
            caps=recipient_headroom,
            ordered_ids=recipients,
        )

        raw_targets = dict(current_pct)
        for fid, delta in donor_deltas.items():
            raw_targets[fid] -= delta
        for fid, delta in recipient_deltas.items():
            raw_targets[fid] += delta

        target_pct = self._constrain_target_allocations(raw_targets, fund_ids, policy)
        target_amt_raw = {
            fid: (target_pct[fid] / 100.0) * total_input for fid in fund_ids
        }
        target_amt = self._round_preserving_total(
            target_amt_raw, fund_ids, round(total_input, 2)
        )

        suggested_actions = self._format_actions(
            fund_ids=fund_ids,
            fund_names=fund_names,
            current_pct=current_pct,
            target_pct=target_pct,
            current_amounts=request.current_allocations,
            target_amounts=target_amt,
            is_monetary=is_monetary,
            reasons=reasons,
            max_overlap=max_overlap,
            min_delta=policy.min_actionable_delta_pct,
        )

        if not suggested_actions:
            return _build_hold_recommendation(
                summary_msg=(
                    f"Portfolio aligns closely with your {normalized_profile} profile: "
                    "no material rebalancing actions needed."
                ),
                action_reason="Hold current allocations across all selected funds.",
            )

        final_deltas = {
            fid: target_pct[fid] - current_pct[fid]
            for fid in fund_ids
            if abs(target_pct[fid] - current_pct[fid])
            >= policy.min_actionable_delta_pct * 0.5
        }
        reduced_count = sum(1 for delta in final_deltas.values() if delta < 0.0)
        increased_count = sum(1 for delta in final_deltas.values() if delta > 0.0)
        redistributed_weight = round(
            sum(-delta for delta in final_deltas.values() if delta < 0.0), 2
        )
        summary = (
            f"Rebalancing plan generated for {normalized_profile} profile "
            f"(effective overlap limit {effective_overlap_limit:.2f}%): "
            f"proposed {reduced_count} reduction(s) and {increased_count} increase(s) "
            f"across {redistributed_weight:.2f}% of portfolio weight."
        )

        return RebalancingRecommendation(
            summary=summary,
            suggested_actions=suggested_actions,
            target_allocations=target_pct,
            warnings=warnings,
            target_amounts=target_amt,
        )

    @staticmethod
    def _distribute_with_caps(
        total_amount: float,
        scores: Mapping[str, float],
        caps: Mapping[str, float],
        ordered_ids: list[str],
    ) -> dict[str, float]:
        """Distribute ``total_amount`` proportionally to ``scores`` without exceeding ``caps``."""
        allocated: dict[str, float] = {fid: 0.0 for fid in ordered_ids}
        remaining = total_amount
        active = [fid for fid in ordered_ids if caps[fid] > 1e-9]

        while remaining > 1e-9 and active:
            score_sum = sum(scores[fid] for fid in active)
            if score_sum <= 0:
                break
            next_active: list[str] = []
            progress = 0.0
            for fid in active:
                headroom = caps[fid] - allocated[fid]
                share = remaining * (scores[fid] / score_sum)
                if share >= headroom - 1e-9:
                    allocated[fid] += headroom
                    progress += headroom
                else:
                    allocated[fid] += share
                    progress += share
                    next_active.append(fid)
            remaining -= progress
            if progress <= 1e-9:
                break
            active = next_active

        return allocated

    @staticmethod
    def _format_actions(
        fund_ids: list[str],
        fund_names: Mapping[str, str],
        current_pct: Mapping[str, float],
        target_pct: Mapping[str, float],
        current_amounts: Mapping[str, float],
        target_amounts: Mapping[str, float],
        is_monetary: bool,
        reasons: Mapping[str, list[str]],
        max_overlap: Mapping[str, float],
        min_delta: float,
    ) -> list[str]:
        """Build deterministically ordered human-readable rebalancing action strings."""
        reductions: list[tuple[float, str, str]] = []
        increases: list[tuple[float, str, str]] = []

        for fid in fund_ids:
            delta_pct = target_pct[fid] - current_pct[fid]
            if abs(delta_pct) < min_delta * 0.5:
                continue

            label = f"{fund_names[fid]} ({fid})" if fid in fund_names else fid
            amt_clause = ""
            if is_monetary:
                delta_amt = target_amounts[fid] - float(current_amounts[fid])
                amt_clause = (
                    f" [amount {float(current_amounts[fid]):,.2f} -> "
                    f"{target_amounts[fid]:,.2f}, delta {delta_amt:+,.2f}]"
                )

            if delta_pct < 0:
                unique_reasons = list(dict.fromkeys(reasons[fid]))
                reason_text = "; ".join(unique_reasons) or (
                    "reduces overall portfolio concentration"
                )
                msg = (
                    f"Reduce {label} from {current_pct[fid]:.2f}% to "
                    f"{target_pct[fid]:.2f}% ({delta_pct:+.2f}%){amt_clause}. "
                    f"Reason: {reason_text}."
                )
                reductions.append((abs(delta_pct), fid, msg))
            else:
                reason_text = (
                    f"improves diversification (max pairwise overlap {max_overlap[fid]:.2f}% "
                    "and lower concentration pressure)"
                )
                msg = (
                    f"Increase {label} from {current_pct[fid]:.2f}% to "
                    f"{target_pct[fid]:.2f}% ({delta_pct:+.2f}%){amt_clause}. "
                    f"Reason: {reason_text}."
                )
                increases.append((abs(delta_pct), fid, msg))

        reductions.sort(key=lambda item: (-item[0], item[1]))
        increases.sort(key=lambda item: (-item[0], item[1]))

        return [item[2] for item in reductions] + [item[2] for item in increases]
