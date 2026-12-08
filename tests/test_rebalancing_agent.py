"""Comprehensive unit tests for src/agent/rebalancing_agent.py."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from data.holdings_loader import load_holdings_data
from src.agent.rebalancing_agent import (
    RebalancingAgent,
    RebalancingRecommendation,
    RebalancingRequest,
    RiskProfilePolicy,
)
from src.exceptions import AgentExecutionError
from src.portfolio_analyzer import PortfolioAnalyzer, PortfolioOverlapReport


def _make_sector_concentrated_df() -> pd.DataFrame:
    """Create a complete, non-simulated dataset with high sector concentration."""
    return pd.DataFrame(
        [
            # FUND_FIN_A: 90% Financial Services, 10% Tech
            {
                "fund_id": "FUND_FIN_A",
                "fund_name": "Alpha Banking Fund",
                "category": "Sectoral",
                "amc": "AMC 1",
                "stock_symbol": "BANK1",
                "company_name": "Bank One Ltd",
                "sector": "Financial Services",
                "weight_pct": 55.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_FIN_A",
                "fund_name": "Alpha Banking Fund",
                "category": "Sectoral",
                "amc": "AMC 1",
                "stock_symbol": "BANK2",
                "company_name": "Bank Two Ltd",
                "sector": "Financial Services",
                "weight_pct": 35.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_FIN_A",
                "fund_name": "Alpha Banking Fund",
                "category": "Sectoral",
                "amc": "AMC 1",
                "stock_symbol": "TECH1",
                "company_name": "Tech One Ltd",
                "sector": "Information Technology",
                "weight_pct": 10.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            # FUND_FIN_B: 80% Financial Services, 20% Energy (shares BANK1 with FUND_FIN_A)
            {
                "fund_id": "FUND_FIN_B",
                "fund_name": "Beta Financial Fund",
                "category": "Large Cap",
                "amc": "AMC 2",
                "stock_symbol": "BANK1",
                "company_name": "Bank One Ltd",
                "sector": "Financial Services",
                "weight_pct": 45.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_FIN_B",
                "fund_name": "Beta Financial Fund",
                "category": "Large Cap",
                "amc": "AMC 2",
                "stock_symbol": "BANK3",
                "company_name": "Bank Three Ltd",
                "sector": "Financial Services",
                "weight_pct": 35.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_FIN_B",
                "fund_name": "Beta Financial Fund",
                "category": "Large Cap",
                "amc": "AMC 2",
                "stock_symbol": "ENG1",
                "company_name": "Energy One Ltd",
                "sector": "Energy",
                "weight_pct": 20.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            # FUND_DIV_C: 0% Financial Services, 100% Healthcare & Consumer
            {
                "fund_id": "FUND_DIV_C",
                "fund_name": "Gamma Diversified Fund",
                "category": "Mid Cap",
                "amc": "AMC 3",
                "stock_symbol": "HLTH1",
                "company_name": "Health One Ltd",
                "sector": "Healthcare",
                "weight_pct": 60.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_DIV_C",
                "fund_name": "Gamma Diversified Fund",
                "category": "Mid Cap",
                "amc": "AMC 3",
                "stock_symbol": "CONS1",
                "company_name": "Consumer One Ltd",
                "sector": "FMCG",
                "weight_pct": 40.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
        ]
    )


def test_excessive_overlap_rebalances_into_diversifying_fund_and_preserves_money() -> None:
    """Excessive pairwise overlap trims overlapping funds and shifts to low-overlap fund."""
    df = load_holdings_data()
    amounts = {"SIM_LC_01": 45_000.0, "SIM_FC_02": 45_000.0, "SIM_MC_04": 10_000.0}
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"], amounts
    )

    agent = RebalancingAgent()
    rec = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="conservative",
            max_overlap_threshold_pct=30.0,
        )
    )

    assert isinstance(rec, RebalancingRecommendation)
    assert set(rec.target_allocations.keys()) == {"SIM_LC_01", "SIM_FC_02", "SIM_MC_04"}
    # Never recommend SIM_ELSS_03 which is in CSV but absent from report
    assert "SIM_ELSS_03" not in rec.target_allocations
    assert "SIM_ELSS_03" not in " ".join(rec.suggested_actions)

    # Non-negative weights summing to 100% and monetary total preserved at 100,000
    assert all(w >= 0.0 for w in rec.target_allocations.values())
    assert pytest.approx(sum(rec.target_allocations.values()), abs=1e-6) == 100.0
    assert all(a >= 0.0 for a in rec.target_amounts.values())
    assert pytest.approx(sum(rec.target_amounts.values()), abs=1e-6) == 100_000.0

    # Overlapping large/flexi funds reduced; zero-overlap midcap fund increased
    assert rec.target_allocations["SIM_LC_01"] < 45.0
    assert rec.target_allocations["SIM_FC_02"] < 45.0
    assert rec.target_allocations["SIM_MC_04"] > 10.0

    # Every action explains fund, change, and quantitative reason
    assert len(rec.suggested_actions) == 3
    for action in rec.suggested_actions:
        assert "Reason:" in action
        assert "%" in action

    # Simulated & incomplete data warnings propagated; no return guarantees
    joined_warnings = " ".join(rec.warnings)
    assert "SIMULATED_DATA" in joined_warnings
    assert "Incomplete holdings disclosure" in joined_warnings
    assert "guarantee" in joined_warnings.lower()


def test_conservative_single_fund_cap_is_enforced_for_400k_portfolio() -> None:
    """A 250k holding in a 400k portfolio cannot exceed the 45% conservative cap."""
    df = load_holdings_data()
    amounts = {
        "SIM_LC_01": 250_000.0,
        "SIM_FC_02": 100_000.0,
        "SIM_MC_04": 50_000.0,
    }
    report = PortfolioAnalyzer(df).analyze_portfolio(
        list(amounts), amounts
    )
    agent = RebalancingAgent()
    request = RebalancingRequest(
        current_allocations=amounts,
        overlap_report=report,
        risk_profile="conservative",
    )

    recommendation = agent.generate_recommendations(request)
    policy = agent.get_policy("conservative")

    assert recommendation.target_allocations["SIM_LC_01"] == 45.0
    assert all(
        policy.min_fund_weight_pct <= weight <= policy.max_single_fund_weight_pct
        for weight in recommendation.target_allocations.values()
    )
    assert sum(recommendation.target_allocations.values()) == pytest.approx(100.0)
    assert recommendation.target_amounts["SIM_LC_01"] == 180_000.0
    assert sum(recommendation.target_amounts.values()) == pytest.approx(400_000.0)
    assert recommendation == agent.generate_recommendations(request)


def test_summary_reports_final_redistributed_weight_after_policy_cap() -> None:
    """Summary movement reflects the final 17.50-point reduction and three increases."""
    df = load_holdings_data()
    amounts = {
        "SIM_LC_01": 250_000.0,
        "SIM_FC_02": 50_000.0,
        "SIM_MC_04": 50_000.0,
        "SIM_ELSS_03": 50_000.0,
    }
    report = PortfolioAnalyzer(df).analyze_portfolio(list(amounts), amounts)
    recommendation = RebalancingAgent().generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="conservative",
            max_overlap_threshold_pct=100.0,
        )
    )
    current_weights = {
        fund_id: amount / sum(amounts.values()) * 100.0
        for fund_id, amount in amounts.items()
    }
    reduced_weight = sum(
        max(current_weights[fid] - recommendation.target_allocations[fid], 0.0)
        for fid in amounts
    )
    increased_weight = sum(
        max(recommendation.target_allocations[fid] - current_weights[fid], 0.0)
        for fid in amounts
    )

    assert reduced_weight == pytest.approx(17.50)
    assert increased_weight == pytest.approx(17.50)
    assert len(recommendation.suggested_actions) == 4
    assert (
        "proposed 1 reduction(s) and 3 increase(s) across 17.50% of portfolio weight."
        in recommendation.summary
    )


def test_risk_profiles_ordering_from_conservative_to_aggressive() -> None:
    """Conservative shifts more aggressively than moderate, and aggressive tolerates more."""
    df = load_holdings_data()
    amounts = {"SIM_LC_01": 40_000.0, "SIM_FC_02": 40_000.0, "SIM_MC_04": 20_000.0}
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"], amounts
    )

    agent = RebalancingAgent()
    # At max_overlap_threshold_pct=20.0:
    # - conservative limit = 12.0% (excess 9.7%, strength 0.60)
    # - moderate limit = 17.0% (excess 4.7%, strength 0.40)
    # - aggressive limit = 25.0% (21.7% <= 25.0%, tolerated)
    rec_cons = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="conservative",
            max_overlap_threshold_pct=20.0,
        )
    )
    rec_mod = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="moderate",
            max_overlap_threshold_pct=20.0,
        )
    )
    rec_agg = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="aggressive",
            max_overlap_threshold_pct=20.0,
        )
    )

    # All profiles keep valid 100% sums and 100k monetary sums
    for profile, rec in zip(
        ("conservative", "moderate", "aggressive"),
        (rec_cons, rec_mod, rec_agg),
    ):
        policy = agent.get_policy(profile)
        assert all(
            policy.min_fund_weight_pct
            <= weight
            <= policy.max_single_fund_weight_pct
            for weight in rec.target_allocations.values()
        )
        assert pytest.approx(sum(rec.target_allocations.values()), abs=1e-6) == 100.0
        assert pytest.approx(sum(rec.target_amounts.values()), abs=1e-6) == 100_000.0

    # Conservative adds the most to the diversifying fund, aggressive tolerates and holds
    assert rec_cons.target_allocations["SIM_MC_04"] > rec_mod.target_allocations["SIM_MC_04"]
    assert rec_mod.target_allocations["SIM_MC_04"] > rec_agg.target_allocations["SIM_MC_04"]
    assert rec_agg.target_allocations["SIM_MC_04"] == pytest.approx(20.0)


def test_aggressive_tolerates_moderate_overlap_that_conservative_trims() -> None:
    """Aggressive tolerates 21.7% overlap (default 30% * 1.25 = 37.5%), conservative does not."""
    df = load_holdings_data()
    amounts = {"SIM_LC_01": 40.0, "SIM_FC_02": 40.0, "SIM_MC_04": 20.0}
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"], amounts
    )

    agent = RebalancingAgent()
    rec_cons = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="conservative",
            max_overlap_threshold_pct=30.0,
        )
    )
    rec_agg = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="aggressive",
            max_overlap_threshold_pct=30.0,
        )
    )

    assert rec_cons.target_allocations["SIM_MC_04"] > 20.0
    assert rec_agg.target_allocations["SIM_MC_04"] == pytest.approx(20.0)
    assert "no rebalancing required" in rec_agg.summary.lower()


def test_sector_concentration_triggers_rebalance_with_sector_reason() -> None:
    """Excessive sector exposure triggers reductions citing the over-concentrated sector."""
    df = _make_sector_concentrated_df()
    # Keep overlap limit high (100%) so only sector/stock concentration drives rebalancing
    amounts = {"FUND_FIN_A": 40_000.0, "FUND_FIN_B": 40_000.0, "FUND_DIV_C": 20_000.0}
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["FUND_FIN_A", "FUND_FIN_B", "FUND_DIV_C"], amounts
    )

    rec = RebalancingAgent().generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts,
            overlap_report=report,
            risk_profile="moderate",
            max_overlap_threshold_pct=100.0,
        )
    )

    assert rec.target_allocations["FUND_DIV_C"] > 20.0
    assert any("Financial Services" in action for action in rec.suggested_actions)
    # Non-simulated complete dataset should not trigger simulated/incomplete warnings
    assert rec.warnings == []


def test_no_change_cases_hold_cleanly() -> None:
    """Diversified portfolio and symmetric two-fund overlap both hold safely."""
    df = load_holdings_data()
    analyzer = PortfolioAnalyzer(df)

    # Case 1: Disjoint funds within all moderate thresholds -> clean hold
    amounts_disjoint = {"SIM_LC_01": 50.0, "SIM_MC_04": 50.0}
    report_disjoint = analyzer.analyze_portfolio(
        ["SIM_LC_01", "SIM_MC_04"], amounts_disjoint
    )
    rec_disjoint = RebalancingAgent().generate_recommendations(
        RebalancingRequest(
            current_allocations=amounts_disjoint,
            overlap_report=report_disjoint,
            risk_profile="moderate",
        )
    )
    assert rec_disjoint.target_allocations == {"SIM_LC_01": 50.0, "SIM_MC_04": 50.0}
    assert "no rebalancing required" in rec_disjoint.summary.lower()
    assert rec_disjoint.suggested_actions[0].startswith("Hold current allocations")

    # Case 2: Two funds cannot satisfy the conservative 45% maximum and 100% total.
    amounts_two = {"SIM_LC_01": 50.0, "SIM_FC_02": 50.0}
    report_two = analyzer.analyze_portfolio(["SIM_LC_01", "SIM_FC_02"], amounts_two)
    with pytest.raises(AgentExecutionError, match="cannot accommodate"):
        RebalancingAgent().generate_recommendations(
            RebalancingRequest(
                current_allocations=amounts_two,
                overlap_report=report_two,
                risk_profile="conservative",
                max_overlap_threshold_pct=15.0,
            )
        )


def test_configurable_policy_overrides() -> None:
    """Custom RiskProfilePolicy overrides control agent behavior."""
    df = load_holdings_data()
    amounts = {"SIM_LC_01": 50.0, "SIM_MC_04": 50.0}
    report = PortfolioAnalyzer(df).analyze_portfolio(["SIM_LC_01", "SIM_MC_04"], amounts)

    strict_policy = RiskProfilePolicy(
        overlap_threshold_multiplier=1.0,
        max_sector_exposure_pct=10.0,
        max_stock_exposure_pct=4.0,
        max_single_fund_weight_pct=40.0,
        min_fund_weight_pct=5.0,
        rebalance_strength=0.5,
    )
    agent = RebalancingAgent(policy_overrides={"moderate": strict_policy})
    assert agent.get_policy("moderate") == strict_policy

    # Two funds cannot satisfy the custom 40% maximum and a 100% total.
    with pytest.raises(AgentExecutionError, match="cannot accommodate"):
        agent.generate_recommendations(
            RebalancingRequest(
                current_allocations=amounts,
                overlap_report=report,
                risk_profile="moderate",
            )
        )

    with pytest.raises(AgentExecutionError, match="unsupported risk profile"):
        RebalancingAgent(policy_overrides={"invalid": strict_policy})


def test_missing_report_and_insufficient_report_data_fail_safely() -> None:
    """Missing report raises AgentExecutionError; empty report tables hold safely."""
    agent = RebalancingAgent()

    with pytest.raises(AgentExecutionError, match="PortfolioOverlapReport is required"):
        agent.generate_recommendations(
            RebalancingRequest(
                current_allocations={"SIM_LC_01": 50.0, "SIM_FC_02": 50.0},
                overlap_report=None,
            )
        )

    incomplete_report = PortfolioOverlapReport(
        selected_fund_ids=["SIM_LC_01", "SIM_FC_02"],
        overlap_matrix=pd.DataFrame(),
        common_holdings=pd.DataFrame(),
        sector_exposure=pd.DataFrame(),
        notes=["Incomplete holdings disclosure."],
    )
    rec = agent.generate_recommendations(
        RebalancingRequest(
            current_allocations={"SIM_LC_01": 60_000.0, "SIM_FC_02": 40_000.0},
            overlap_report=incomplete_report,
        )
    )
    assert rec.target_allocations == {"SIM_LC_01": 55.0, "SIM_FC_02": 45.0}
    assert rec.target_amounts == {"SIM_LC_01": 55_000.0, "SIM_FC_02": 45_000.0}
    assert rec.suggested_actions[0].startswith("Apply policy fund-weight limits:")
    assert any("Insufficient portfolio analysis data" in w for w in rec.warnings)


@pytest.mark.parametrize(
    "bad_request",
    [
        RebalancingRequest(current_allocations={}),
        RebalancingRequest(current_allocations={"SIM_LC_01": 0.0}),
        RebalancingRequest(current_allocations={"SIM_LC_01": -50.0}),
        RebalancingRequest(current_allocations={"SIM_LC_01": math.nan}),
        RebalancingRequest(current_allocations={"SIM_LC_01": math.inf}),
        RebalancingRequest(current_allocations={"SIM_LC_01": True}),
        RebalancingRequest(current_allocations={"SIM_LC_01": "100"}),  # type: ignore[dict-item]
        RebalancingRequest(current_allocations={"   ": 100.0}),
        RebalancingRequest(current_allocations={"SIM_LC_01": 100.0}, risk_profile="yolo"),
        RebalancingRequest(
            current_allocations={"SIM_LC_01": 100.0},
            max_overlap_threshold_pct=-1.0,
        ),
        RebalancingRequest(
            current_allocations={"SIM_LC_01": 100.0},
            max_overlap_threshold_pct=101.0,
        ),
        RebalancingRequest(
            current_allocations={"SIM_LC_01": 100.0},
            max_overlap_threshold_pct=math.nan,
        ),
    ],
)
def test_invalid_inputs_raise_agent_execution_error(
    bad_request: RebalancingRequest,
) -> None:
    """Invalid allocations, risk profiles, and overlap thresholds raise AgentExecutionError."""
    agent = RebalancingAgent()
    with pytest.raises(AgentExecutionError):
        agent.validate_request(bad_request)


def test_report_fund_consistency_validation() -> None:
    """Mismatched fund sets between current_allocations and overlap_report raise."""
    df = load_holdings_data()
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02"],
        {"SIM_LC_01": 50.0, "SIM_FC_02": 50.0},
    )
    agent = RebalancingAgent()

    with pytest.raises(AgentExecutionError, match="absent from overlap_report"):
        agent.validate_request(
            RebalancingRequest(
                current_allocations={"SIM_LC_01": 50.0, "SIM_FC_02": 30.0, "SIM_MC_04": 20.0},
                overlap_report=report,
            )
        )

    with pytest.raises(AgentExecutionError, match="missing from current allocations"):
        agent.validate_request(
            RebalancingRequest(
                current_allocations={"SIM_LC_01": 100.0},
                overlap_report=report,
            )
        )


def test_recommendations_are_deterministically_repeatable() -> None:
    """Repeated calls with identical inputs produce identical recommendations."""
    df = load_holdings_data()
    amounts = {"SIM_LC_01": 45_000.0, "SIM_FC_02": 35_000.0, "SIM_MC_04": 20_000.0}
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"], amounts
    )
    request = RebalancingRequest(
        current_allocations=amounts,
        overlap_report=report,
        risk_profile="conservative",
        max_overlap_threshold_pct=30.0,
    )

    agent = RebalancingAgent()
    rec1 = agent.generate_recommendations(request)
    rec2 = agent.generate_recommendations(request)

    assert rec1 == rec2
