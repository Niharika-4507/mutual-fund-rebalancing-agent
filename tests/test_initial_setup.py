"""Initial unit tests verifying project structure, data loading, and error handling."""

from __future__ import annotations

import pandas as pd
import pytest

from data.holdings_loader import (
    list_available_funds,
    load_holdings_data,
    validate_holdings_dataframe,
)
from src.agent.rebalancing_agent import RebalancingAgent, RebalancingRequest
from src.exceptions import (
    AgentExecutionError,
    AnalysisError,
    DataValidationError,
    HoldingsDataNotFoundError,
    PortfolioCalculationError,
)
from src.financial_calculations import normalize_fund_allocations
from src.portfolio_analyzer import PortfolioAnalyzer


def test_load_simulated_holdings_data_succeeds() -> None:
    """Bundled simulated Indian mutual fund dataset loads and passes validation."""
    df = load_holdings_data()
    assert not df.empty
    assert (df["data_source"] == "SIMULATED_DATA").all()

    funds = list_available_funds(df)
    assert len(funds) >= 4


def test_load_missing_holdings_file_raises() -> None:
    """Missing dataset path raises HoldingsDataNotFoundError."""
    with pytest.raises(HoldingsDataNotFoundError):
        load_holdings_data("data/does_not_exist.csv")


def test_validate_empty_dataframe_raises() -> None:
    """Empty DataFrame fails schema validation."""
    with pytest.raises(DataValidationError):
        validate_holdings_dataframe(pd.DataFrame())


def test_normalize_fund_allocations() -> None:
    """Valid allocations normalize cleanly to 1.0 and invalid ones raise."""
    normalized = normalize_fund_allocations({"SIM_LC_01": 60, "SIM_MC_04": 40})
    assert pytest.approx(sum(normalized.values())) == 1.0
    assert pytest.approx(normalized["SIM_LC_01"]) == 0.6

    with pytest.raises(PortfolioCalculationError):
        normalize_fund_allocations({})

    with pytest.raises(PortfolioCalculationError):
        normalize_fund_allocations({"SIM_LC_01": -10, "SIM_MC_04": 110})


def test_analyzer_requires_two_distinct_funds() -> None:
    """PortfolioAnalyzer rejects fewer than two unique funds for overlap."""
    df = load_holdings_data()
    analyzer = PortfolioAnalyzer(df)
    with pytest.raises(AnalysisError):
        analyzer.compute_pairwise_overlap(["SIM_LC_01"])


def test_rebalancing_agent_validates_request() -> None:
    """RebalancingAgent validates empty allocations and unsupported risk profiles."""
    agent = RebalancingAgent()
    with pytest.raises(AgentExecutionError):
        agent.validate_request(RebalancingRequest(current_allocations={}))

    with pytest.raises(AgentExecutionError):
        agent.validate_request(
            RebalancingRequest(
                current_allocations={"SIM_LC_01": 100},
                risk_profile="unknown",
            )
        )
