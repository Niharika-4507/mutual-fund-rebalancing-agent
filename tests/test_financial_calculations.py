"""Unit tests for src/financial_calculations.py covering normal and edge cases."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from data.holdings_loader import load_holdings_data
from src.exceptions import DataValidationError, PortfolioCalculationError
from src.financial_calculations import (
    calculate_concentration_hhi,
    calculate_effective_stock_weights,
    calculate_fund_stock_contributions,
    calculate_pairwise_fund_overlap,
    calculate_portfolio_allocations,
    calculate_sector_exposure,
    calculate_weighted_stock_exposure,
    get_top_overlapping_stocks,
    identify_overlapping_stocks,
    normalize_fund_allocations,
)


def _make_holdings_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a valid holdings DataFrame from minimal stock-level dictionaries."""
    defaults = {
        "category": "Equity",
        "amc": "Simulated AMC",
        "as_of_date": "2026-11-30",
        "data_source": "SIMULATED_DATA",
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


# ---------------------------------------------------------------------------
# Normal cases using the bundled simulated Indian mutual fund dataset
# ---------------------------------------------------------------------------


def test_calculate_portfolio_allocations_from_amounts() -> None:
    """Allocation percentages and weights are computed accurately from amounts."""
    holdings_df = load_holdings_data()
    alloc_df = calculate_portfolio_allocations(
        {"SIM_LC_01": 60_000, "SIM_FC_02": 40_000},
        holdings_df=holdings_df,
    )

    assert list(alloc_df["fund_id"]) == ["SIM_LC_01", "SIM_FC_02"]
    assert pytest.approx(alloc_df["allocation_weight"].sum()) == 1.0
    assert pytest.approx(alloc_df["allocation_pct"].sum()) == 100.0
    assert pytest.approx(alloc_df.loc[0, "allocation_pct"]) == 60.0
    assert pytest.approx(alloc_df.loc[1, "allocation_pct"]) == 40.0
    assert alloc_df.loc[0, "fund_name"] == "Simulated Bluechip Large Cap Fund"


def test_weighted_stock_exposure_preserves_fund_vs_portfolio_weights() -> None:
    """Fund-level weights remain distinct from weighted portfolio exposure."""
    holdings_df = load_holdings_data()
    amounts = {"SIM_LC_01": 50_000, "SIM_FC_02": 50_000}

    contributions = calculate_fund_stock_contributions(holdings_df, amounts)
    hdfc_rows = contributions[contributions["stock_symbol"] == "HDFCBANK"].set_index(
        "fund_id"
    )
    assert pytest.approx(hdfc_rows.loc["SIM_LC_01", "fund_holding_weight_pct"]) == 9.50
    assert pytest.approx(hdfc_rows.loc["SIM_FC_02", "fund_holding_weight_pct"]) == 8.10
    assert pytest.approx(hdfc_rows.loc["SIM_LC_01", "portfolio_exposure_pct"]) == 4.75
    assert pytest.approx(hdfc_rows.loc["SIM_FC_02", "portfolio_exposure_pct"]) == 4.05

    exposures = calculate_weighted_stock_exposure(holdings_df, amounts)
    hdfc_summary = exposures[exposures["stock_symbol"] == "HDFCBANK"].iloc[0]
    # Combined exposure: 0.5 * 9.50 + 0.5 * 8.10 = 8.80%
    assert pytest.approx(hdfc_summary["portfolio_exposure_pct"]) == 8.80
    assert hdfc_summary["fund_count"] == 2
    assert hdfc_summary["holding_funds"] == ["SIM_FC_02", "SIM_LC_01"]
    assert hdfc_summary["fund_holding_weights_pct"] == {
        "SIM_FC_02": 8.10,
        "SIM_LC_01": 9.50,
    }


def test_calculate_effective_stock_weights_matches_weighted_exposure() -> None:
    """calculate_effective_stock_weights produces the same exposures."""
    holdings_df = load_holdings_data()
    via_amounts = calculate_weighted_stock_exposure(
        holdings_df, {"SIM_LC_01": 3, "SIM_ELSS_03": 1}
    )
    via_weights = calculate_effective_stock_weights(
        holdings_df, {"SIM_LC_01": 0.75, "SIM_ELSS_03": 0.25}
    )
    pd.testing.assert_frame_equal(via_amounts, via_weights)


def test_identify_overlapping_stocks_across_multiple_funds() -> None:
    """Only stocks held by >= 2 selected funds are returned."""
    holdings_df = load_holdings_data()
    amounts = {"SIM_LC_01": 50_000, "SIM_FC_02": 50_000}

    overlapping = identify_overlapping_stocks(holdings_df, amounts)
    # Common between SIM_LC_01 and SIM_FC_02: HDFCBANK, ICICIBANK, INFY
    assert set(overlapping["stock_symbol"]) == {"HDFCBANK", "ICICIBANK", "INFY"}
    assert (overlapping["fund_count"] == 2).all()

    # Ordered by combined portfolio exposure descending:
    # HDFCBANK (8.80%), ICICIBANK (7.80%), INFY (6.50%)
    assert list(overlapping["stock_symbol"]) == ["HDFCBANK", "ICICIBANK", "INFY"]


def test_pairwise_fund_overlap_sum_of_min_weights() -> None:
    """Pairwise overlap equals sum of min(weight_A, weight_B) on common stocks."""
    holdings_df = load_holdings_data()
    matrix = calculate_pairwise_fund_overlap(
        holdings_df,
        fund_ids=["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"],
    )

    assert list(matrix.index) == ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"]
    assert list(matrix.columns) == ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"]

    # SIM_LC_01 vs SIM_FC_02:
    # HDFCBANK min(9.5, 8.1) + ICICIBANK min(8.2, 7.4) + INFY min(6.8, 6.2) = 21.7
    assert pytest.approx(matrix.loc["SIM_LC_01", "SIM_FC_02"]) == 21.7
    assert pytest.approx(matrix.loc["SIM_FC_02", "SIM_LC_01"]) == 21.7

    # SIM_MC_04 shares no stocks with SIM_LC_01 or SIM_FC_02 -> 0.0 overlap
    assert pytest.approx(matrix.loc["SIM_LC_01", "SIM_MC_04"]) == 0.0
    assert pytest.approx(matrix.loc["SIM_FC_02", "SIM_MC_04"]) == 0.0


def test_calculate_sector_exposure() -> None:
    """Sector exposure aggregates weighted stock exposures accurately."""
    holdings_df = load_holdings_data()
    amounts = {"SIM_LC_01": 50_000, "SIM_FC_02": 50_000}

    sector_df = calculate_sector_exposure(holdings_df, amounts)
    stock_df = calculate_weighted_stock_exposure(holdings_df, amounts)

    assert pytest.approx(sector_df["portfolio_exposure_pct"].sum()) == (
        stock_df["portfolio_exposure_pct"].sum()
    )

    # Financial Services = HDFCBANK (8.80%) + ICICIBANK (7.80%) = 16.60%
    fin = sector_df[sector_df["sector"] == "Financial Services"].iloc[0]
    assert pytest.approx(fin["portfolio_exposure_pct"]) == 16.60
    assert fin["stock_count"] == 2
    assert sector_df.iloc[0]["sector"] == "Financial Services"


def test_get_top_overlapping_stocks_caps_at_ten_and_orders() -> None:
    """Top overlapping stocks returns at most 10 rows sorted by exposure."""
    rows = []
    for idx in range(1, 13):
        symbol = f"STK{idx:02d}"
        weight_a = float(idx)
        weight_b = float(idx) * 0.5
        rows.append(
            {
                "fund_id": "FUND_A",
                "fund_name": "Fund A",
                "stock_symbol": symbol,
                "company_name": f"Company {idx}",
                "sector": "Sector A",
                "weight_pct": weight_a,
            }
        )
        rows.append(
            {
                "fund_id": "FUND_B",
                "fund_name": "Fund B",
                "stock_symbol": symbol,
                "company_name": f"Company {idx}",
                "sector": "Sector A",
                "weight_pct": weight_b,
            }
        )
    # Add a non-overlapping stock with huge weight to verify it is excluded
    rows.append(
        {
            "fund_id": "FUND_A",
            "fund_name": "Fund A",
            "stock_symbol": "SOLO",
            "company_name": "Solo Corp",
            "sector": "Sector B",
            "weight_pct": 50.0,
        }
    )

    custom_df = _make_holdings_df(rows)
    top10 = get_top_overlapping_stocks(custom_df, {"FUND_A": 100, "FUND_B": 100})

    assert len(top10) == 10
    assert "SOLO" not in set(top10["stock_symbol"])
    assert top10.iloc[0]["stock_symbol"] == "STK12"
    assert top10.iloc[-1]["stock_symbol"] == "STK03"
    assert top10["portfolio_exposure_pct"].is_monotonic_decreasing


def test_calculate_concentration_hhi() -> None:
    """HHI equals 1.0 for a single holding and 1/N for N equal holdings."""
    assert pytest.approx(calculate_concentration_hhi(pd.Series([100.0]))) == 1.0
    assert pytest.approx(calculate_concentration_hhi(pd.Series([25.0, 25.0, 25.0, 25.0]))) == 0.25


# ---------------------------------------------------------------------------
# Edge cases & validation errors
# ---------------------------------------------------------------------------


def test_single_fund_has_no_overlapping_stocks() -> None:
    """Selecting a single fund yields zero overlapping stocks cleanly."""
    holdings_df = load_holdings_data()
    overlapping = identify_overlapping_stocks(holdings_df, {"SIM_LC_01": 10_000})
    assert overlapping.empty
    assert "portfolio_exposure_pct" in overlapping.columns


def test_zero_overlap_funds_return_empty_overlap_table() -> None:
    """Selecting disjoint funds returns an empty overlap table."""
    holdings_df = load_holdings_data()
    top = get_top_overlapping_stocks(
        holdings_df, {"SIM_LC_01": 50_000, "SIM_MC_04": 50_000}
    )
    assert top.empty


@pytest.mark.parametrize(
    "bad_amounts",
    [
        {},
        {"SIM_LC_01": 0},
        {"SIM_LC_01": -500},
        {"SIM_LC_01": math.nan},
        {"SIM_LC_01": math.inf},
        {"SIM_LC_01": True},
        {"SIM_LC_01": "1000"},
        {"": 1000},
    ],
)
def test_invalid_investment_amounts_raise(bad_amounts: dict[str, object]) -> None:
    """Invalid, empty, non-positive, boolean, or non-finite amounts raise."""
    holdings_df = load_holdings_data()
    with pytest.raises(PortfolioCalculationError):
        calculate_portfolio_allocations(bad_amounts, holdings_df=holdings_df)  # type: ignore[arg-type]


def test_missing_fund_raises_calculation_error() -> None:
    """Unknown fund_id raises PortfolioCalculationError."""
    holdings_df = load_holdings_data()
    with pytest.raises(PortfolioCalculationError, match="not found"):
        calculate_weighted_stock_exposure(
            holdings_df, {"SIM_LC_01": 50_000, "NON_EXISTENT_FUND": 50_000}
        )

    with pytest.raises(PortfolioCalculationError, match="not found"):
        calculate_pairwise_fund_overlap(
            holdings_df, fund_ids=["SIM_LC_01", "NON_EXISTENT_FUND"]
        )


def test_missing_or_blank_holdings_fields_raise() -> None:
    """Blank stock_symbol/sector or duplicate fund-stock rows are rejected."""
    holdings_df = load_holdings_data()

    blank_symbol_df = holdings_df.copy()
    blank_symbol_df.loc[0, "stock_symbol"] = "   "
    with pytest.raises(PortfolioCalculationError, match="stock_symbol"):
        calculate_weighted_stock_exposure(blank_symbol_df, {"SIM_LC_01": 10_000})

    dup_df = pd.concat([holdings_df, holdings_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(PortfolioCalculationError, match="Duplicate"):
        calculate_weighted_stock_exposure(dup_df, {"SIM_LC_01": 10_000})


def test_empty_holdings_dataframe_raises_data_validation_error() -> None:
    """Empty holdings DataFrame propagates DataValidationError from holdings_loader."""
    with pytest.raises(DataValidationError):
        calculate_weighted_stock_exposure(pd.DataFrame(), {"SIM_LC_01": 10_000})


def test_pairwise_overlap_requires_at_least_two_distinct_funds() -> None:
    """Pairwise overlap rejects fewer than two distinct fund IDs."""
    holdings_df = load_holdings_data()
    with pytest.raises(PortfolioCalculationError):
        calculate_pairwise_fund_overlap(holdings_df, fund_ids=["SIM_LC_01", "SIM_LC_01"])


def test_invalid_top_n_min_funds_and_hhi_inputs_raise() -> None:
    """Invalid parameter bounds and invalid HHI series raise PortfolioCalculationError."""
    holdings_df = load_holdings_data()
    with pytest.raises(PortfolioCalculationError):
        identify_overlapping_stocks(holdings_df, {"SIM_LC_01": 100}, min_funds=1)
    with pytest.raises(PortfolioCalculationError):
        get_top_overlapping_stocks(holdings_df, {"SIM_LC_01": 100}, top_n=0)
    with pytest.raises(PortfolioCalculationError):
        calculate_concentration_hhi(pd.Series(dtype=float))
    with pytest.raises(PortfolioCalculationError):
        calculate_concentration_hhi(pd.Series([10.0, -5.0]))
    with pytest.raises(PortfolioCalculationError):
        normalize_fund_allocations({"SIM_LC_01": math.nan})
