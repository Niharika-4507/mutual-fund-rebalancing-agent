"""Comprehensive unit tests for src/portfolio_analyzer.py."""

from __future__ import annotations

import pandas as pd
import pytest

from data.holdings_loader import load_holdings_data
from src.exceptions import AnalysisError, DataValidationError
from src.portfolio_analyzer import PortfolioAnalyzer, PortfolioOverlapReport


def _make_complete_non_simulated_df() -> pd.DataFrame:
    """Create a complete (100% per fund) non-simulated holdings DataFrame."""
    return pd.DataFrame(
        [
            {
                "fund_id": "FUND_1",
                "fund_name": "Fund One",
                "category": "Large Cap",
                "amc": "AMC X",
                "stock_symbol": "AAA",
                "company_name": "Alpha Ltd",
                "sector": "Tech",
                "weight_pct": 60.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_1",
                "fund_name": "Fund One",
                "category": "Large Cap",
                "amc": "AMC X",
                "stock_symbol": "BBB",
                "company_name": "Beta Ltd",
                "sector": "Finance",
                "weight_pct": 40.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_2",
                "fund_name": "Fund Two",
                "category": "Flexi Cap",
                "amc": "AMC Y",
                "stock_symbol": "AAA",
                "company_name": "Alpha Ltd",
                "sector": "Tech",
                "weight_pct": 30.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
            {
                "fund_id": "FUND_2",
                "fund_name": "Fund Two",
                "category": "Flexi Cap",
                "amc": "AMC Y",
                "stock_symbol": "CCC",
                "company_name": "Gamma Ltd",
                "sector": "Healthcare",
                "weight_pct": 70.0,
                "as_of_date": "2026-11-30",
                "data_source": "AMFI_DISCLOSURE",
            },
        ]
    )


def test_portfolio_overlap_report_preserves_five_field_compatibility() -> None:
    """Existing 5-field dataclass construction remains backwards compatible."""
    empty_df = pd.DataFrame()
    report = PortfolioOverlapReport(
        selected_fund_ids=["A", "B"],
        overlap_matrix=empty_df,
        common_holdings=empty_df,
        sector_exposure=empty_df,
        notes=["note"],
    )
    assert report.selected_fund_ids == ["A", "B"]
    assert report.notes == ["note"]
    assert report.fund_allocations.empty
    assert report.stock_exposure.empty


def test_compute_pairwise_overlap_simulated_dataset() -> None:
    """Pairwise overlap computes exact symmetric overlap matrix."""
    df = load_holdings_data()
    analyzer = PortfolioAnalyzer(df)

    matrix = analyzer.compute_pairwise_overlap(
        ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04", "SIM_LC_01"]
    )
    assert list(matrix.index) == ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"]
    assert list(matrix.columns) == ["SIM_LC_01", "SIM_FC_02", "SIM_MC_04"]
    assert pytest.approx(matrix.loc["SIM_LC_01", "SIM_FC_02"]) == 21.7
    assert pytest.approx(matrix.loc["SIM_FC_02", "SIM_LC_01"]) == 21.7
    assert pytest.approx(matrix.loc["SIM_LC_01", "SIM_MC_04"]) == 0.0


def test_analyze_portfolio_generates_complete_report() -> None:
    """analyze_portfolio populates overlap, stock, sector, allocations, and notes."""
    df = load_holdings_data()
    analyzer = PortfolioAnalyzer(df)

    report = analyzer.analyze_portfolio(
        fund_ids=["SIM_LC_01", "SIM_FC_02"],
        invested_amounts={"SIM_LC_01": 60_000, "SIM_FC_02": 40_000},
    )

    assert isinstance(report, PortfolioOverlapReport)
    assert report.selected_fund_ids == ["SIM_LC_01", "SIM_FC_02"]

    # Overlap matrix
    assert pytest.approx(report.overlap_matrix.loc["SIM_LC_01", "SIM_FC_02"]) == 21.7

    # Fund allocations
    allocs = report.fund_allocations.set_index("fund_id")
    assert pytest.approx(allocs.loc["SIM_LC_01", "allocation_pct"]) == 60.0
    assert pytest.approx(allocs.loc["SIM_FC_02", "allocation_pct"]) == 40.0

    # Common holdings distinguish fund-level weights vs portfolio exposure:
    # HDFCBANK = 0.6 * 9.50 + 0.4 * 8.10 = 5.70 + 3.24 = 8.94%
    assert list(report.common_holdings["stock_symbol"]) == [
        "HDFCBANK",
        "ICICIBANK",
        "INFY",
    ]
    hdfc = report.common_holdings.iloc[0]
    assert pytest.approx(hdfc["portfolio_exposure_pct"]) == 8.94
    assert hdfc["fund_holding_weights_pct"] == {
        "SIM_FC_02": 8.10,
        "SIM_LC_01": 9.50,
    }

    # Weighted stock exposure includes all stocks across both funds (9 unique)
    assert len(report.stock_exposure) == 9
    # Total tracked exposure = 0.6 * 44.0 + 0.4 * 36.5 = 26.4 + 14.6 = 41.0%
    assert pytest.approx(report.stock_exposure["portfolio_exposure_pct"].sum()) == 41.0

    # Sector exposure matches stock exposure total
    assert pytest.approx(report.sector_exposure["portfolio_exposure_pct"].sum()) == 41.0
    fin = report.sector_exposure[
        report.sector_exposure["sector"] == "Financial Services"
    ].iloc[0]
    # Financial Services: HDFCBANK (8.94) + ICICIBANK (0.6*8.20 + 0.4*7.40 = 7.88) = 16.82%
    assert pytest.approx(fin["portfolio_exposure_pct"]) == 16.82

    # Diagnostic notes flag both simulated data and incomplete holdings coverage
    joined_notes = " ".join(report.notes)
    assert "SIMULATED_DATA" in joined_notes
    assert "Incomplete holdings disclosure" in joined_notes
    assert "41.00%" in joined_notes


def test_analyze_portfolio_three_funds_and_deterministic_ordering() -> None:
    """Output ordering is identical regardless of input DataFrame row order."""
    df = load_holdings_data()
    shuffled_df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    report_a = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02", "SIM_ELSS_03"],
        {"SIM_LC_01": 50_000, "SIM_FC_02": 30_000, "SIM_ELSS_03": 20_000},
    )
    report_b = PortfolioAnalyzer(shuffled_df).analyze_portfolio(
        ["SIM_LC_01", "SIM_FC_02", "SIM_ELSS_03"],
        {"SIM_LC_01": 50_000, "SIM_FC_02": 30_000, "SIM_ELSS_03": 20_000},
    )

    pd.testing.assert_frame_equal(report_a.overlap_matrix, report_b.overlap_matrix)
    pd.testing.assert_frame_equal(report_a.common_holdings, report_b.common_holdings)
    pd.testing.assert_frame_equal(report_a.stock_exposure, report_b.stock_exposure)
    pd.testing.assert_frame_equal(report_a.sector_exposure, report_b.sector_exposure)
    pd.testing.assert_frame_equal(report_a.fund_allocations, report_b.fund_allocations)
    assert report_a.notes == report_b.notes


def test_analyze_portfolio_zero_overlap_adds_note() -> None:
    """Disjoint funds report zero overlap and include an explicit diagnostic note."""
    df = load_holdings_data()
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["SIM_LC_01", "SIM_MC_04"],
        {"SIM_LC_01": 50_000, "SIM_MC_04": 50_000},
    )
    assert report.common_holdings.empty
    assert pytest.approx(report.overlap_matrix.loc["SIM_LC_01", "SIM_MC_04"]) == 0.0
    assert any("No common stock holdings" in note for note in report.notes)


def test_analyze_portfolio_complete_non_simulated_omits_warnings() -> None:
    """Complete non-simulated holdings produce clean report without simulated/incomplete notes."""
    df = _make_complete_non_simulated_df()
    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["FUND_1", "FUND_2"], {"FUND_1": 50_000, "FUND_2": 50_000}
    )
    assert report.notes == []
    assert pytest.approx(report.stock_exposure["portfolio_exposure_pct"].sum()) == 100.0


def test_analyze_portfolio_flags_differing_as_of_dates() -> None:
    """Differing reporting dates across selected funds produce a diagnostic note."""
    df = _make_complete_non_simulated_df()
    df.loc[df["fund_id"] == "FUND_2", "as_of_date"] = "2026-10-31"

    report = PortfolioAnalyzer(df).analyze_portfolio(
        ["FUND_1", "FUND_2"], {"FUND_1": 50_000, "FUND_2": 50_000}
    )
    assert any("differing reporting dates" in note for note in report.notes)


def test_analyzer_validation_errors() -> None:
    """Validate empty/invalid data, unknown funds, insufficient funds, and amounts."""
    with pytest.raises(AnalysisError):
        PortfolioAnalyzer(pd.DataFrame())

    with pytest.raises(DataValidationError):
        PortfolioAnalyzer(pd.DataFrame({"fund_id": ["A"]}))

    df = load_holdings_data()
    analyzer = PortfolioAnalyzer(df)

    # Insufficient funds
    with pytest.raises(AnalysisError):
        analyzer.compute_pairwise_overlap([])
    with pytest.raises(AnalysisError):
        analyzer.compute_pairwise_overlap(["SIM_LC_01"])
    with pytest.raises(AnalysisError):
        analyzer.analyze_portfolio(["SIM_LC_01"], {"SIM_LC_01": 10_000})

    # Unknown funds
    with pytest.raises(AnalysisError, match="Unknown fund ID"):
        analyzer.compute_pairwise_overlap(["SIM_LC_01", "UNKNOWN_FUND"])
    with pytest.raises(AnalysisError, match="Unknown fund ID"):
        analyzer.analyze_portfolio(
            ["SIM_LC_01", "UNKNOWN_FUND"],
            {"SIM_LC_01": 10_000, "UNKNOWN_FUND": 10_000},
        )

    # Blank fund ID
    with pytest.raises(AnalysisError, match="non-empty string"):
        analyzer.compute_pairwise_overlap(["SIM_LC_01", "   "])

    # Mismatched or invalid invested amounts
    with pytest.raises(AnalysisError, match="Missing invested amount"):
        analyzer.analyze_portfolio(
            ["SIM_LC_01", "SIM_FC_02"],
            {"SIM_LC_01": 10_000},
        )
    with pytest.raises(AnalysisError, match="unselected fund"):
        analyzer.analyze_portfolio(
            ["SIM_LC_01", "SIM_FC_02"],
            {"SIM_LC_01": 10_000, "SIM_FC_02": 10_000, "SIM_MC_04": 5_000},
        )
    with pytest.raises(AnalysisError):
        analyzer.analyze_portfolio(
            ["SIM_LC_01", "SIM_FC_02"],
            {"SIM_LC_01": -100, "SIM_FC_02": 10_000},
        )
