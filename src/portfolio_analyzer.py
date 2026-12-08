"""Portfolio overlap and exposure analysis module.

Coordinates deterministic mutual fund portfolio overlap diagnostics by reusing
the pure Pandas calculations in ``src.financial_calculations`` without duplicating
financial formulas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import pandas as pd

from data.holdings_loader import validate_holdings_dataframe
from src.exceptions import AnalysisError, PortfolioCalculationError
from src.financial_calculations import (
    calculate_pairwise_fund_overlap,
    calculate_portfolio_allocations,
    calculate_sector_exposure,
    calculate_weighted_stock_exposure,
    identify_overlapping_stocks,
)


@dataclass(frozen=True)
class PortfolioOverlapReport:
    """Structured container for portfolio overlap analysis results.

    Attributes:
        selected_fund_ids: Ordered list of fund IDs included in the analysis.
        overlap_matrix: Pairwise percentage overlap DataFrame (fund x fund).
        common_holdings: DataFrame of stocks held across two or more selected funds,
            preserving fund-level weights alongside combined portfolio exposure.
        sector_exposure: DataFrame summarizing aggregated sector portfolio exposure.
        notes: Diagnostic messages and data-completeness caveats for the report.
        fund_allocations: DataFrame of invested amounts and portfolio allocation %.
        stock_exposure: DataFrame of weighted portfolio exposure across all held stocks.
    """

    selected_fund_ids: list[str]
    overlap_matrix: pd.DataFrame
    common_holdings: pd.DataFrame
    sector_exposure: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    fund_allocations: pd.DataFrame = field(default_factory=pd.DataFrame)
    stock_exposure: pd.DataFrame = field(default_factory=pd.DataFrame)


class PortfolioAnalyzer:
    """Analyzes mutual fund overlap and underlying stock/sector exposure."""

    def __init__(self, holdings_df: pd.DataFrame) -> None:
        """Initialize the analyzer with a validated holdings DataFrame.

        Args:
            holdings_df: DataFrame produced by ``data.holdings_loader.load_holdings_data``.

        Raises:
            AnalysisError: If ``holdings_df`` is empty.
            DataValidationError: If ``holdings_df`` fails schema validation.
        """
        if holdings_df.empty:
            raise AnalysisError("Cannot initialize PortfolioAnalyzer with empty data.")
        validate_holdings_dataframe(holdings_df)
        self._holdings_df = holdings_df.copy()

    @property
    def holdings_df(self) -> pd.DataFrame:
        """Return a copy of the underlying holdings DataFrame."""
        return self._holdings_df.copy()

    def _validate_selected_funds(self, fund_ids: Sequence[str]) -> list[str]:
        """Validate and deduplicate selected fund IDs while preserving order."""
        if not fund_ids:
            raise AnalysisError(
                "At least two distinct funds are required for portfolio analysis."
            )

        selected_funds: list[str] = []
        seen: set[str] = set()
        for raw_id in fund_ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise AnalysisError("Fund ID must be a non-empty string.")
            if raw_id not in seen:
                seen.add(raw_id)
                selected_funds.append(raw_id)

        if len(selected_funds) < 2:
            raise AnalysisError(
                "At least two distinct funds are required to compute pairwise overlap."
            )

        available_funds = set(self._holdings_df["fund_id"].astype(str).unique())
        unknown_funds = [fid for fid in selected_funds if fid not in available_funds]
        if unknown_funds:
            raise AnalysisError(
                f"Unknown fund ID(s): {', '.join(sorted(unknown_funds))}"
            )

        return selected_funds

    def _build_diagnostic_notes(
        self,
        selected_funds: Sequence[str],
        common_holdings: pd.DataFrame,
        stock_exposure: pd.DataFrame,
    ) -> list[str]:
        """Generate deterministic diagnostic notes about data source and coverage."""
        notes: list[str] = []
        selected_df = self._holdings_df[
            self._holdings_df["fund_id"].isin(selected_funds)
        ]

        data_sources = sorted(
            selected_df["data_source"].dropna().astype(str).unique().tolist()
        )
        if any("SIMULATED" in src.upper() for src in data_sources):
            notes.append(
                "Holdings data is marked as simulated (SIMULATED_DATA) and should be "
                "used strictly for prototyping/education, not real investment decisions."
            )

        as_of_dates = sorted(
            selected_df["as_of_date"].dropna().astype(str).unique().tolist()
        )
        if len(as_of_dates) > 1:
            notes.append(
                "Selected funds have differing reporting dates "
                f"({', '.join(as_of_dates)})."
            )

        fund_totals = (
            selected_df.groupby("fund_id")["weight_pct"].sum().to_dict()
        )
        incomplete_parts: list[str] = []
        overweight_parts: list[str] = []
        for fid in selected_funds:
            disclosed_pct = float(fund_totals.get(fid, 0.0))
            if disclosed_pct < 100.0 - 1e-6:
                incomplete_parts.append(f"{fid}: {disclosed_pct:.2f}%")
            elif disclosed_pct > 100.0 + 1e-6:
                overweight_parts.append(f"{fid}: {disclosed_pct:.2f}%")

        if incomplete_parts:
            covered_portfolio_pct = float(
                stock_exposure["portfolio_exposure_pct"].sum()
            )
            notes.append(
                "Incomplete holdings disclosure detected ("
                + ", ".join(incomplete_parts)
                + "). Undisclosed holdings are excluded rather than assumed to have "
                f"zero overlap or exposure (tracked portfolio coverage: "
                f"{covered_portfolio_pct:.2f}%)."
            )

        if overweight_parts:
            notes.append(
                "Disclosed holdings exceed 100.00% for: "
                + ", ".join(overweight_parts)
                + "."
            )

        if common_holdings.empty:
            notes.append(
                "No common stock holdings were found among the selected funds "
                "within the disclosed dataset."
            )

        return notes

    def compute_pairwise_overlap(self, fund_ids: Sequence[str]) -> pd.DataFrame:
        """Compute pairwise holdings overlap matrix between selected funds.

        Args:
            fund_ids: Two or more fund IDs to compare.

        Returns:
            Square Pandas DataFrame representing pairwise overlap percentages.

        Raises:
            AnalysisError: If fewer than two unique fund IDs are provided,
                any fund ID is unknown, or calculation fails.
        """
        selected_funds = self._validate_selected_funds(fund_ids)
        try:
            return calculate_pairwise_fund_overlap(
                self._holdings_df, fund_ids=selected_funds
            )
        except PortfolioCalculationError as exc:
            raise AnalysisError(str(exc)) from exc

    def analyze_portfolio(
        self,
        fund_ids: Sequence[str],
        invested_amounts: Mapping[str, float],
    ) -> PortfolioOverlapReport:
        """Run end-to-end overlap, stock, and sector exposure analysis.

        Args:
            fund_ids: Sequence of two or more distinct ``fund_id`` values.
            invested_amounts: Mapping of each selected ``fund_id`` to its positive
                invested amount.

        Returns:
            A populated ``PortfolioOverlapReport`` instance with deterministic
            ordering across all tables and diagnostic notes.

        Raises:
            AnalysisError: If fund IDs are insufficient/unknown, investment amounts
                do not match ``fund_ids`` or are invalid, or analysis fails.
        """
        selected_funds = self._validate_selected_funds(fund_ids)

        if not invested_amounts:
            raise AnalysisError(
                "Invested amounts mapping is required to analyze portfolio exposure."
            )

        missing_amounts = [fid for fid in selected_funds if fid not in invested_amounts]
        if missing_amounts:
            raise AnalysisError(
                "Missing invested amount(s) for selected fund(s): "
                + ", ".join(sorted(missing_amounts))
            )

        extra_amounts = [
            fid for fid in invested_amounts if fid not in set(selected_funds)
        ]
        if extra_amounts:
            raise AnalysisError(
                "Invested amounts provided for unselected fund(s): "
                + ", ".join(sorted(extra_amounts))
            )

        ordered_amounts = {fid: invested_amounts[fid] for fid in selected_funds}

        try:
            overlap_matrix = calculate_pairwise_fund_overlap(
                self._holdings_df, fund_ids=selected_funds
            )
            fund_allocations = calculate_portfolio_allocations(
                ordered_amounts, holdings_df=self._holdings_df
            )
            stock_exposure = calculate_weighted_stock_exposure(
                self._holdings_df, ordered_amounts
            )
            common_holdings = identify_overlapping_stocks(
                self._holdings_df, ordered_amounts, min_funds=2
            )
            sector_exposure = calculate_sector_exposure(
                self._holdings_df, ordered_amounts
            )
        except PortfolioCalculationError as exc:
            raise AnalysisError(str(exc)) from exc

        notes = self._build_diagnostic_notes(
            selected_funds=selected_funds,
            common_holdings=common_holdings,
            stock_exposure=stock_exposure,
        )

        return PortfolioOverlapReport(
            selected_fund_ids=selected_funds,
            overlap_matrix=overlap_matrix,
            common_holdings=common_holdings,
            sector_exposure=sector_exposure,
            notes=notes,
            fund_allocations=fund_allocations,
            stock_exposure=stock_exposure,
        )
