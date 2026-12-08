"""Financial calculations module.

Contains pure, stateless, deterministic financial math and Pandas-based
portfolio exposure and overlap calculations. All functions validate inputs
strictly and preserve the distinction between:

- **Fund-level holding weight (%)**: Weight of a stock inside a single mutual fund.
- **Portfolio allocation weight / (%)**: Share of the investor's total capital
  invested in a given mutual fund.
- **Portfolio exposure (%)**: Look-through weight of a stock or sector across the
  investor's entire portfolio (allocation weight * fund-level holding weight).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import pandas as pd

from data.holdings_loader import validate_holdings_dataframe
from src.exceptions import PortfolioCalculationError

_REQUIRED_TEXT_COLUMNS = ("fund_id", "fund_name", "stock_symbol", "company_name", "sector")

_STOCK_EXPOSURE_COLUMNS = [
    "stock_symbol",
    "company_name",
    "sector",
    "portfolio_exposure_pct",
    "fund_count",
    "holding_funds",
    "fund_holding_weights_pct",
]

_SECTOR_EXPOSURE_COLUMNS = [
    "sector",
    "portfolio_exposure_pct",
    "stock_count",
]


def _validate_numeric_value(value: object, label: str) -> float:
    """Validate that a value is a finite real number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PortfolioCalculationError(
            f"{label} must be a numeric value, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise PortfolioCalculationError(f"{label} must be finite, got {value}.")
    return numeric


def _validate_positive_amounts(
    invested_amounts: Mapping[str, float],
) -> dict[str, float]:
    """Validate non-empty fund-to-amount mapping with strictly positive amounts."""
    if not invested_amounts:
        raise PortfolioCalculationError("Invested amounts mapping cannot be empty.")

    validated: dict[str, float] = {}
    for fund_id, raw_amount in invested_amounts.items():
        if not isinstance(fund_id, str) or not fund_id.strip():
            raise PortfolioCalculationError("Fund ID must be a non-empty string.")
        amount = _validate_numeric_value(
            raw_amount, f"Investment amount for fund '{fund_id}'"
        )
        if amount <= 0:
            raise PortfolioCalculationError(
                f"Investment amount for fund '{fund_id}' must be greater than zero "
                f"(got {raw_amount})."
            )
        validated[fund_id] = amount
    return validated


def _validate_and_filter_holdings(
    holdings_df: pd.DataFrame,
    fund_ids: Sequence[str],
) -> pd.DataFrame:
    """Validate holdings DataFrame and verify every requested fund has holdings."""
    validate_holdings_dataframe(holdings_df)

    available_funds = set(holdings_df["fund_id"].dropna().astype(str).unique())
    missing_funds = [fid for fid in fund_ids if fid not in available_funds]
    if missing_funds:
        missing_str = ", ".join(sorted(set(missing_funds)))
        raise PortfolioCalculationError(
            f"Requested fund(s) not found in holdings dataset: {missing_str}"
        )

    filtered = holdings_df[holdings_df["fund_id"].isin(fund_ids)].copy()
    if filtered.empty:
        raise PortfolioCalculationError(
            "No holdings records found for the selected funds."
        )

    for col in _REQUIRED_TEXT_COLUMNS:
        series = filtered[col]
        if series.isna().any() or (series.astype(str).str.strip() == "").any():
            raise PortfolioCalculationError(
                f"Holdings dataset has missing or blank values in '{col}' for selected funds."
            )

    if filtered.duplicated(subset=["fund_id", "stock_symbol"]).any():
        raise PortfolioCalculationError(
            "Duplicate (fund_id, stock_symbol) holdings detected for selected funds."
        )

    return filtered


def normalize_fund_allocations(
    fund_allocations: Mapping[str, float],
) -> dict[str, float]:
    """Validate and normalize user-entered mutual fund allocations to sum to 1.0.

    Args:
        fund_allocations: Mapping of ``fund_id`` to allocation weight or amount
            (e.g., percentages like ``{"SIM_LC_01": 60, "SIM_MC_04": 40}``).

    Returns:
        Dictionary mapping each ``fund_id`` to its normalized fraction in ``[0, 1]``.

    Raises:
        PortfolioCalculationError: If allocations are empty, non-numeric, negative,
            non-finite, or sum to zero.
    """
    if not fund_allocations:
        raise PortfolioCalculationError("Fund allocations cannot be empty.")

    cleaned: dict[str, float] = {}
    for fund_id, raw_value in fund_allocations.items():
        if not isinstance(fund_id, str) or not fund_id.strip():
            raise PortfolioCalculationError("Fund ID must be a non-empty string.")
        value = _validate_numeric_value(raw_value, f"Allocation for fund '{fund_id}'")
        if value < 0:
            raise PortfolioCalculationError(
                f"Allocation for fund '{fund_id}' cannot be negative ({raw_value})."
            )
        cleaned[fund_id] = value

    total = float(sum(cleaned.values()))
    if total <= 0:
        raise PortfolioCalculationError(
            "Total portfolio allocation must be greater than zero."
        )

    return {fund_id: value / total for fund_id, value in cleaned.items()}


def calculate_portfolio_allocations(
    invested_amounts: Mapping[str, float],
    holdings_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Calculate portfolio allocation weights and percentages from invested amounts.

    Args:
        invested_amounts: Mapping of ``fund_id`` to invested monetary amount (> 0).
        holdings_df: Optional holdings DataFrame. When provided, verifies that all
            funds exist in the dataset and includes ``fund_name``.

    Returns:
        DataFrame with columns ``fund_id``, (``fund_name`` if ``holdings_df`` is
        given), ``invested_amount``, ``allocation_weight`` (0-1), and
        ``allocation_pct`` (0-100), sorted by ``allocation_pct`` descending and
        ``fund_id`` ascending.

    Raises:
        PortfolioCalculationError: If amounts are invalid or any fund is missing
            from ``holdings_df``.
        DataValidationError: If ``holdings_df`` fails schema validation.
    """
    validated_amounts = _validate_positive_amounts(invested_amounts)
    total_invested = float(sum(validated_amounts.values()))

    alloc_df = pd.DataFrame(
        [
            {
                "fund_id": fund_id,
                "invested_amount": amount,
                "allocation_weight": amount / total_invested,
                "allocation_pct": (amount / total_invested) * 100.0,
            }
            for fund_id, amount in validated_amounts.items()
        ]
    )

    if holdings_df is not None:
        filtered = _validate_and_filter_holdings(
            holdings_df, list(validated_amounts.keys())
        )
        fund_names = filtered[["fund_id", "fund_name"]].drop_duplicates(
            subset=["fund_id"]
        )
        alloc_df = alloc_df.merge(fund_names, on="fund_id", how="left")
        alloc_df = alloc_df[
            [
                "fund_id",
                "fund_name",
                "invested_amount",
                "allocation_weight",
                "allocation_pct",
            ]
        ]

    return alloc_df.sort_values(
        by=["allocation_pct", "fund_id"], ascending=[False, True]
    ).reset_index(drop=True)


def calculate_fund_stock_contributions(
    holdings_df: pd.DataFrame,
    invested_amounts: Mapping[str, float],
) -> pd.DataFrame:
    """Compute each fund's stock contribution while preserving fund-level weights.

    Args:
        holdings_df: Validated holdings DataFrame.
        invested_amounts: Mapping of ``fund_id`` to invested amount (> 0).

    Returns:
        DataFrame at ``(fund_id, stock_symbol)`` granularity with columns:
        ``fund_id``, ``fund_name``, ``stock_symbol``, ``company_name``, ``sector``,
        ``fund_holding_weight_pct`` (weight inside the fund),
        ``fund_allocation_weight`` (share of total portfolio),
        ``fund_allocation_pct``, and ``portfolio_exposure_pct``
        (``fund_allocation_weight * fund_holding_weight_pct``).
    """
    alloc_df = calculate_portfolio_allocations(invested_amounts, holdings_df=holdings_df)
    filtered = _validate_and_filter_holdings(
        holdings_df, alloc_df["fund_id"].tolist()
    )

    merged = filtered.merge(
        alloc_df[["fund_id", "allocation_weight", "allocation_pct"]],
        on="fund_id",
        how="inner",
    )
    merged["fund_holding_weight_pct"] = merged["weight_pct"].astype(float)
    merged["fund_allocation_weight"] = merged["allocation_weight"].astype(float)
    merged["fund_allocation_pct"] = merged["allocation_pct"].astype(float)
    merged["portfolio_exposure_pct"] = (
        merged["fund_allocation_weight"] * merged["fund_holding_weight_pct"]
    )

    columns = [
        "fund_id",
        "fund_name",
        "stock_symbol",
        "company_name",
        "sector",
        "fund_holding_weight_pct",
        "fund_allocation_weight",
        "fund_allocation_pct",
        "portfolio_exposure_pct",
    ]
    return (
        merged[columns]
        .sort_values(
            by=["portfolio_exposure_pct", "fund_id", "stock_symbol"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )


def _aggregate_stock_exposures(contributions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fund-stock contributions to stock-level portfolio exposure."""
    if contributions_df.empty:
        return pd.DataFrame(columns=_STOCK_EXPOSURE_COLUMNS)

    grouped_rows: list[dict[str, object]] = []
    for stock_symbol, group in contributions_df.groupby("stock_symbol", sort=True):
        ordered_group = group.sort_values("fund_id")
        fund_weights = {
            str(row["fund_id"]): float(row["fund_holding_weight_pct"])
            for _, row in ordered_group.iterrows()
        }
        grouped_rows.append(
            {
                "stock_symbol": str(stock_symbol),
                "company_name": str(ordered_group["company_name"].iloc[0]),
                "sector": str(ordered_group["sector"].iloc[0]),
                "portfolio_exposure_pct": float(
                    ordered_group["portfolio_exposure_pct"].sum()
                ),
                "fund_count": int(ordered_group["fund_id"].nunique()),
                "holding_funds": list(fund_weights.keys()),
                "fund_holding_weights_pct": fund_weights,
            }
        )

    result = pd.DataFrame(grouped_rows, columns=_STOCK_EXPOSURE_COLUMNS)
    return result.sort_values(
        by=["portfolio_exposure_pct", "fund_count", "stock_symbol"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def calculate_weighted_stock_exposure(
    holdings_df: pd.DataFrame,
    invested_amounts: Mapping[str, float],
) -> pd.DataFrame:
    """Calculate total portfolio exposure per stock across selected mutual funds.

    Args:
        holdings_df: Validated holdings DataFrame.
        invested_amounts: Mapping of ``fund_id`` to positive investment amounts.

    Returns:
        DataFrame with one row per unique ``stock_symbol``, containing
        ``portfolio_exposure_pct``, ``fund_count``, ``holding_funds``, and
        ``fund_holding_weights_pct`` (preserving fund-level weights).
    """
    contributions = calculate_fund_stock_contributions(holdings_df, invested_amounts)
    return _aggregate_stock_exposures(contributions)


def calculate_effective_stock_weights(
    holdings_df: pd.DataFrame,
    normalized_allocations: Mapping[str, float],
) -> pd.DataFrame:
    """Compute look-through portfolio exposure for each underlying stock.

    Args:
        holdings_df: Validated holdings DataFrame.
        normalized_allocations: Mapping of ``fund_id`` to positive allocation
            weights (normalized internally if needed).

    Returns:
        Stock-level DataFrame produced by ``calculate_weighted_stock_exposure``.
    """
    normalized = normalize_fund_allocations(normalized_allocations)
    positive_only = {k: v for k, v in normalized.items() if v > 0}
    return calculate_weighted_stock_exposure(holdings_df, positive_only)


def identify_overlapping_stocks(
    holdings_df: pd.DataFrame,
    invested_amounts: Mapping[str, float],
    min_funds: int = 2,
) -> pd.DataFrame:
    """Identify stocks held simultaneously by multiple selected mutual funds.

    Args:
        holdings_df: Validated holdings DataFrame.
        invested_amounts: Mapping of ``fund_id`` to positive investment amounts.
        min_funds: Minimum number of selected funds holding a stock for it to
            count as overlapping (must be >= 2).

    Returns:
        DataFrame of overlapping stocks ordered by ``portfolio_exposure_pct``
        descending, ``fund_count`` descending, and ``stock_symbol`` ascending.
        Returns an empty DataFrame with standard columns if no overlap exists.

    Raises:
        PortfolioCalculationError: If ``min_funds`` < 2 or inputs are invalid.
    """
    if isinstance(min_funds, bool) or not isinstance(min_funds, int) or min_funds < 2:
        raise PortfolioCalculationError("min_funds must be an integer >= 2.")

    exposures = calculate_weighted_stock_exposure(holdings_df, invested_amounts)
    overlapping = exposures[exposures["fund_count"] >= min_funds].copy()
    if overlapping.empty:
        return pd.DataFrame(columns=_STOCK_EXPOSURE_COLUMNS)
    return overlapping.reset_index(drop=True)


def get_top_overlapping_stocks(
    holdings_df: pd.DataFrame,
    invested_amounts: Mapping[str, float],
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the top N overlapping stocks ordered by combined portfolio exposure.

    Args:
        holdings_df: Validated holdings DataFrame.
        invested_amounts: Mapping of ``fund_id`` to positive investment amounts.
        top_n: Maximum number of overlapping stocks to return (default 10).

    Returns:
        DataFrame with at most ``top_n`` overlapping stocks ordered by combined
        ``portfolio_exposure_pct`` descending.

    Raises:
        PortfolioCalculationError: If ``top_n`` < 1 or inputs are invalid.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise PortfolioCalculationError("top_n must be a positive integer.")

    overlapping = identify_overlapping_stocks(holdings_df, invested_amounts, min_funds=2)
    return overlapping.head(top_n).reset_index(drop=True)


def calculate_pairwise_fund_overlap(
    holdings_df: pd.DataFrame,
    fund_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calculate pairwise fund overlap using sum of minimum weights for common stocks.

    For two funds ``A`` and ``B``, pairwise overlap is:
    ``sum(min(weight_A(s), weight_B(s)) for s in common_stocks(A, B))``.

    Args:
        holdings_df: Validated holdings DataFrame.
        fund_ids: Optional sequence of fund IDs to compare. Defaults to all
            unique funds in ``holdings_df`` sorted alphabetically.

    Returns:
        Square Pandas DataFrame (index and columns are ``fund_ids``) where each
        cell ``(i, j)`` is the overlap percentage between fund ``i`` and fund ``j``.

    Raises:
        PortfolioCalculationError: If fewer than 2 distinct funds are provided,
            any fund is missing, or holdings data has invalid text/duplicates.
    """
    validate_holdings_dataframe(holdings_df)

    if fund_ids is None:
        selected_funds = sorted(holdings_df["fund_id"].astype(str).unique().tolist())
    else:
        selected_funds = list(dict.fromkeys(fund_ids))

    if len(selected_funds) < 2:
        raise PortfolioCalculationError(
            "At least two distinct funds are required to calculate pairwise overlap."
        )

    filtered = _validate_and_filter_holdings(holdings_df, selected_funds)

    weight_matrix = filtered.pivot_table(
        index="stock_symbol",
        columns="fund_id",
        values="weight_pct",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(columns=selected_funds, fill_value=0.0)

    overlap_data: dict[str, list[float]] = {fid: [] for fid in selected_funds}
    for fund_a in selected_funds:
        weights_a = weight_matrix[fund_a]
        for fund_b in selected_funds:
            weights_b = weight_matrix[fund_b]
            overlap_pct = float(weights_a.combine(weights_b, min).sum())
            overlap_data[fund_b].append(overlap_pct)

    return pd.DataFrame(overlap_data, index=selected_funds, columns=selected_funds)


def calculate_sector_exposure(
    holdings_df: pd.DataFrame,
    invested_amounts: Mapping[str, float],
) -> pd.DataFrame:
    """Calculate sector-level portfolio exposure across selected mutual funds.

    Args:
        holdings_df: Validated holdings DataFrame.
        invested_amounts: Mapping of ``fund_id`` to positive investment amounts.

    Returns:
        DataFrame with columns ``sector``, ``portfolio_exposure_pct``, and
        ``stock_count``, sorted by ``portfolio_exposure_pct`` descending and
        ``sector`` ascending.
    """
    stock_exposures = calculate_weighted_stock_exposure(holdings_df, invested_amounts)
    if stock_exposures.empty:
        return pd.DataFrame(columns=_SECTOR_EXPOSURE_COLUMNS)

    sector_df = (
        stock_exposures.groupby("sector", as_index=False)
        .agg(
            portfolio_exposure_pct=("portfolio_exposure_pct", "sum"),
            stock_count=("stock_symbol", "nunique"),
        )
        .sort_values(
            by=["portfolio_exposure_pct", "sector"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )
    return sector_df[_SECTOR_EXPOSURE_COLUMNS]


def calculate_concentration_hhi(weights: pd.Series) -> float:
    """Compute the normalized Herfindahl-Hirschman Index (HHI) in ``(0, 1]``.

    Args:
        weights: Non-empty Pandas Series of non-negative stock or sector weights.

    Returns:
        HHI score in ``(0, 1]``, where ``1.0`` represents complete concentration
        in a single holding.

    Raises:
        PortfolioCalculationError: If ``weights`` is empty, contains nulls or
            negative values, or sums to zero.
    """
    if weights.empty:
        raise PortfolioCalculationError("Weights series cannot be empty.")

    if weights.isna().any() or not pd.api.types.is_numeric_dtype(weights):
        raise PortfolioCalculationError(
            "Weights series must contain only finite numeric values."
        )

    numeric_weights = weights.astype(float)
    if (~numeric_weights.map(math.isfinite)).any() or (numeric_weights < 0).any():
        raise PortfolioCalculationError(
            "Weights series must contain finite, non-negative values."
        )

    total = float(numeric_weights.sum())
    if total <= 0:
        raise PortfolioCalculationError("Total weights must be greater than zero.")

    proportions = numeric_weights / total
    return float((proportions**2).sum())
