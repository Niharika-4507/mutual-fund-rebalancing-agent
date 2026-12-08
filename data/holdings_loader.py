"""Holdings data loader and schema validation utilities.

This module isolates all dataset I/O and validation logic for the simulated
Indian mutual fund holdings dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd

from src.exceptions import DataValidationError, HoldingsDataNotFoundError

DEFAULT_DATASET_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "simulated_mf_holdings.csv"
)

REQUIRED_COLUMNS: Final[set[str]] = {
    "fund_id",
    "fund_name",
    "category",
    "amc",
    "stock_symbol",
    "company_name",
    "sector",
    "weight_pct",
    "as_of_date",
    "data_source",
}


def load_holdings_data(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the mutual fund holdings CSV dataset.

    Args:
        csv_path: Optional path to a holdings CSV file. Defaults to the
            bundled simulated Indian mutual fund dataset.

    Returns:
        A validated pandas DataFrame containing mutual fund stock holdings.

    Raises:
        HoldingsDataNotFoundError: If the target CSV file does not exist.
        DataValidationError: If the CSV cannot be parsed, is empty, or fails
            schema/value validation.
    """
    target_path = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH

    if not target_path.exists() or not target_path.is_file():
        raise HoldingsDataNotFoundError(
            f"Holdings dataset file not found at: {target_path}"
        )

    try:
        df = pd.read_csv(target_path)
    except Exception as exc:
        raise DataValidationError(
            f"Failed to read CSV file '{target_path}': {exc}"
        ) from exc

    validate_holdings_dataframe(df)
    return df


def validate_holdings_dataframe(df: pd.DataFrame) -> None:
    """Validate required columns, non-emptiness, and weight bounds.

    Args:
        df: Holdings DataFrame to validate.

    Raises:
        DataValidationError: If required columns are missing or values are invalid.
    """
    if df.empty:
        raise DataValidationError("Holdings dataset is empty.")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        missing_sorted = ", ".join(sorted(missing_columns))
        raise DataValidationError(
            f"Holdings dataset is missing required columns: {missing_sorted}"
        )

    if df["weight_pct"].isna().any():
        raise DataValidationError("Column 'weight_pct' contains missing values.")

    if not pd.api.types.is_numeric_dtype(df["weight_pct"]):
        raise DataValidationError("Column 'weight_pct' must be numeric.")

    if (df["weight_pct"] <= 0).any() or (df["weight_pct"] > 100).any():
        raise DataValidationError(
            "Column 'weight_pct' values must be strictly > 0 and <= 100."
        )


def list_available_funds(df: pd.DataFrame) -> pd.DataFrame:
    """Return unique fund metadata rows from a validated holdings DataFrame.

    Args:
        df: Validated holdings DataFrame.

    Returns:
        DataFrame with unique ``fund_id``, ``fund_name``, ``category``, and ``amc``.
    """
    validate_holdings_dataframe(df)
    return (
        df[["fund_id", "fund_name", "category", "amc"]]
        .drop_duplicates()
        .sort_values("fund_name")
        .reset_index(drop=True)
    )
