"""Custom exceptions for the Mutual Fund Portfolio Overlap & Rebalancing Agent."""


class MutualFundAgentError(Exception):
    """Base exception for all domain errors in this application."""


class HoldingsDataNotFoundError(MutualFundAgentError):
    """Raised when the mutual fund holdings dataset file cannot be located."""


class DataValidationError(MutualFundAgentError):
    """Raised when holdings or portfolio input data fails schema/value validation."""


class PortfolioCalculationError(MutualFundAgentError):
    """Raised when financial metric or weight normalization calculations fail."""


class AnalysisError(MutualFundAgentError):
    """Raised when portfolio overlap or exposure analysis cannot be completed."""


class AgentExecutionError(MutualFundAgentError):
    """Raised when the AI rebalancing agent fails to generate recommendations."""
