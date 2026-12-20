"""Custom domain exceptions for data ingestion and quantitative validation."""


class SubmartingaleError(Exception):
    """Base exception for the Submartingale stock screening system."""


class InsufficientDataError(SubmartingaleError):
    """Raised when fetched or cleaned market data has fewer than the minimum required trading days (< 60)."""


class InvalidPriceDataError(SubmartingaleError):
    """Raised when price series contains invalid values (e.g. close <= 0 before log-return calculation)."""
