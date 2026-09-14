"""Application-safe exceptions exposed through the REST API."""


class AppError(Exception):
    """Base exception carrying a non-sensitive public error contract."""

    def __init__(self, *, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ResourceNotFoundError(AppError):
    """Raised when a requested domain resource does not exist."""

    def __init__(self, resource: str) -> None:
        super().__init__(
            code=f"{resource}_not_found",
            message=f"The requested {resource.replace('_', ' ')} was not found.",
            status_code=404,
        )
