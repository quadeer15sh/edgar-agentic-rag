class WorkerUnavailableError(RuntimeError):
    """Raised when the Celery broker or result backend is unavailable."""
