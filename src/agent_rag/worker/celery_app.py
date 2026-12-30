import os

from celery import Celery
from dotenv import load_dotenv


def _result_backend_url() -> str:
    configured_backend = os.getenv("CELERY_RESULT_BACKEND")
    if configured_backend:
        backend_url = configured_backend
    else:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise ValueError(
                "Set CELERY_RESULT_BACKEND or DATABASE_URL for the "
                "PostgreSQL task result backend."
            )
        if not database_url.startswith(("postgresql://", "postgresql+")):
            raise ValueError("DATABASE_URL must use PostgreSQL for Celery results.")
        backend_url = f"db+{database_url}"

    if not backend_url.startswith(("db+postgresql://", "db+postgresql+")):
        raise ValueError(
            "CELERY_RESULT_BACKEND must be a SQLAlchemy PostgreSQL URL "
            "starting with db+postgresql."
        )
    return backend_url


def create_celery_app() -> Celery:
    load_dotenv()
    broker_url = os.getenv("CELERY_BROKER_URL") or os.getenv("REDIS_URL")
    if not broker_url or not broker_url.startswith(("redis://", "rediss://")):
        raise ValueError(
            "Set CELERY_BROKER_URL to a Redis URL, such as "
            "redis://localhost:6379/0."
        )

    celery_app = Celery(
        "agent_rag",
        broker=broker_url,
        backend=_result_backend_url(),
        include=("agent_rag.worker.tasks",),
    )
    celery_app.conf.update(
        accept_content=("json",),
        result_accept_content=("json",),
        result_expires=24 * 60 * 60,
        result_serializer="json",
        task_serializer="json",
        task_track_started=True,
        worker_prefetch_multiplier=1,
    )
    return celery_app


celery_app = create_celery_app()
