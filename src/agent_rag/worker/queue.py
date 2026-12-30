from typing import Any

from celery import Celery
from kombu.exceptions import OperationalError as BrokerOperationalError
from sqlalchemy.exc import SQLAlchemyError

from agent_rag.worker.errors import WorkerUnavailableError

AGENT_TASK_NAME = "agent_rag.run_rag_agent"


def _get_celery_app() -> Celery:
    try:
        from agent_rag.worker.celery_app import celery_app
    except ValueError as error:
        raise WorkerUnavailableError(str(error)) from error
    return celery_app


def submit_agent_task(prompt: str) -> str:
    celery_app = _get_celery_app()
    try:
        result = celery_app.send_task(AGENT_TASK_NAME, args=[prompt])
    except BrokerOperationalError as error:
        raise WorkerUnavailableError(
            "The Celery Redis broker is unavailable."
        ) from error
    return result.id


def get_agent_task_status(task_id: str) -> dict[str, Any]:
    celery_app = _get_celery_app()
    try:
        result = celery_app.AsyncResult(task_id)
        state = result.state
        if state == "SUCCESS":
            task_result = result.result
            if (
                not isinstance(task_result, dict)
                or not isinstance(task_result.get("answer"), str)
                or not isinstance(task_result.get("sources"), list)
                or not all(
                    isinstance(source, dict)
                    for source in task_result["sources"]
                )
            ):
                raise TypeError("Agent task returned an invalid result.")
            return {
                "task_id": task_id,
                "status": state,
                "answer": task_result["answer"],
                "sources": task_result["sources"],
                "error": None,
            }
        if state in {"FAILURE", "REVOKED"}:
            return {
                "task_id": task_id,
                "status": state,
                "answer": None,
                "sources": [],
                "error": "Agent task failed. Check the Celery worker logs.",
            }
        return {
            "task_id": task_id,
            "status": state,
            "answer": None,
            "sources": [],
            "error": None,
        }
    except SQLAlchemyError as error:
        raise WorkerUnavailableError(
            "The PostgreSQL Celery result backend is unavailable."
        ) from error
