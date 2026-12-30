import sys
import types
import unittest
from typing import Any
from unittest.mock import patch

from kombu.exceptions import OperationalError as BrokerOperationalError
from sqlalchemy.exc import SQLAlchemyError

from agent_rag.worker.errors import WorkerUnavailableError
from agent_rag.worker.queue import (
    AGENT_TASK_NAME,
    get_agent_task_status,
    submit_agent_task,
)


class FakeResult:
    def __init__(
        self,
        task_id: str = "task-123",
        state: str = "PENDING",
        result=None,
    ):
        self.id = task_id
        self.state = state
        self.result = result


class FakeCeleryApp:
    def __init__(self, result: Any = None):
        self.result = result or FakeResult()
        self.sent_task = None
        self.send_error: Exception | None = None

    def send_task(self, name: str, args: list[str]) -> FakeResult:
        self.sent_task = (name, args)
        if self.send_error:
            raise self.send_error
        return self.result

    def AsyncResult(self, task_id: str) -> Any:
        return self.result


class WorkerQueueTests(unittest.TestCase):
    def _app_module(self, app: FakeCeleryApp) -> types.ModuleType:
        module = types.ModuleType("agent_rag.worker.celery_app")
        module.celery_app = app
        return module

    def test_submit_sends_prompt_to_registered_agent_task(self) -> None:
        celery_app = FakeCeleryApp()
        with patch.dict(
            sys.modules,
            {"agent_rag.worker.celery_app": self._app_module(celery_app)},
        ):
            task_id = submit_agent_task("Summarize Apple's revenue.")

        self.assertEqual(task_id, "task-123")
        self.assertEqual(
            celery_app.sent_task,
            (AGENT_TASK_NAME, ["Summarize Apple's revenue."]),
        )

    def test_submit_reports_broker_unavailable_without_leaking_details(self) -> None:
        celery_app = FakeCeleryApp()
        celery_app.send_error = BrokerOperationalError("redis password or host")
        with patch.dict(
            sys.modules,
            {"agent_rag.worker.celery_app": self._app_module(celery_app)},
        ):
            with self.assertRaisesRegex(
                WorkerUnavailableError,
                "Celery Redis broker is unavailable",
            ):
                submit_agent_task("Summarize Apple's revenue.")

    def test_status_returns_success_answer(self) -> None:
        celery_app = FakeCeleryApp(
            FakeResult(
                state="SUCCESS",
                result={
                    "answer": "Revenue grew [1].",
                    "sources": [
                        {
                            "citation": 1,
                            "distance": 0.15,
                            "content": "Revenue grew.",
                            "metadata": {"ticker": "AAPL"},
                        }
                    ],
                },
            )
        )
        with patch.dict(
            sys.modules,
            {"agent_rag.worker.celery_app": self._app_module(celery_app)},
        ):
            status = get_agent_task_status("task-123")

        self.assertEqual(status["status"], "SUCCESS")
        self.assertEqual(status["answer"], "Revenue grew [1].")
        self.assertEqual(status["sources"][0]["citation"], 1)
        self.assertIsNone(status["error"])

    def test_status_hides_task_failure_details(self) -> None:
        celery_app = FakeCeleryApp(
            FakeResult(state="FAILURE", result=RuntimeError("secret details"))
        )
        with patch.dict(
            sys.modules,
            {"agent_rag.worker.celery_app": self._app_module(celery_app)},
        ):
            status = get_agent_task_status("task-123")

        self.assertEqual(status["status"], "FAILURE")
        self.assertIsNone(status["answer"])
        self.assertEqual(status["sources"], [])
        self.assertEqual(
            status["error"],
            "Agent task failed. Check the Celery worker logs.",
        )

    def test_status_reports_result_backend_unavailable(self) -> None:
        class BackendErrorResult:
            @property
            def state(self) -> str:
                raise SQLAlchemyError("database password or host")

        celery_app = FakeCeleryApp()
        celery_app.result = BackendErrorResult()
        with patch.dict(
            sys.modules,
            {"agent_rag.worker.celery_app": self._app_module(celery_app)},
        ):
            with self.assertRaisesRegex(
                WorkerUnavailableError,
                "PostgreSQL Celery result backend is unavailable",
            ):
                get_agent_task_status("task-123")


if __name__ == "__main__":
    unittest.main()
