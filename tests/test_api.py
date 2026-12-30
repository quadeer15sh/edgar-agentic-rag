import inspect
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from agent_rag.app import api
from agent_rag.worker.errors import WorkerUnavailableError


class QuestionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(api.app)
        self.answer = {
            "answer": "Revenue increased [1].",
            "sources": [
                {
                    "citation": 1,
                    "distance": 0.2,
                    "content": "Revenue increased.",
                    "metadata": {"ticker": "AAPL"},
                }
            ],
        }
        self.search_results = [
            (
                Document(
                    page_content="Revenue grew.",
                    metadata={"ticker": "AAPL", "accession_number": "A1"},
                ),
                0.12,
            )
        ]

    def test_all_api_route_handlers_are_async(self) -> None:
        handlers = (
            api.health_check,
            api.search_diversified,
            api.ask_question,
            api.ask_with_agent,
            api.get_agent_task,
            api.ask_question_diversified,
        )

        for handler in handlers:
            with self.subTest(handler=handler.__name__):
                self.assertTrue(inspect.iscoroutinefunction(handler))

    def test_post_diversified_search_forwards_options_and_returns_ranked_chunks(
        self,
    ) -> None:
        with (
            patch.object(
                api,
                "diversified_semantic_search",
                return_value=self.search_results,
            ) as search,
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
        ):
            response = self.client.post(
                "/search/diversified",
                json={
                    "query": "Revenue?",
                    "metadata_filter": {"ticker": "AAPL"},
                    "top_k": 2,
                    "candidate_pool_size": 20,
                    "collection_name": "test_collection",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "results": [
                    {
                        "rank": 1,
                        "distance": 0.12,
                        "content": "Revenue grew.",
                        "metadata": {
                            "ticker": "AAPL",
                            "accession_number": "A1",
                        },
                    }
                ]
            },
        )
        search.assert_called_once_with(
            query="Revenue?",
            database_url="postgresql+psycopg://user:pass@localhost/db",
            k=2,
            collection_name="test_collection",
            metadata_filter={"ticker": "AAPL"},
            candidate_pool_size=20,
        )

    def test_diversified_search_rejects_candidate_pool_smaller_than_top_k(
        self,
    ) -> None:
        with patch.object(api, "diversified_semantic_search") as search:
            response = self.client.post(
                "/search/diversified",
                json={
                    "query": "Revenue?",
                    "top_k": 5,
                    "candidate_pool_size": 4,
                },
            )

        self.assertEqual(response.status_code, 422)
        search.assert_not_called()

    def test_diversified_question_uses_diversified_retriever(self) -> None:
        with (
            patch.object(
                api,
                "answer_question_diversified",
                return_value=self.answer,
            ) as answer,
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
        ):
            response = self.client.post(
                "/questions/diversified",
                json={
                    "query": "Revenue?",
                    "metadata_filter": {"ticker": "AAPL"},
                    "top_k": 3,
                    "candidate_pool_size": 30,
                    "collection_name": "test_collection",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.answer)
        answer.assert_called_once_with(
            query="Revenue?",
            metadata_filter={"ticker": "AAPL"},
            top_k=3,
            candidate_pool_size=30,
            database_url="postgresql+psycopg://user:pass@localhost/db",
            collection_name="test_collection",
        )

    def test_diversified_question_rejects_small_candidate_pool(self) -> None:
        with patch.object(api, "answer_question_diversified") as answer:
            response = self.client.post(
                "/questions/diversified",
                json={
                    "query": "Revenue?",
                    "top_k": 5,
                    "candidate_pool_size": 4,
                },
            )

        self.assertEqual(response.status_code, 422)
        answer.assert_not_called()

    def test_agent_endpoint_enqueues_prompt_and_returns_task_location(self) -> None:
        with (
            patch.object(
                api,
                "_submit_agent_task",
                return_value="task-123",
            ) as submit_task,
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
        ):
            response = self.client.post(
                "/agent/query",
                json={"prompt": "Explain Apple's revenue growth."},
            )

        self.assertEqual(response.status_code, 202)
        self.assertEqual(
            response.json(),
            {
                "task_id": "task-123",
                "status": "PENDING",
                "status_url": "/agent/tasks/task-123",
            },
        )
        submit_task.assert_called_once_with("Explain Apple's revenue growth.")

    def test_agent_task_endpoint_returns_successful_answer(self) -> None:
        with patch.object(
            api,
            "_get_agent_task_status",
            return_value={
                "task_id": "task-123",
                "status": "SUCCESS",
                "answer": "Revenue grew [1].",
                "sources": [
                    {
                        "citation": 1,
                        "distance": 0.15,
                        "content": "Revenue grew.",
                        "metadata": {"ticker": "AAPL"},
                    }
                ],
                "error": None,
            },
        ) as get_status:
            response = self.client.get("/agent/tasks/task-123")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "task_id": "task-123",
                "status": "SUCCESS",
                "answer": "Revenue grew [1].",
                "sources": [
                    {
                        "citation": 1,
                        "distance": 0.15,
                        "content": "Revenue grew.",
                        "metadata": {"ticker": "AAPL"},
                    }
                ],
                "error": None,
            },
        )
        get_status.assert_called_once_with("task-123")

    def test_agent_task_endpoint_hides_worker_failure_details(self) -> None:
        with patch.object(
            api,
            "_get_agent_task_status",
            return_value={
                "task_id": "task-123",
                "status": "FAILURE",
                "answer": None,
                "sources": [],
                "error": "Agent task failed. Check the Celery worker logs.",
            },
        ):
            response = self.client.get("/agent/tasks/task-123")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "FAILURE")
        self.assertIsNone(response.json()["answer"])
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(
            response.json()["error"],
            "Agent task failed. Check the Celery worker logs.",
        )

    def test_agent_endpoint_reports_worker_unavailable(self) -> None:
        with (
            patch.object(
                api,
                "_submit_agent_task",
                side_effect=WorkerUnavailableError(
                    "The Celery Redis broker is unavailable."
                ),
            ),
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
        ):
            response = self.client.post(
                "/agent/query",
                json={"prompt": "Explain Apple's revenue growth."},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "The Celery Redis broker is unavailable.",
        )

    def test_agent_endpoint_rejects_blank_prompt(self) -> None:
        with patch.object(api, "_submit_agent_task") as submit_task:
            response = self.client.post(
                "/agent/query",
                json={"prompt": "  "},
            )

        self.assertEqual(response.status_code, 422)
        submit_task.assert_not_called()

    def test_post_question_forwards_request_and_returns_citations(self) -> None:
        with (
            patch.object(api, "answer_question", return_value=self.answer) as answer,
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
        ):
            response = self.client.post(
                "/questions",
                json={
                    "query": "Revenue?",
                    "metadata_filter": {"ticker": "AAPL"},
                    "top_k": 3,
                    "collection_name": "test_collection",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.answer)
        answer.assert_called_once_with(
            query="Revenue?",
            metadata_filter={"ticker": "AAPL"},
            top_k=3,
            database_url="postgresql+psycopg://user:pass@localhost/db",
            collection_name="test_collection",
        )

    def test_invalid_queries_are_rejected(self) -> None:
        with patch.object(api, "answer_question") as answer:
            empty_query = self.client.post("/questions", json={"query": " "})
            invalid_top_k = self.client.post(
                "/questions",
                json={"query": "Revenue?", "top_k": 0},
            )

        self.assertEqual(empty_query.status_code, 422)
        self.assertEqual(invalid_top_k.status_code, 422)
        answer.assert_not_called()

    def test_model_name_is_not_exposed_in_request_schema(self) -> None:
        properties = api.app.openapi()["components"]["schemas"][
            "QuestionRequest"
        ]["properties"]

        self.assertNotIn("model_name", properties)

    def test_missing_configuration_returns_service_unavailable(self) -> None:
        with (
            patch.object(api, "load_dotenv"),
            patch.dict(os.environ, {}, clear=True),
            patch.object(api, "answer_question") as answer,
        ):
            response = self.client.post(
                "/questions",
                json={"query": "Revenue?"},
            )

        self.assertEqual(response.status_code, 503)
        answer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
