import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from agent_rag.qa import question_answer


class QuestionAnswerTests(unittest.TestCase):
    def test_diversified_answer_uses_diversified_retrieval_and_cites_sources(
        self,
    ) -> None:
        retrieved = [
            (
                Document(
                    page_content="Revenue grew across filing A.",
                    metadata={"ticker": "AAPL", "accession_number": "A"},
                ),
                0.14,
            )
        ]
        chat_model = Mock()
        chat_model.invoke.return_value = SimpleNamespace(
            content="Revenue grew [1]."
        )

        with (
            patch.object(
                question_answer,
                "diversified_semantic_search",
                return_value=retrieved,
            ) as search,
            patch.object(
                question_answer,
                "semantic_search",
            ) as standard_search,
            patch.object(
                question_answer,
                "ChatOpenAI",
                return_value=chat_model,
            ),
        ):
            result = question_answer.answer_question_diversified(
                query="Revenue growth?",
                metadata_filter={"ticker": "AAPL"},
                top_k=3,
                candidate_pool_size=30,
                database_url="postgresql://db",
                collection_name="filings",
            )

        search.assert_called_once_with(
            query="Revenue growth?",
            database_url="postgresql://db",
            k=3,
            collection_name="filings",
            metadata_filter={"ticker": "AAPL"},
            candidate_pool_size=30,
        )
        standard_search.assert_not_called()
        self.assertEqual(result["answer"], "Revenue grew [1].")
        self.assertEqual(result["sources"][0]["citation"], 1)
        self.assertEqual(
            result["sources"][0]["metadata"]["accession_number"],
            "A",
        )

    def test_regular_answer_keeps_standard_semantic_retrieval(self) -> None:
        with (
            patch.object(question_answer, "semantic_search", return_value=[]) as search,
            patch.object(question_answer, "diversified_semantic_search") as diversified,
        ):
            result = question_answer.answer_question(
                query="Revenue growth?",
                metadata_filter={"ticker": "AAPL"},
                top_k=2,
            )

        search.assert_called_once_with(
            query="Revenue growth?",
            database_url=None,
            k=2,
            collection_name=question_answer.DEFAULT_COLLECTION,
            metadata_filter={"ticker": "AAPL"},
        )
        diversified.assert_not_called()
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
