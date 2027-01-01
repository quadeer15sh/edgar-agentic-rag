import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from agent_rag.retrieval.diversified_search import diversified_semantic_search
from agent_rag.retrieval.semantic_search import DEFAULT_COLLECTION


class DiversifiedSemanticSearchTests(unittest.TestCase):
    def test_round_robins_relevant_chunks_across_accessions(self) -> None:
        matches = [
            (Document(page_content="A1", metadata={"accession_number": "A"}), 0.1),
            (Document(page_content="B1", metadata={"accession_number": "B"}), 0.15),
            (Document(page_content="A2", metadata={"accession_number": "A"}), 0.2),
            (Document(page_content="C1", metadata={"accession_number": "C"}), 0.21),
            (Document(page_content="B2", metadata={"accession_number": "B"}), 0.23),
        ]
        metadata_filter = {"ticker": "AAPL"}

        with patch(
            "agent_rag.retrieval.diversified_search.semantic_search",
            return_value=matches,
        ) as search:
            results = diversified_semantic_search(
                query="revenue",
                k=5,
                metadata_filter=metadata_filter,
            )

        self.assertEqual(
            [document.page_content for document, _ in results],
            ["A1", "B1", "C1", "A2", "B2"],
        )
        search.assert_called_once_with(
            query="revenue",
            database_url=None,
            k=50,
            collection_name=DEFAULT_COLLECTION,
            metadata_filter=metadata_filter,
        )

    def test_candidate_pool_must_cover_requested_results(self) -> None:
        with patch(
            "agent_rag.retrieval.diversified_search.semantic_search"
        ) as search:
            with self.assertRaisesRegex(ValueError, "at least k"):
                diversified_semantic_search(
                    query="revenue",
                    k=5,
                    candidate_pool_size=4,
                )

        search.assert_not_called()

    def test_chunks_without_accession_numbers_are_not_grouped_together(self) -> None:
        matches = [
            (Document(page_content="one", metadata={}), 0.1),
            (Document(page_content="two", metadata={}), 0.2),
        ]

        with patch(
            "agent_rag.retrieval.diversified_search.semantic_search",
            return_value=matches,
        ):
            results = diversified_semantic_search(
                query="revenue",
                k=2,
                candidate_pool_size=2,
            )

        self.assertEqual(results, matches)


if __name__ == "__main__":
    unittest.main()
