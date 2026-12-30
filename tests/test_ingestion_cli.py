import os
import unittest
from unittest.mock import AsyncMock, patch

from agent_rag.ingestion.edgar import cli


class IngestionCliTests(unittest.TestCase):
    def test_parser_defaults_to_larger_chunk_budget_and_new_collection(self) -> None:
        args = cli._build_parser().parse_args([])

        self.assertEqual(args.chunk_max_tokens, 1024)
        self.assertEqual(
            args.collection,
            "edgar_filings_openai_1024",
        )

    def test_custom_chunk_budget_is_passed_to_ingestion(self) -> None:
        ingest = AsyncMock()
        env = {
            "SEC_USER_AGENT": "Example Corp support@example.com",
            "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
            "OPENAI_API_KEY": "test-key",
        }
        with (
            patch.dict(os.environ, env),
            patch.object(cli, "load_dotenv"),
            patch.object(cli, "create_embeddings", return_value=object()),
            patch.object(cli, "ingest_filings", ingest),
        ):
            cli.main(["--chunk-max-tokens", "1536"])

        ingest.assert_awaited_once()
        self.assertEqual(
            ingest.await_args.kwargs["chunk_max_tokens"],
            1536,
        )
        self.assertEqual(
            ingest.await_args.kwargs["collection_name"],
            "edgar_filings_openai_1024",
        )


if __name__ == "__main__":
    unittest.main()
