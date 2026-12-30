import argparse
import asyncio
import logging
import os
from typing import Sequence

from dotenv import load_dotenv

from agent_rag.ingestion.edgar.pipeline import ingest_filings
from agent_rag.ingestion.edgar.processor import DEFAULT_CHUNK_MAX_TOKENS
from agent_rag.retrieval.embeddings import create_embeddings
from agent_rag.retrieval.semantic_search import DEFAULT_COLLECTION


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, chunk, embed, and store SEC EDGAR filings."
    )
    parser.add_argument("--ticker", default="AAPL", help="Company ticker.")
    parser.add_argument(
        "--forms",
        nargs="+",
        default=("10-K", "10-Q"),
        help="SEC form types to ingest (default: 10-K 10-Q).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of recent filings to ingest.",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="PGVector collection name.",
    )
    parser.add_argument(
        "--chunk-max-tokens",
        type=int,
        default=DEFAULT_CHUNK_MAX_TOKENS,
        help=(
            "Maximum tokenizer budget per chunk "
            f"(default: {DEFAULT_CHUNK_MAX_TOKENS})."
        ),
    )
    parser.add_argument(
        "--reset-pgvector-tables",
        action="store_true",
        help=(
            "Drop and recreate all LangChain PGVector tables. This deletes "
            "all stored vectors in those tables."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    user_agent = os.getenv("SEC_USER_AGENT")
    database_url = os.getenv("DATABASE_URL")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not user_agent:
        parser.error("Set SEC_USER_AGENT to an organization and contact email.")
    if not database_url:
        parser.error("Set DATABASE_URL to a PostgreSQL connection URL.")
    if not openai_api_key:
        parser.error("Set OPENAI_API_KEY to your OpenAI API key.")
    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.chunk_max_tokens < 1:
        parser.error("--chunk-max-tokens must be at least 1.")

    embeddings = create_embeddings()
    asyncio.run(
        ingest_filings(
            ticker=args.ticker,
            forms=args.forms,
            limit=args.limit,
            user_agent=user_agent,
            database_url=database_url,
            collection_name=args.collection,
            embeddings=embeddings,
            reset_pgvector_tables=args.reset_pgvector_tables,
            chunk_max_tokens=args.chunk_max_tokens,
        )
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    main()
