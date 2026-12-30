import argparse
import json
import os
from typing import Any, Sequence

from dotenv import load_dotenv
from langchain_core.documents import Document
from sqlalchemy import create_engine

from agent_rag.retrieval.embeddings import create_embeddings
from agent_rag.retrieval.pgvector import create_vector_store

DEFAULT_COLLECTION = "edgar_filings_openai_1024"


def semantic_search(
    query: str,
    database_url: str | None = None,
    k: int = 5,
    collection_name: str = DEFAULT_COLLECTION,
    metadata_filter: dict[str, Any] | None = None,
) -> list[tuple[Document, float]]:
    """Return the k closest filing chunks matching optional metadata."""
    load_dotenv()
    if not query.strip():
        raise ValueError("query must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    database_url = database_url or os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("Set DATABASE_URL to a PostgreSQL connection URL.")
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY to your OpenAI API key.")

    engine = create_engine(database_url)
    try:
        vector_store = create_vector_store(
            embeddings=create_embeddings(),
            collection_name=collection_name,
            connection=engine,
            create_extension=False,
        )
        return vector_store.similarity_search_with_score(
            query,
            k=k,
            filter=metadata_filter,
        )
    finally:
        engine.dispose()


def parse_metadata_filter(value: str) -> dict[str, Any]:
    try:
        metadata_filter = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(
            f"filter must be valid JSON: {error.msg}"
        ) from error
    if not isinstance(metadata_filter, dict):
        raise argparse.ArgumentTypeError("filter must be a JSON object.")
    return metadata_filter


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search ingested SEC EDGAR filing chunks semantically."
    )
    parser.add_argument("--query", required=True, help="Natural-language query.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of closest chunks to return (default: 5).",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="PGVector collection to search.",
    )
    parser.add_argument(
        "--filter",
        type=parse_metadata_filter,
        help=(
            "JSON object of PGVector metadata filters, for example "
            '\'{"ticker":"AAPL","form":"10-K"}\'.'
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        parser.error("Set DATABASE_URL to a PostgreSQL connection URL.")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY to your OpenAI API key.")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    results = semantic_search(
        query=args.query,
        database_url=database_url,
        k=args.top_k,
        collection_name=args.collection,
        metadata_filter=args.filter,
    )
    print(
        json.dumps(
            [
                {
                    "rank": rank,
                    "distance": distance,
                    "content": document.page_content,
                    "metadata": document.metadata,
                }
                for rank, (document, distance) in enumerate(results, start=1)
            ],
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
