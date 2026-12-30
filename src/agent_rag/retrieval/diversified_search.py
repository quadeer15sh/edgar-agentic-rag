import argparse
import json
import os
from typing import Any, Sequence

from dotenv import load_dotenv
from langchain_core.documents import Document

from agent_rag.retrieval.semantic_search import (
    DEFAULT_COLLECTION,
    parse_metadata_filter,
    semantic_search,
)

DEFAULT_CANDIDATE_MULTIPLIER = 10


def diversified_semantic_search(
    query: str,
    database_url: str | None = None,
    k: int = 5,
    collection_name: str = DEFAULT_COLLECTION,
    metadata_filter: dict[str, Any] | None = None,
    candidate_pool_size: int | None = None,
) -> list[tuple[Document, float]]:
    """Return semantically ranked chunks round-robin across SEC filings."""
    if not query.strip():
        raise ValueError("query must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    if candidate_pool_size is None:
        candidate_pool_size = k * DEFAULT_CANDIDATE_MULTIPLIER
    elif candidate_pool_size < k:
        raise ValueError("candidate_pool_size must be at least k.")

    matches = semantic_search(
        query=query,
        database_url=database_url,
        k=candidate_pool_size,
        collection_name=collection_name,
        metadata_filter=metadata_filter,
    )

    groups: dict[tuple[str, str | int], list[tuple[Document, float]]] = {}
    for index, result in enumerate(matches):
        document, _ = result
        accession_number = document.metadata.get("accession_number")
        group_key = (
            ("missing", index)
            if accession_number is None
            else ("filing", str(accession_number))
        )
        groups.setdefault(group_key, []).append(result)

    diversified_results: list[tuple[Document, float]] = []
    max_group_size = max((len(results) for results in groups.values()), default=0)
    for result_index in range(max_group_size):
        for filing_results in groups.values():
            if result_index < len(filing_results):
                diversified_results.append(filing_results[result_index])
                if len(diversified_results) == k:
                    return diversified_results

    return diversified_results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search SEC filing chunks with diversified filing coverage."
    )
    parser.add_argument("--query", required=True, help="Natural-language query.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to return (default: 5).",
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=None,
        help=(
            "Chunks to retrieve before diversification (default: 10 times --top-k). "
            "Increase this if results are still dominated by a few filings."
        ),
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
    if (
        args.candidate_pool_size is not None
        and args.candidate_pool_size < args.top_k
    ):
        parser.error("--candidate-pool-size must be at least --top-k.")

    results = diversified_semantic_search(
        query=args.query,
        database_url=database_url,
        k=args.top_k,
        collection_name=args.collection,
        metadata_filter=args.filter,
        candidate_pool_size=args.candidate_pool_size,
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
