import asyncio
import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from agent_rag.ingestion.edgar.processor import (
    DEFAULT_CHUNK_MAX_TOKENS,
    EdgarDocumentProcessor,
)
from agent_rag.ingestion.edgar.source import EdgarFilingSource
from agent_rag.retrieval.embeddings import MODEL_DIMENSION
from agent_rag.retrieval.pgvector import create_vector_store

logger = logging.getLogger(__name__)


async def ingest_filings(
    ticker: str,
    forms: Sequence[str],
    limit: int,
    user_agent: str,
    database_url: str,
    collection_name: str,
    embeddings: Embeddings,
    reset_pgvector_tables: bool = False,
    chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
) -> None:
    async with EdgarFilingSource(user_agent) as source, \
            EdgarDocumentProcessor(
                user_agent,
                max_tokens=chunk_max_tokens,
            ) as processor:
        logger.info("Loading SEC company directory")
        await source.load_companies()

        filings = await source.get_filings(
            ticker=ticker,
            forms=forms,
            limit=limit,
        )
        logger.info("Found %d filings for %s", len(filings), ticker.upper())

        vector_store = create_vector_store(
            embeddings=embeddings,
            collection_name=collection_name,
            connection=database_url,
        )
        if reset_pgvector_tables:
            logger.warning(
                "Dropping all LangChain PGVector tables and stored vectors "
                "before recreating them with %d dimensions",
                MODEL_DIMENSION,
            )
            vector_store.drop_tables()
            vector_store = create_vector_store(
                embeddings=embeddings,
                collection_name=collection_name,
                connection=database_url,
            )

        for filing in filings:
            logger.info(
                "Downloading and processing %s %s filed %s",
                filing["ticker"],
                filing["form"],
                filing["filing_date"],
            )
            result = await processor.process(filing)

            documents = [
                Document(
                    page_content=chunk["content"],
                    metadata={
                        **chunk["metadata"],
                        "chunk_index": chunk["chunk_index"],
                    },
                )
                for chunk in result["chunks"]
            ]

            if not documents:
                logger.warning(
                    "No chunks generated for accession %s",
                    filing["accession_number"],
                )
                continue

            accession_id = filing["accession_number"].replace("-", "")
            ids = [
                f"{accession_id}-{chunk['chunk_index']}"
                for chunk in result["chunks"]
            ]
            await asyncio.to_thread(
                vector_store.add_documents,
                documents=documents,
                ids=ids,
            )

            logger.info(
                "Stored %d chunks for accession %s",
                len(documents),
                filing["accession_number"],
            )
