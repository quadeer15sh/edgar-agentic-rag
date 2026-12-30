import asyncio
from io import BytesIO

import httpx

from docling.datamodel.base_models import DocumentStream
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import (
    OpenAITokenizer,
)
import tiktoken


DEFAULT_CHUNK_MAX_TOKENS = 1024


class EdgarDocumentProcessor:

    def __init__(
        self,
        user_agent: str,
        max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
    ):
        self.client = httpx.AsyncClient(
            headers={"User-Agent": user_agent},
            timeout=120,
            follow_redirects=True,
        )

        # Initialize once; model initialization is expensive.
        self.converter = DocumentConverter()
        tokenizer = OpenAITokenizer(
            tokenizer=tiktoken.get_encoding("cl100k_base"),
            max_tokens=max_tokens,
        )
        self.chunker = HybridChunker(tokenizer=tokenizer)

    async def process(self, filing: dict):
        # Fetch filing content in memory.
        response = await self.client.get(filing["url"])
        response.raise_for_status()

        filename = filing["primary_document"]

        document_stream = DocumentStream(
            name=filename,
            stream=BytesIO(response.content),
        )

        # Docling conversion is synchronous.
        result = await asyncio.to_thread(
            self.converter.convert,
            document_stream,
        )

        document = result.document

        # Chunk the parsed document.
        chunks = await asyncio.to_thread(
            lambda: list(self.chunker.chunk(document))
        )

        output = []

        for index, chunk in enumerate(chunks):
            output.append({
                "chunk_index": index,
                "content": self.chunker.contextualize(chunk),
                "metadata": {
                    "headings": chunk.meta.headings,
                    "ticker": filing["ticker"],
                    "company_name": filing["company_name"],
                    "cik": filing["cik"],
                    "form": filing["form"],
                    "filing_date": filing["filing_date"],
                    "report_date": filing["report_date"],
                    "accession_number": filing["accession_number"],
                    "source_url": filing["url"],
                },
            })

        return {
            "filing": filing,
            "chunk_count": len(output),
            "chunks": output,
        }

    async def close(self):
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.close()
