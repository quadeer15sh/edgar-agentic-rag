import asyncio
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent_rag.worker.errors import WorkerUnavailableError
from agent_rag.qa.question_answer import (
    answer_question,
    answer_question_diversified,
)
from agent_rag.retrieval.diversified_search import diversified_semantic_search
from agent_rag.retrieval.semantic_search import DEFAULT_COLLECTION


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="Semantic search query.")
    metadata_filter: dict[str, Any] | None = Field(
        default=None,
        description="Optional PGVector metadata filter.",
    )
    top_k: int = Field(default=5, ge=1)
    candidate_pool_size: int | None = Field(default=None, ge=1)
    collection_name: str = DEFAULT_COLLECTION


class QuestionRequest(BaseModel):
    query: str = Field(min_length=1, description="Question to answer.")
    metadata_filter: dict[str, Any] | None = Field(
        default=None,
        description="Optional PGVector metadata filter.",
    )
    top_k: int = Field(default=5, ge=1)
    collection_name: str = DEFAULT_COLLECTION


class DiversifiedQuestionRequest(QuestionRequest):
    candidate_pool_size: int | None = Field(default=None, ge=1)


class SourceResponse(BaseModel):
    citation: int
    distance: float
    content: str
    metadata: dict[str, Any]


class QuestionResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]


class AgentRequest(BaseModel):
    prompt: str = Field(min_length=1, description="Question or instructions.")


class AgentTaskAcceptedResponse(BaseModel):
    task_id: str
    status: str
    status_url: str


class AgentTaskStatusResponse(BaseModel):
    task_id: str
    status: str
    answer: str | None = None
    sources: list[SourceResponse] = Field(default_factory=list)
    error: str | None = None


class SearchResultResponse(BaseModel):
    rank: int
    distance: float
    content: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    results: list[SearchResultResponse]


app = FastAPI(
    title="EDGAR Search and Q&A API",
    description="Search SEC filings and answer questions using retrieved excerpts.",
    version="0.1.0",
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


def _configured_database_url() -> str:
    load_dotenv()
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(
            status_code=503,
            detail="The API is not configured with DATABASE_URL.",
        )
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="The API is not configured with OPENAI_API_KEY.",
        )
    return database_url


def _submit_agent_task(prompt: str) -> str:
    from agent_rag.worker.queue import submit_agent_task

    return submit_agent_task(prompt)


def _get_agent_task_status(task_id: str) -> dict[str, str | None]:
    from agent_rag.worker.queue import get_agent_task_status

    return get_agent_task_status(task_id)


@app.post("/search/diversified", response_model=SearchResponse)
async def search_diversified(request: SearchRequest) -> SearchResponse:
    if not request.query.strip():
        raise HTTPException(
            status_code=422,
            detail="query must not be empty.",
        )
    if (
        request.candidate_pool_size is not None
        and request.candidate_pool_size < request.top_k
    ):
        raise HTTPException(
            status_code=422,
            detail="candidate_pool_size must be at least top_k.",
        )

    database_url = await asyncio.to_thread(_configured_database_url)
    results = await asyncio.to_thread(
        diversified_semantic_search,
        query=request.query,
        database_url=database_url,
        k=request.top_k,
        collection_name=request.collection_name,
        metadata_filter=request.metadata_filter,
        candidate_pool_size=request.candidate_pool_size,
    )
    return SearchResponse(
        results=[
            SearchResultResponse(
                rank=rank,
                distance=distance,
                content=document.page_content,
                metadata=document.metadata,
            )
            for rank, (document, distance) in enumerate(results, start=1)
        ]
    )


@app.post("/questions", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest) -> QuestionResponse:
    if not request.query.strip():
        raise HTTPException(
            status_code=422,
            detail="query must not be empty.",
        )

    database_url = await asyncio.to_thread(_configured_database_url)
    result = await asyncio.to_thread(
        answer_question,
        query=request.query,
        metadata_filter=request.metadata_filter,
        top_k=request.top_k,
        database_url=database_url,
        collection_name=request.collection_name,
    )
    return QuestionResponse(**result)


@app.post(
    "/agent/query",
    response_model=AgentTaskAcceptedResponse,
    status_code=202,
)
async def ask_with_agent(request: AgentRequest) -> AgentTaskAcceptedResponse:
    if not request.prompt.strip():
        raise HTTPException(
            status_code=422,
            detail="prompt must not be empty.",
        )
    await asyncio.to_thread(_configured_database_url)
    try:
        task_id = await asyncio.to_thread(_submit_agent_task, request.prompt)
    except WorkerUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return AgentTaskAcceptedResponse(
        task_id=task_id,
        status="PENDING",
        status_url=f"/agent/tasks/{task_id}",
    )


@app.get(
    "/agent/tasks/{task_id}",
    response_model=AgentTaskStatusResponse,
)
async def get_agent_task(task_id: str) -> AgentTaskStatusResponse:
    try:
        result = await asyncio.to_thread(_get_agent_task_status, task_id)
    except WorkerUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return AgentTaskStatusResponse(**result)


@app.post("/questions/diversified", response_model=QuestionResponse)
async def ask_question_diversified(
    request: DiversifiedQuestionRequest,
) -> QuestionResponse:
    if not request.query.strip():
        raise HTTPException(
            status_code=422,
            detail="query must not be empty.",
        )
    if (
        request.candidate_pool_size is not None
        and request.candidate_pool_size < request.top_k
    ):
        raise HTTPException(
            status_code=422,
            detail="candidate_pool_size must be at least top_k.",
        )

    database_url = await asyncio.to_thread(_configured_database_url)
    result = await asyncio.to_thread(
        answer_question_diversified,
        query=request.query,
        metadata_filter=request.metadata_filter,
        top_k=request.top_k,
        candidate_pool_size=request.candidate_pool_size,
        database_url=database_url,
        collection_name=request.collection_name,
    )
    return QuestionResponse(**result)
