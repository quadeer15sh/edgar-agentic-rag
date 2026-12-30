from langchain_core.embeddings import Embeddings
from langchain_postgres.vectorstores import PGVector
from sqlalchemy.engine import Engine

from agent_rag.retrieval.embeddings import MODEL_DIMENSION


def create_vector_store(
    embeddings: Embeddings,
    collection_name: str,
    connection: str | Engine,
    create_extension: bool = True,
) -> PGVector:
    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=connection,
        embedding_length=MODEL_DIMENSION,
        create_extension=create_extension,
        use_jsonb=True,
    )
