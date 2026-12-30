from langchain_openai import OpenAIEmbeddings


MODEL_NAME = "text-embedding-3-small"
MODEL_DIMENSION = 1536


def create_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=MODEL_NAME,
        dimensions=MODEL_DIMENSION,
    )
