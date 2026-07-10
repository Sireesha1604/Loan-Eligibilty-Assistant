"""LLM and embeddings factory.

The chat model is served by an OpenAI-compatible gateway (Claude models),
so we use `ChatOpenAI` with a custom `base_url`. Embeddings run locally via
HuggingFace sentence-transformers, requiring no additional API access.
"""
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

import config


def get_llm(temperature: float | None = None) -> ChatOpenAI:
    """Return a chat model pointed at the configured OpenAI-compatible gateway."""
    if not config.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        timeout=60,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached local embeddings model (downloaded once on first use)."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
