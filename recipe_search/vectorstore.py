"""LangChain building blocks for Pinecone: Embeddings + VectorStores.

Two indexes, same recipes:
  - dense  (meaning):        PineconeEmbeddings       + PineconeVectorStore
  - sparse (exact keywords): PineconeSparseEmbeddings + PineconeSparseVectorStore
Shared by ingest.py (writes) and graph.py (reads), so both sides always use
the same models and indexes.
"""
import time

from langchain_pinecone import (PineconeEmbeddings, PineconeSparseEmbeddings,
                                PineconeSparseVectorStore, PineconeVectorStore)
from pinecone import Pinecone, ServerlessSpec

import config


def _ensure_index(pc: Pinecone, name: str, create_if_missing: bool, **create_kwargs):
    if not pc.has_index(name):
        if not create_if_missing:
            raise RuntimeError(f"Index '{name}' not found. Run: python ingest.py")
        print(f"Creating index '{name}' ...")
        pc.create_index(name=name, spec=ServerlessSpec(cloud=config.CLOUD, region=config.REGION),
                        **create_kwargs)
        while not pc.describe_index(name).status["ready"]:
            time.sleep(2)
    return pc.Index(name)


def get_vectorstore(create_if_missing: bool = False) -> PineconeVectorStore:
    """Dense index: finds recipes with similar MEANING."""
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    index = _ensure_index(pc, config.INDEX_NAME, create_if_missing,
                          dimension=config.EMBED_DIM, metric="cosine")
    return PineconeVectorStore(
        index=index,
        embedding=PineconeEmbeddings(model=config.EMBED_MODEL, pinecone_api_key=config.PINECONE_API_KEY),
        namespace=config.NAMESPACE,
    )


def get_sparse_store(create_if_missing: bool = False) -> PineconeSparseVectorStore:
    """Sparse index: finds recipes containing the same WORDS (like keyword search)."""
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    index = _ensure_index(pc, config.SPARSE_INDEX_NAME, create_if_missing,
                          metric="dotproduct", vector_type="sparse")
    return PineconeSparseVectorStore(
        index=index,
        embedding=PineconeSparseEmbeddings(model=config.SPARSE_EMBED_MODEL,
                                           pinecone_api_key=config.PINECONE_API_KEY),
        namespace=config.NAMESPACE,
    )
