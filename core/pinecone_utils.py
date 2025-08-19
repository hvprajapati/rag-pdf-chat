
import hashlib
from typing import List
from langchain.schema import Document
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from .embeddings import load_embeddings_model
from config import PINECONE_API_KEY, PINECONE_INDEX, PINECONE_CLOUD, PINECONE_REGION

def init_pinecone(index_name: str = PINECONE_INDEX, dimension: int = 384) -> Pinecone:
    """Initialize Pinecone and create index if not exists."""
    pc = Pinecone(api_key=PINECONE_API_KEY)
    existing = pc.list_indexes().names()
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
    return pc

def file_bytes_namespace(file_bytes: bytes) -> str:
    """Namespace per-PDF (using SHA1 hash of bytes)."""
    h = hashlib.sha1(file_bytes).hexdigest()[:10]
    return f"doc_{h}"

def upsert_chunks_to_pinecone(chunks: List[Document], namespace: str) -> PineconeVectorStore:
    """Embed + upsert chunks into Pinecone."""
    embeddings = load_embeddings_model()
    return PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX,
        namespace=namespace
    )

def build_retriever(namespace: str, k: int = 3):
    """Build retriever for given namespace."""
    embeddings = load_embeddings_model()
    store = PineconeVectorStore.from_existing_index(
        index_name=PINECONE_INDEX,
        embedding=embeddings,
        namespace=namespace
    )
    return store.as_retriever(search_kwargs={"k": k})
