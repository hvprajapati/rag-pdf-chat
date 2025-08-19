from langchain.embeddings import HuggingFaceEmbeddings

def load_embeddings_model() -> HuggingFaceEmbeddings:
    """Load HuggingFace embedding model (MiniLM)."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
