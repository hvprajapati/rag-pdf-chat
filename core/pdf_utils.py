from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

def pdf_to_documents(file_path: str) -> List[Document]:
    """Load a PDF into LangChain Document objects."""
    loader = PyPDFLoader(file_path)
    return loader.load()

def minimize_metadata(docs: List[Document]) -> List[Document]:
    """Keep only page_content and source metadata."""
    out = []
    for d in docs:
        src = d.metadata.get("source")
        out.append(Document(page_content=d.page_content, metadata={"source": src}))
    return out

def split_into_chunks(docs: List[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> List[Document]:
    """Split documents into overlapping chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)
