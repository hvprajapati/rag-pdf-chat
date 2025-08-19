from typing import List, Tuple
from langchain.schema import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY

def answer_with_gemini(context_docs: List[Document], question: str) -> Tuple[str, List[Document]]:
    """Answer using Gemini with retrieved context only."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", google_api_key=GOOGLE_API_KEY, temperature=0)
    context = "\n\n".join(d.page_content for d in context_docs)
    prompt = (
        "You are a helpful assistant. Answer ONLY from the provided context.\n"
        "If not found, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    resp = llm.invoke(prompt)
    return resp.content, context_docs
