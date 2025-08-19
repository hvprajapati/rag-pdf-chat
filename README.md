# RAG PDF Q&A (Gemini + Pinecone + Streamlit)

Single-PDF RAG demo:
- Upload 1 PDF
- It’s chunked, embedded (HuggingFace), and stored in Pinecone under a **unique namespace**
- Ask questions → Google Gemini answers grounded by retrieved chunks

## Setup
1) Create and activate your venv  
2) `pip install -r requirements.txt`  
3) Copy `.env.example` to `.env` and fill keys:
