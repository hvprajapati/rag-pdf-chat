import streamlit as st
from core.pdf_utils import pdf_to_documents, minimize_metadata, split_into_chunks
from core.pinecone_utils import init_pinecone, file_bytes_namespace, upsert_chunks_to_pinecone, build_retriever
from core.qa_engine import answer_with_gemini

# Streamlit setup
st.set_page_config(page_title="📄 RAG PDF QA", page_icon="📄")
st.title("📄 RAG-based PDF Question Answering")
st.caption("Upload a PDF → stored in Pinecone → Ask any question about it!")

# Init Pinecone
pc = init_pinecone()

uploaded = st.file_uploader("Upload a PDF:", type=["pdf"])

if uploaded:
    file_bytes = uploaded.read()
    with open("uploaded.pdf", "wb") as f:
        f.write(file_bytes)

    ns = file_bytes_namespace(file_bytes)
    st.success(f"✅ File uploaded (Namespace: {ns})")

    # Parse & chunk
    with st.spinner("Processing PDF..."):
        docs = pdf_to_documents("uploaded.pdf")
        mini = minimize_metadata(docs)
        chunks = split_into_chunks(mini)

    st.write(f"📄 Pages: {len(docs)} • 🔹 Chunks: {len(chunks)}")

    # Embed & upsert
    with st.spinner("Embedding and storing..."):
        upsert_chunks_to_pinecone(chunks, ns)
    st.success("✅ Stored in Pinecone")

    st.session_state["namespace"] = ns

if "namespace" in st.session_state:
    q = st.text_input("Ask a question about the PDF:")
    if q:
        with st.spinner("Retrieving + answering..."):
            retriever = build_retriever(st.session_state["namespace"], k=4)
            docs = retriever.get_relevant_documents(q)
            ans, sources = answer_with_gemini(docs, q)

        st.subheader("🤖 Answer")
        st.write(ans)

        with st.expander("🔎 Sources"):
            for i, d in enumerate(sources, 1):
                st.markdown(f"**{i}.** {d.page_content[:300]}...")
