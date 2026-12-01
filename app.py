
import io
import os

import streamlit as st
from pypdf import PdfReader

from rag_pipeline import (
    index_document,
    collection,
    answer_question,
    get_indexed_documents,
    delete_document,
    choose_upload_source_id,
    has_readable_content,
)


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")
st.caption("Ask questions about your documents using RAG.")


# --------------------------------------------------
# 2. Initialize session state
# --------------------------------------------------

if "uploaded_sources" not in st.session_state:
    st.session_state.uploaded_sources = set()

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# 3. Extract text from uploaded documents
# --------------------------------------------------


def extract_text(uploaded_file):

    if uploaded_file.name.lower().endswith(".pdf"):

        reader = PdfReader(
            io.BytesIO(uploaded_file.getvalue())
        )

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            page_text = page.extract_text() or ""

            if page_text.strip():
                pages.append(
                    f"[PAGE_NUMBER: {page_number}]\n{page_text}"
                )

        return "\n".join(pages)

    return uploaded_file.getvalue().decode("utf-8-sig")



# --------------------------------------------------
# 4. Display source citations
# --------------------------------------------------


def display_sources(sources):

    if not sources:
        return

    st.markdown("#### 📚 Sources")

    for source in sources:

        filename = source["source"]
        chunk = source["text"]
        chunk_index = source["chunk_index"]
        page_number = source.get("page_number")
        similarity = source["similarity"]

        # Display page number for PDFs.
        if page_number is not None:
            citation = f"Page {page_number}"
        else:
            citation = f"Chunk {chunk_index + 1}"

        with st.expander(
            f"📄 {filename} — {citation}"
        ):

            st.markdown(f"**Source:** {filename}")

            if page_number is not None:
                st.markdown(f"**PDF page:** {page_number}")

            st.markdown(
                f"**Chunk index:** {chunk_index}"
            )

            st.progress(
                max(0.0, min(1.0, similarity)),
                text=f"Similarity: {similarity:.2%}"
            )

            st.markdown("**Retrieved text:**")
            st.write(chunk)

            supported_claims = source.get("supports_claims", [])
            if supported_claims:
                st.markdown("**Supports:**")
                for claim in supported_claims:
                    st.write(claim)


def display_answer(answer, status=None):
    """Render an answer using its saved success or error state."""
    if status in ("ollama_unavailable", "invalid_model_response", "ollama_error"):
        st.error(answer)
    elif status == "unsupported_claims":
        st.warning(answer)
    elif status == "insufficient_evidence":
        st.info(answer)
    else:
        st.markdown(answer)



# --------------------------------------------------
# 5. Sidebar: Document upload and indexing
# --------------------------------------------------

with st.sidebar:

    st.header("Add documents")

    files = st.file_uploader(
        "Upload TXT or PDF files",
        type=["txt", "pdf"],
        accept_multiple_files=True
    )

    if st.button("Index documents", type="primary"):

        if not files:

            st.warning(
                "Please upload at least one file."
            )

        else:

            for uploaded_file in files:

                try:

                    content = extract_text(uploaded_file)

                    if not has_readable_content(content):
                        st.warning(
                            f"No readable text found in {uploaded_file.name}."
                        )
                        continue

                    source_id = choose_upload_source_id(
                        os.path.join("data", uploaded_file.name),
                        content,
                        get_indexed_documents(),
                    )

                    index_document(
                        content=content,
                        source_name=uploaded_file.name,
                        source_id=source_id
                    )

                    st.session_state.uploaded_sources.add(
                        uploaded_file.name
                    )

                    st.success(
                        f"Indexed {uploaded_file.name}"
                    )

                except Exception as error:

                    st.error(
                        f"Could not index {uploaded_file.name}: {error}"
                    )

    st.divider()

    st.subheader("Indexed documents")

    documents = get_indexed_documents()

    if documents:

        for document in documents:

            with st.expander(
                f"📄 {document['name']} "
                f"({document['chunk_count']} chunks)"
            ):

                st.write(
                    f"**Chunks:** {document['chunk_count']}"
                )

                st.caption(document["source_path"])

                if st.button(
                    f"Delete {document['name']}",
                    key=f"delete_{document['source_path']}"
                ):

                    deleted_count = delete_document(
                        document["source_path"]
                    )

                    st.success(
                        f"Deleted {document['name']} "
                        f"and {deleted_count} chunks."
                    )

                    st.rerun()

    else:

        st.caption("No indexed documents found.")

    st.caption(
        f"Total stored chunks: {collection.count()}"
    )


# --------------------------------------------------
# 6. Display previous chat messages
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":
            display_answer(message["content"], message.get("status"))

            display_sources(
                message.get("sources", [])
            )
        else:
            st.markdown(message["content"])


# --------------------------------------------------
# 7. Chat input and answer generation
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):

        if collection.count() == 0:

            result = {
                "answer": "Please upload and index a document first.",
                "sources": [],
                "status": "insufficient_evidence",
            }

        else:

            with st.spinner(
                "Searching your documents..."
            ):

                result = answer_question(
                    question,
                    collection,
                    k=3,
                    similarity_threshold=0.30
                )

        answer = result["answer"]
        sources = result["sources"]

        display_answer(answer, result.get("status"))

        # Display citations
        display_sources(sources)

    # Save answer and citations in chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "status": result.get("status", "ok"),
    })
