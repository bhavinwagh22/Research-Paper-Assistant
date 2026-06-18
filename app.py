import tempfile
import streamlit as st

from research_backend import (
    build_retriever,
    ask_question
)

st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Research Paper Assistant")

if "retriever" not in st.session_state:
    st.session_state.retriever = None

uploaded_files = st.file_uploader(
    "Upload Research Papers",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Papers"):

    if uploaded_files:

        pdf_paths = []

        for file in uploaded_files:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp:

                tmp.write(file.read())

                pdf_paths.append(tmp.name)

        with st.spinner("Building Vector Store..."):

            st.session_state.retriever = build_retriever(
                pdf_paths
            )

        st.success("Papers Processed!")

question = st.chat_input(
    "Ask about your research papers..."
)

if question:

    if st.session_state.retriever is None:

        st.warning(
            "Upload and process papers first."
        )

    else:

        answer, docs = ask_question(
            question,
            st.session_state.retriever
        )

        st.chat_message("user").write(question)

        st.chat_message("assistant").write(answer)

        with st.expander("Sources"):

            for doc in docs:

                st.write(
                    f"📄 {doc.metadata.get('paper_name')}"
                )

                st.write(
                    f"📖 Page {doc.metadata.get('page')}"
                )

                st.divider()