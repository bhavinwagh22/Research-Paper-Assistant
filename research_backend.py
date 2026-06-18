import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

chat_history = []

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3
)

prompt = PromptTemplate(
    template="""
You are an expert AI Research Assistant.

Conversation History:
{history}

Context:
{context}

Question:
{question}

Answer the question only from the provided context.
""",
    input_variables=["history", "context", "question"]
)

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

def build_retriever(pdf_paths):

    documents = []

    for pdf in pdf_paths:

        loader = PyPDFLoader(pdf)

        docs = loader.load()

        for i, doc in enumerate(docs):
            doc.metadata["page"] = i + 1
            doc.metadata["paper_name"] = pdf

        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

def ask_question(question, retriever):

    docs = retriever.invoke(question)

    context = format_docs(docs)

    history = "\n".join(
        f"{msg['role']}: {msg['content']}"
        for msg in chat_history
    )

    final_prompt = prompt.format(
        history=history,
        context=context,
        question=question
    )

    response = llm.invoke(final_prompt)

    chat_history.append(
        {
            "role": "user",
            "content": question
        }
    )

    chat_history.append(
        {
            "role": "assistant",
            "content": response.content
        }
    )

    return response.content, docs