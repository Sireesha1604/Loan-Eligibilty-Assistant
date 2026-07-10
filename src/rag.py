"""Feature 1: Loan Policy Q&A (RAG).

Pipeline: Document Loader -> Text Splitter -> Embeddings -> FAISS Vector Store
-> RetrievalQA Chain.
"""
import os
from pathlib import Path
from typing import List

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from src.llm import get_embeddings, get_llm

SUPPORTED_EXTS = {".pdf", ".txt", ".md"}

RAG_PROMPT = PromptTemplate(
    template=(
        "You are a helpful bank loan assistant. Use ONLY the following policy "
        "context to answer the customer's question. If the answer is not in the "
        "context, say you don't have that information in the policy documents.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer clearly and concisely:"
    ),
    input_variables=["context", "question"],
)


def _load_single(path: Path) -> List[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(str(path)).load()
    if ext in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    return []


def load_documents(policy_dir: str) -> List[Document]:
    """Load all supported policy documents from a directory."""
    docs: List[Document] = []
    directory = Path(policy_dir)
    if not directory.exists():
        return docs
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
            docs.extend(_load_single(path))
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(policy_dir: str | None = None, persist: bool = True) -> FAISS:
    """Build a FAISS vector store from the policy documents."""
    policy_dir = policy_dir or config.POLICY_DIR
    docs = load_documents(policy_dir)
    if not docs:
        raise FileNotFoundError(
            f"No policy documents found in '{policy_dir}'. "
            "Add PDF/TXT/MD files and rebuild the index."
        )
    chunks = split_documents(docs)
    vs = FAISS.from_documents(chunks, get_embeddings())
    if persist:
        os.makedirs(config.VECTORSTORE_DIR, exist_ok=True)
        vs.save_local(config.VECTORSTORE_DIR)
    return vs


def load_vectorstore() -> FAISS | None:
    """Load a previously persisted FAISS index, if present."""
    index_file = Path(config.VECTORSTORE_DIR) / "index.faiss"
    if not index_file.exists():
        return None
    return FAISS.load_local(
        config.VECTORSTORE_DIR,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def get_vectorstore(rebuild: bool = False) -> FAISS:
    """Return a ready-to-use vector store, building/persisting it if needed."""
    if not rebuild:
        existing = load_vectorstore()
        if existing is not None:
            return existing
    return build_vectorstore()


def get_retrieval_qa(vectorstore: FAISS | None = None) -> RetrievalQA:
    """Build the RetrievalQA chain used to answer policy questions."""
    vs = vectorstore or get_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": 4})
    return RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )


def answer_policy_question(question: str) -> str:
    """Convenience helper: answer a single policy question via RAG."""
    qa = get_retrieval_qa()
    result = qa.invoke({"query": question})
    return result["result"]
