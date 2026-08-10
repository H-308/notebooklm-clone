from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_source(text: str, source_name: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """Cuts a source text into smaller chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # יצירת אובייקט Document עם מטא-דאטה של שם המקור
    return splitter.create_documents(
        texts=[text],
        metadatas=[{"source": source_name}]
    )


def format_docs(docs: list[Document]) -> str:
    """Formats a list of retrieved documents into a string readable by the LLM."""
    formatted = []
    for i, doc in enumerate(docs, start=1):
        source_name = doc.metadata.get("source", "unknown")
        formatted.append(f"[{i}] (source: {source_name})\n{doc.page_content}")
    return "\n\n".join(formatted)