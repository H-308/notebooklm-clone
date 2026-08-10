from dataclasses import dataclass, field
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_cohere import CohereEmbeddings

from core.sources import chunk_source


@dataclass
class Source:
    id: str
    name: str
    content: str


@dataclass
class SourceStore:
    sources: dict[str, Source] = field(default_factory=dict)
    vector_store: InMemoryVectorStore = field(
        default_factory=lambda: InMemoryVectorStore(CohereEmbeddings(model="embed-english-v3.0"))
    )

    def add(self, source_id: str, name: str, content: str):
        """Adds a source, chunks it, embeds it, and stores it in the vector store."""
        source = Source(id=source_id, name=name, content=content)
        self.sources[source_id] = source

        # חיתוך הטקסט ל-chunks
        docs = chunk_source(content, name)
        
        # הוספה ל-Vector Store (המחלקה תדאג לבצע Embedding אוטומטי בעזרת ה-embeddings שהוגדרו)
        self.vector_store.add_documents(docs)

    def remove(self, source_id: str):
        """Removes a source by its ID."""
        if source_id in self.sources:
            source = self.sources[source_id]
            # הסרת ה-documents מתוך ה-vector_store בהתאם לשם המקור במטא-דאטה
            # (ב-InMemoryVectorStore ניתן למחוק לפי IDs או לסנן לפי מטא-דאטה במידת הצורך)
            docs_to_delete = [
                doc_id for doc_id, doc in self.vector_store.store.items()
                if doc.metadata.get("source") == source.name
            ]
            if docs_to_delete:
                self.vector_store.delete(docs_to_delete)
            
            del self.sources[source_id]

    def search(self, query: str, k: int = 4) -> list[Document]:
        """Performs semantic search on the vector store."""
        return self.vector_store.similarity_search(query, k=k)

    def list(self) -> list[Source]:
        """Returns all available sources."""
        return list(self.sources.values())

    def get(self, source_id: str) -> Source | None:
        """Retrieves a specific source by its ID."""
        return self.sources.get(source_id)


# מופע גלובלי משותף לאפליקציה
store = SourceStore()