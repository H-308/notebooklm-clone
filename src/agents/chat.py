from dataclasses import dataclass

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.tools import tool

from core.store import SourceStore, store
from core.sources import format_docs
from core.tools import make_web_tools

@dataclass
class Answer:
    text: str
    sources: list[str]


MODEL = "anthropic:claude-sonnet-4-6"
SYSTEM_PROMPT = """You are an advanced AI assistant for a notebook of source documents, inspired by NotebookLM.
You have access to local document search tools AND web search/scraping tools via Firecrawl.
When a user asks a question that requires external information or web data:
1. Search the web using strategic queries if needed.
2. Scrape the matching URLs and add them to the store as sources.
3. Search your active sources to retrieve precise passages and answer the user accurately.
Always cite the sources you used when providing your answer."""


def _make_tools(store: SourceStore):
    @tool
    def search_sources(query: str) -> str:
        """Find passages in the active sources that are relevant to a query using semantic search."""
        docs = store.search(query=query)
        if not docs:
            return "No relevant documents found in the active sources."
        return format_docs(docs)

    @tool
    def list_sources() -> str:
        """List all available source documents currently loaded in the notebook."""
        sources = store.list()
        if not sources:
            return "No sources available."
        return "\n".join([f"- ID: {s.id}, Name: {s.name}" for s in sources])

    @tool
    def get_source(source_id: str) -> str:
        """Retrieve the full content of a specific source by its ID."""
        source = store.get(source_id)
        if not source:
            return f"Source with ID '{source_id}' not found."
        return f"Source: {source.name}\n\n{source.content}"

    # ייבוא והוספה של כלי ה-Web מתוך core/tools.py
    web_tools = make_web_tools(store)

    return [search_sources, list_sources, get_source, *web_tools]


def answer(question: str, thread_id: str) -> Answer:
    agent = create_agent(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        tools=_make_tools(store),
    )

    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]}, config=config
    )

    messages = result["messages"]
    text = messages[-1].text

    # איסוף מקורות שהיו בשימוש
    used_sources = list({
        msg.artifact for msg in messages 
        if hasattr(msg, "artifact") and msg.artifact
    })

    return Answer(text=text, sources=used_sources)