import os
from langchain_core.tools import tool
from firecrawl import FirecrawlApp
from core.store import SourceStore

# אתחול אפליקציית Firecrawl מתוך משתני הסביבה
firecrawl_app = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))

def make_web_tools(store: SourceStore):
    
    @tool
    def search_web(query: str) -> str:
        """Search the web for information using Firecrawl to find relevant URLs and snippets."""
        try:
            response = firecrawl_app.search(query=query)
            # Firecrawl מחזיר רשת תוצאות, נארגן אותן בצורה שנוחה לקריאה ל-LLM
            results = response.get("data", [])
            if not results:
                return "No web results found for the query."
            
            formatted = []
            for i, res in enumerate(results, start=1):
                title = res.get("title", "No Title")
                url = res.get("url", "")
                snippet = res.get("description", "")
                formatted.append(f"[{i}] Title: {title}\nURL: {url}\nSnippet: {snippet}")
            return "\n\n".join(formatted)
        except Exception as e:
            return f"Error performing web search: {str(e)}"

    @tool
    def scrape_and_add_url(url: str, source_id: str) -> str:
        """ Scrape content from a specific URL, extract its markdown text, and add it directly to the SourceStore as a new document source. """
        try:
            scrape_result = firecrawl_app.scrape_url(url, params={'formats': ['markdown']})
            content = scrape_result.get("markdown", "")
            if not content:
                return f"Failed to extract content from {url}"
            
            # הוספה אוטומטית ל-Store שלנו כך שה-RAG יוכל לחפש בזה מיד!
            store.add(source_id=source_id, name=url, content=content)
            return f"Successfully scraped and added URL {url} as source '{source_id}'."
        except Exception as e:
            return f"Error scraping URL: {str(e)}"

    return [search_web, scrape_and_add_url]