# 📓 NotebookLM Clone with LangChain & Firecrawl

A fully functional, AI-powered notebook application inspired by Google's **NotebookLM**, built using **LangChain**, **LangGraph**, and **Firecrawl**.

This project implements an autonomous AI agent capable of performing local **RAG** (Retrieval-Augmented Generation) on uploaded user documents, alongside live web search and content scraping capabilities.

---

## 🚀 Key Features
* **AI Chat Agent:** Powered by Anthropic (Claude) with conversation memory and state management via LangGraph's Checkpointer.
* **Local Semantic RAG:** Document chunking (`RecursiveCharacterTextSplitter`), embedding generation (Cohere), and vector search using an in-memory vector store.
* **Web Search & Scraping:** Integrated with **Firecrawl** to search the web, scrape clean markdown content from URLs, and dynamically index them into the local vector store as active sources.

---

## 🛠️ Tech Stack
* **Python** & **FastAPI** (Backend API)
* **LangChain** & **LangGraph** (Agents, Tools, Memory)
* **Cohere Embeddings**
* **Firecrawl** (Web Search & Scraping)
* **Web Frontend** (Static client served locally)

---

## ⚙️ Installation & Setup

### 1. Clone the Repository & Install Dependencies
Make sure you have `uv` installed, then run:
```bash
uv sync
```
### 2. Configure Environment Variables
Copy the example environment file and fill in your API keys:

Bash
cp .env.example .env
Open the .env file and provide your required API keys:

Anthropic API Key

Cohere API Key

Firecrawl API Key (FIRECRAWL_API_KEY)

### 3. Run the Application
Start the server and launch the web interface:

Bash
uv run notebooklm-serve

Open the provided local URL in your browser, upload your sources, and start interacting with your intelligent notebook agent!
