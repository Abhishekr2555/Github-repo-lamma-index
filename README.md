# 🤖 CodeRepo AI

> **Ask anything about any GitHub repository using natural language.**

CodeRepo AI is a Retrieval-Augmented Generation (RAG) system that ingests GitHub repositories or local codebases, indexes them into a vector store, and lets you query them intelligently using AI agents powered by **LlamaIndex**, **ChromaDB**, and **Llama-3.3-70b via Groq**.

---

## 📋 Table of Contents

- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [How It Works (Flow)](#-how-it-works-flow)
- [Step-by-Step Setup](#-step-by-step-setup)
- [API Endpoints](#-api-endpoints)
- [Environment Variables](#-environment-variables)

---

## ✨ Features

- 📥 **Ingest** any GitHub repo (via URL) or local folder
- 🧠 **AI Agent** with multiple retrieval tools (semantic search, metadata filter, keyword search)
- 🔍 **Vector Search** using ChromaDB Cloud with BGE-Large embeddings
- ⚡ **Fast Inference** via Groq's Llama-3.3-70b-versatile model
- 📂 **Source-cited answers** — every answer references the source file
- 🗂️ **Collection management** — multiple repos can be indexed independently

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **API Framework** | FastAPI |
| **LLM** | Llama-3.3-70b-versatile (via Groq) |
| **RAG Framework** | LlamaIndex |
| **Vector Store** | ChromaDB Cloud |
| **Embeddings** | HuggingFace BGE-Large-en-v1.5 / AWS Bedrock Titan |
| **Agent Framework** | PydanticAI |
| **Text Splitting** | LlamaIndex SentenceSplitter |

---

## 📁 Project Structure

```
CodeRepo-AI/
│
├── app/
│   ├── main.py                  # FastAPI app entry point
│   │
│   ├── core/
│   │   ├── config.py            # API keys and config
│   │   └── db.py                # ChromaDB client & vector store setup
│   │
│   ├── model/
│   │   └── schema.py            # Pydantic request/response schemas
│   │
│   ├── routes/
│   │   ├── ingest.py            # POST /api/ingest
│   │   ├── query.py             # POST /api/query
│   │   ├── agent.py             # POST /api/agent
│   │   └── test.py              # GET  /api/test
│   │
│   ├── services/
│   │   ├── ingest_service.py    # Repo loading, chunking & indexing logic
│   │   ├── query_service.py     # Vector search + LLM response generation
│   │   ├── agent_service.py     # PydanticAI agent with tool definitions
│   │   └── test_service.py      # Health / test utilities
│   │
│   └── utils/
│       ├── repo_loader.py       # Clone GitHub repo / prepare local path
│       ├── document_loader.py   # Load files as LlamaIndex documents
│       └── collection_utils.py  # Collection name/map management
│
├── agent_service.py             # Standalone agent with ChromaDB tools
├── chroma_db/                   # Local ChromaDB data (if used)
├── .data/                       # Collection ID mappings
├── requirement.txt
└── README.md
```

---

## 🔄 How It Works (Flow)

### Phase 1 — Ingestion

```
User provides GitHub URL or local path
        │
        ▼
┌─────────────────────┐
│   repo_loader.py    │  ← Clone repo via git or use local path
│   (prepare_repo)    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ document_loader.py  │  ← Load source files as LlamaIndex Documents
│  (load_documents)   │    (supports .py, .md, .json, .txt, etc.)
└─────────┬───────────┘
          │
          ▼
┌──────────────────────────┐
│  SentenceSplitter        │  ← Split documents into chunks
│  chunk_size=1024         │    with 200 token overlap
│  chunk_overlap=200       │
└─────────┬────────────────┘
          │
          ▼
┌──────────────────────────┐
│  Embedding Model         │  ← Convert chunks to vectors
│  (BGE-Large / Bedrock)   │
└─────────┬────────────────┘
          │
          ▼
┌──────────────────────────┐
│  ChromaDB Cloud          │  ← Store vectors in a unique collection
│  (VectorStoreIndex)      │    collection_id = UUID
└──────────────────────────┘
          │
          ▼
    Returns collection_id ✅
```

---

### Phase 2 — Querying (Simple RAG)

```
User sends query + collection_id
        │
        ▼
┌──────────────────────────┐
│   query_service.py       │  ← Load VectorStoreIndex from ChromaDB
└─────────┬────────────────┘
          │
          ▼
┌──────────────────────────┐
│  Semantic Search         │  ← Find top-K similar chunks
│  (similarity_top_k=5)    │
└─────────┬────────────────┘
          │
          ▼
┌──────────────────────────┐
│  Groq LLM                │  ← Generate answer from retrieved context
│  (llama-3.1-8b-instant)  │
└──────────────────────────┘
          │
          ▼
    Returns answer with source citations ✅
```

---

### Phase 3 — Agentic Querying (Advanced RAG)

```
User sends query → Agent decides which tool to use
        │
        ▼
┌─────────────────────────────────────────────┐
│           PydanticAI Agent                  │
│         (llama-3.3-70b-versatile)           │
│                                             │
│  Tools available:                           │
│  ┌─────────────────────────────────────┐    │
│  │ retrieve_documents                  │    │
│  │  → General semantic search          │    │
│  ├─────────────────────────────────────┤    │
│  │ retrieve_by_metadata                │    │
│  │  → Filter by filename / extension   │    │
│  ├─────────────────────────────────────┤    │
│  │ retrieve_by_keywords                │    │
│  │  → Multi-keyword search             │    │
│  ├─────────────────────────────────────┤    │
│  │ get_all_unique_sources              │    │
│  │  → List all indexed files           │    │
│  ├─────────────────────────────────────┤    │
│  │ get_collection_stats                │    │
│  │  → Collection overview              │    │
│  └─────────────────────────────────────┘    │
└─────────────────────────────────────────────┘
          │
          ▼
    Returns detailed, cited answer ✅
```

---

## 🚀 Step-by-Step Setup

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-username/coderepo-ai.git
cd coderepo-ai
```

### Step 2 — Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install fastapi uvicorn python-dotenv
pip install llama-index llama-index-vector-stores-chroma
pip install llama-index-embeddings-huggingface
pip install llama-index-llms-groq
pip install pydantic-ai chromadb
pip install boto3  # Only if using AWS Bedrock embeddings
```

### Step 4 — Set Up Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here   # optional
MONGODB_URI=your_mongodb_uri_here         # optional
```

### Step 5 — Run the Server

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be live at: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

---

## 📡 API Endpoints

### `POST /api/ingest`
Ingest a GitHub repo or local folder into the vector store.

**Request Body:**
```json
{
  "repo_url": "https://github.com/username/repo",
  "local_path": null,
  "exclude_patterns": ["node_modules", "__pycache__"],
  "file_extensions": [".py", ".md", ".json"]
}
```

**Response:**
```json
{
  "status": "success",
  "collection_id": "uuid-string",
  "collection_name": "repo-name",
  "ingested_docs": 42
}
```

---

### `POST /api/query`
Simple RAG query against an indexed collection.

**Request Body:**
```json
{
  "query": "How does authentication work in this project?",
  "top_k": 5,
  "doc_id": "optional-document-id"
}
```

**Response:**
```json
{
  "answer": "Authentication is handled via JWT tokens in auth.py..."
}
```

---

### `POST /api/agent`
Agentic query — the AI decides the best retrieval strategy automatically.

**Request Body:**
```json
{
  "collection_id": "uuid-string",
  "query": "What files are in this repo and what do they do?"
}
```

**Response:**
```json
{
  "answer": "The repository contains the following files..."
}
```

---

## 🔐 Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Groq API key for Llama model inference | ✅ Yes |
| `GOOGLE_API_KEY` | Google API key (optional alternative LLM) | ❌ Optional |
| `MONGODB_URI` | MongoDB Atlas URI for vector search | ❌ Optional |
| `MONGODB_DATABASE` | MongoDB database name | ❌ Optional |
| `MONGODB_COLLECTION` | MongoDB collection name | ❌ Optional |

---

## 📄 License

MIT License — feel free to use, modify and distribute.

---

<p align="center">Built with ❤️ using FastAPI · LlamaIndex · ChromaDB · Groq · PydanticAI</p>
