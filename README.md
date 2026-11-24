# 🧠 RAG Document Intelligence Platform (MERN Stack + LangGraph Architecture)

A modular, production-ready **Retrieval-Augmented Generation (RAG)** application built with **Node.js, Express, MongoDB (In-Memory), and the Google Gemini API**, designed around **LangChain and LangGraph** patterns.

---

## 📚 Where is the RAG Logic? (Architecture Map)

Every RAG concept has its own dedicated, clean module inside `server/src/`:

```
server/src/
├── loaders/                                # 📥 Document Ingestion
│   ├── pdfLoader.js                        # PDF parsing (pdf-parse) & page metadata extraction
│   ├── webLoader.js                        # Web scraper (cheerio & axios) with HTML sanitization
│   ├── textLoader.js                       # Plain text & buffer loader
│   └── index.js
│
├── splitters/                              # ✂️ Chunking & Splitting
│   ├── recursiveTextSplitter.js            # LangChain-style RecursiveCharacterTextSplitter
│   │                                       # (hierarchical delimiters, chunkSize: 500, overlap: 50)
│   └── index.js
│
├── embeddings/                             # 🧬 Vector Embeddings
│   ├── geminiEmbeddings.js                 # Gemini gemini-embedding-001 (768-dimensional dense vectors)
│   │                                       # with batch embedding & cosine distance calculation
│   └── index.js
│
├── vectorstore/                            # 🗄️ Vector Storage & Search
│   ├── vectorStore.js                      # Cosine Similarity Search: (A·B)/(||A||*||B||)
│   │                                       # with hybrid lexical keyword overlap boosting
│   └── index.js
│
├── rag/                                    # 🔄 LangGraph StateGraph & Prompts
│   ├── ragGraph.js                         # State machine: RETRIEVE -> GRADE -> GENERATE -> GUARDRAIL
│   ├── prompts.js                          # Strict context-conditioning & citation prompts
│   ├── summarizer.js                       # Map-reduce executive document summarizer
│   └── index.js
│
├── models/                                 # 💾 Data Models
│   ├── Document.js                         # In-memory document and vector chunk storage
│   └── ChatHistory.js                      # Multi-turn conversation history
│
├── routes/                                 # 🌐 Express REST Endpoints
│   └── api.js                              # /upload/file, /upload/text, /query, /summarize
│
└── index.js                                # Express server entrypoint & static UI hosting
```

---

## 🔄 The LangGraph RAG Workflow

When a query is submitted to `POST /api/query`, it triggers the `RAGStateGraph`:

```
               ┌────────────────────────┐
               │         START          │
               └───────────┬────────────┘
                           ▼
               ┌────────────────────────┐
               │    1. RETRIEVE NODE    │  <-- Query VectorStore using Cosine
               └───────────┬────────────┘      Similarity & Hybrid Search
                           ▼
               ┌────────────────────────┐
               │2. GRADE DOCUMENTS NODE │  <-- Filter chunks below relevance
               └───────────┬────────────┘      threshold (min 40%)
                           ▼
               ┌────────────────────────┐
               │ 3. GENERATE ANSWER NODE│  <-- Prompt Gemini 2.5 Flash strictly
               └───────────┬────────────┘      conditioned on context + citations
                           ▼
               ┌────────────────────────┐
               │ 4. GUARDRAIL CHECK NODE│  <-- Anti-hallucination check: verifies
               └───────────┬────────────┘      grounding or triggers "Not Found"
                           ▼
               ┌────────────────────────┐
               │          END           │
               └────────────────────────┘
```

The UI displays the full **LangGraph Execution Trace** and retrieved source snippets for each response.

---

## ⚡ Quick Start

### 1. Install Dependencies
```bash
cd server
npm install
```

### 2. Configure Environment
Copy `.env.example` to `.env` inside `server/`:
```bash
cp .env.example .env
```
Inside `server/.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
PORT=8080
```

### 3. Start the Server
```powershell
# From the server folder:
$env:PORT="8080"; node src/index.js
```
Open **[http://localhost:8080](http://localhost:8080)** in your browser.

---

## 🧪 Run Automated Benchmark Evaluation

Test the full modular RAG pipeline against an automated 8-question benchmark on a 16-page technical handbook:
```powershell
cd server
node run_eval.mjs
```
Expected output: **8/8 Passed (100% Accuracy)**.

---

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/upload/file` | `POST` | Ingests PDF or text files via `PDFLoader` & `RecursiveCharacterTextSplitter` |
| `/api/upload/text` | `POST` | Ingests web URLs via `WebLoader` or raw strings |
| `/api/query` | `POST` | Runs the `RAGStateGraph` (RETRIEVE -> GRADE -> GENERATE -> GUARDRAIL) |
| `/api/summarize/:documentId` | `POST` | Generates executive summary via `DocumentSummarizer` |
| `/api/documents` | `GET` | Lists all indexed documents and chunk statistics |
| `/api/documents/:documentId` | `DELETE` | Removes a document from the vector store |
| `/api/chat-history` | `GET` | Fetches session conversation logs |
| `/api/health` | `GET` | System health check & architecture metadata |

---

## 📄 License
MIT
