# 📚 PDF AI ASSISTANT

A production-ready **Multiple-PDF Retrieval-Augmented Generation (RAG)** AI assistant built with Python, Streamlit, LlamaIndex, and Google Gemini. Upload one or more PDF documents, manage your knowledge base, ask follow-up questions in a chat interface, and verify every answer with numbered inline citations and source snippets.

---

## 1. Project Introduction

**PDF AI ASSISTANT** helps you search, understand, and ask questions across multiple PDF documents at once. Instead of manually reading dozens of pages or worrying about an AI making up answers, this application retrieves the exact relevant passages from your PDFs and grounds every Gemini response in those sources with numbered citations such as `[1]` and `[2]`.

---

## 2. What Is RAG (Retrieval-Augmented Generation)?

Large Language Models (LLMs) are trained on general knowledge, not your private PDFs. **Retrieval-Augmented Generation (RAG)** solves this in two steps:

1. **Retrieval:** Your PDFs are split into smaller text chunks, converted into numerical vectors (embeddings), and stored in a vector index. When you ask a question, the app finds the chunks whose meaning is closest to your question.
2. **Generation:** Only those matching chunks are sent to Gemini along with your question. Gemini writes an answer strictly grounded in the retrieved text and cites the exact source numbers.

---

## 3. Main Technologies

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Web Interface** | Streamlit (`1.68.0`) | Interactive dashboard, file uploader, sidebar management, and chat UI |
| **RAG Framework** | LlamaIndex (`0.14.26`) | Document chunking, vector indexing, persistence, and `CitationQueryEngine` |
| **Embeddings** | Google Gemini (`gemini-embedding-001`) | Converts PDF text chunks and questions into semantic vectors |
| **Language Model** | Google Gemini (`gemini-3.5-flash-lite`) | Rewrites follow-up questions and generates grounded answers with citations |
| **PDF Parsing** | PyPDF (`6.21.4`) | Validates PDF headers/encryption and extracts text page by page |
| **Configuration** | python-dotenv (`1.2.4`) | Loads `GOOGLE_API_KEY` safely from `.env` |

---

## 4. Application Architecture

```text
+-------------------+      +---------------------+      +------------------------+
|   Streamlit UI    | ---> |   pdf_processor.py  | ---> |  document_manager.py   |
|     (app.py)      |      |  Validate & extract |      |  Manifest + Incremental|
+-------------------+      |  PDF pages + chunks |      |  VectorStoreIndex I/O  |
         |                 +---------------------+      +------------------------+
         |                                                           |
         v                                                           v
+-------------------+                                   +------------------------+
|   rag_engine.py   | <-------------------------------- |   storage/ (Local)     |
| - Follow-up query |   Loads persisted VectorStoreIndex|   - vector store JSON  |
|   rewriting       |                                   |   - docstore.json      |
| - CitationQuery   |                                   |   - document_manifest  |
|   Engine ([1],[2])|                                   |   - uploaded_pdfs/     |
+-------------------+                                   +------------------------+
```

---

## 5. Project Structure

```text
my_RAG_project/
├── app.py                   # Streamlit web application entry point
├── config.py                # Paths, model settings, API key loader, safe error formatting
├── pdf_processor.py         # PDF validation, text extraction, SHA-256 hashing, chunking
├── document_manager.py      # Persistent storage, duplicate detection, add/remove/rebuild
├── rag_engine.py            # Gemini models, follow-up rewriting, grounded CitationQueryEngine
├── main.py                  # Standalone CLI script to index PDFs in data/
├── requirements.txt         # Exact Python dependencies
├── .env.example             # Template for your local .env file
├── .gitignore               # Protects .env, venv/, storage/, and private PDFs from Git
├── README.md                # Beginner-friendly documentation
├── data/                    # Sample PDF folder
│   └── java_multithreading_sample.pdf
├── storage/                 # Auto-generated local vector store & manifest (ignored by Git)
└── tests/                   # Automated unit & integration tests (mocked Gemini APIs)
    ├── test_config_and_errors.py
    ├── test_pdf_processor.py
    ├── test_document_manager.py
    └── test_rag_engine.py
```

---

## 6. Installation Instructions

1. **Prerequisites:** Install **Python 3.10+** (tested on Python 3.13) and **Git**.
2. **Clone or open the project folder:**
   ```bash
   cd my_RAG_project
   ```

---

## 7. Virtual Environment Setup

Using a virtual environment keeps project packages isolated from your system Python.

### Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 8. Gemini API Key Configuration

1. Get a free or paid API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`:
   - **Windows PowerShell:** `Copy-Item .env.example .env`
   - **macOS / Linux:** `cp .env.example .env`
3. Open `.env` and replace the placeholder with your real key:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key
   ```

> **Security Note:** `.env` is listed in `.gitignore` so your API key is never committed to GitHub. Never paste your API key directly into Python files.

---

## 9. How to Run the Application

Make sure your virtual environment is active, then run:

```bash
streamlit run app.py
```

Your browser will open automatically (usually at `http://localhost:8501`).

### Running Automated Tests
All unit/integration tests mock Gemini API calls so they run fast without spending API quota:

```bash
python -m unittest discover -s tests -v
```

---

## 10. How to Upload and Process PDFs

1. Open the **sidebar** on the left under **1. Upload PDFs**.
2. Drag and drop (or browse) one or more `.pdf` files.
3. Click **⚙️ Process PDFs**.
4. The app will:
   - Validate file type, size (up to 50 MB per file), PDF structure, encryption, and extractable text.
   - Skip exact duplicate PDFs automatically so you do not waste Gemini embedding quota.
   - Split text into overlapping chunks (`chunk_size=512`, `chunk_overlap=64`), generate embeddings with `gemini-embedding-001`, and save everything to `storage/`.
5. Under **2. Uploaded PDFs**, you can view every active PDF, click **🗑️** to remove a single PDF cleanly, **🔄 Rebuild** to recreate the index, or **🧹 Clear All** to reset storage.

---

## 11. How Retrieval and Citations Work

1. **Follow-Up Awareness:** If you have an active conversation and ask a follow-up like *"What are its advantages?"*, the engine rewrites it using recent chat history into a clear standalone search query before searching the index.
2. **Semantic Search:** LlamaIndex retrieves the top-K most relevant PDF chunks (`similarity_top_k`, default `4`).
3. **Numbered Citations:** `CitationQueryEngine` numbers each retrieved source (`Source 1`, `Source 2`, ...) and instructs Gemini to answer **only** from those sources using matching `[1]`, `[2]` references.
4. **Source Verification:** Click **📚 View Retrieved Sources** below any answer to inspect:
   - Source number (`[1]`, `[2]`, ...) and whether it was cited
   - Original PDF filename
   - Page number
   - Similarity score
   - Exact retrieved text

If the uploaded PDFs do not contain the answer, the assistant explicitly tells you instead of guessing.

---

## 12. How Persistent Storage Works

- **Local Development:** Indexed vectors, document chunks (`docstore.json`), uploaded PDF copies (`storage/uploaded_pdfs/`), and `storage/document_manifest.json` are saved in `storage/`. When you restart the app, your knowledge base reloads automatically without re-embedding existing PDFs.
- **Removing a PDF:** Removing a document calls `VectorStoreIndex.delete_ref_doc(..., delete_from_docstore=True)` for all of its page IDs and persists the updated storage immediately—so deleted PDFs cannot leave stale chunks searchable.
- **Corrupted or Missing Storage:** If `storage/` files are missing or damaged, the app catches the error safely and lets you recover with **Rebuild** or re-upload without crashing.

### Important Limitation on Streamlit Community Cloud
Streamlit Community Cloud runs your app inside an **ephemeral container**. Files written to the local `storage/` folder **do not persist permanently** across app sleeps, reboots, or redeployments.

For multi-user or long-term cloud persistence, connect an external managed vector database (such as **Qdrant Cloud**, **Pinecone**, **Supabase pgvector**, or **Chroma Cloud**) and external object storage (such as **AWS S3** or **Google Cloud Storage**).

---

## 13. Common Errors and Solutions

| Error / Symptom | Likely Cause | Solution |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY is not configured` | Missing `.env` locally or missing Secrets in Streamlit Cloud | Create `.env` from `.env.example` or add `GOOGLE_API_KEY` in Streamlit Cloud Secrets |
| `Gemini API quota or rate limit exceeded (HTTP 429)` | Too many requests in a short window or exhausted free-tier quota | Wait 30–60 seconds, process fewer large PDFs at once, or check Google AI Studio quota |
| `Google API key appears invalid or unauthorized` | Wrong or revoked `GOOGLE_API_KEY` | Generate a fresh key in Google AI Studio and update `.env` / Secrets |
| `No extractable text was found` | Scanned / image-only PDF without embedded text | Run OCR (e.g., Adobe Acrobat or `ocrmypdf`) on the PDF before uploading |
| `password-protected` error | Encrypted PDF | Unlock/decrypt the PDF before uploading |
| `Saved vector storage appeared corrupted` | Interrupted write or partial files in `storage/` | Click **🔄 Rebuild** in the sidebar (or **🧹 Clear All** and re-upload) |

---

## 14. Deployment Instructions (Streamlit Community Cloud)

1. Push your repository to **GitHub** (verify `.env` and `storage/` are NOT tracked by Git).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GOOGLE_API_KEY = "your_actual_gemini_api_key"
   ```
5. Click **Deploy**.
6. Remember that uploaded PDFs and `storage/` are session/container-local on Streamlit Community Cloud and will reset when the app container restarts.
