<p align="center">
  <img src="static/logo.jpg" alt="Self-Healing RAG Logo" width="240">
</p>

# Self-Healing RAG Pipeline

A robust Retrieval-Augmented Generation (RAG) system built with LangGraph, LangChain, and ChromaDB. 

Unlike standard RAG pipelines, this system includes a "critic" loop that evaluates its own retrieved documents and generated answers. If the retrieved documents aren't relevant, or the generated answer hallucinates/doesn't address the query, the system automatically reformulates the query and retries until it finds a valid answer or safely degrades to a fallback response.

## Features
- **Workflow**: LangGraph self-healing critic loop (evaluates document relevance and rewrites queries if needed).
- **Hallucination Detection**: Grades LLM answers against retrieved facts to prevent hallucinated responses.
- **LLM**: Gemini 3.5 Flash Lite for generation and logic grading.
- **Embeddings**: HuggingFace Sentence Transformers (runs fully local).
- **Vector DB**: ChromaDB for local, easy-to-manage document embeddings.
- **Multiple Document Types**: Supports `.txt`, `.pdf`, and `.md` ingestion out of the box.
- **Source Citations**: LLM includes source document names and chunk indexes in its answers.

## Setup Instructions

1. **Install Dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   pip install -r requirements.txt
   ```

2. **Environment Variables**
   Rename `.env.example` to `.env` and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

3. **Add Sample Data**
   Place any `.txt`, `.pdf`, or `.md` files in the `data/` directory. (A sample text file is provided).

4. **Ingest Documents**
   Run the ingestion script to chunk and embed your data into ChromaDB:
   ```bash
   python main.py --ingest
   ```

5. **Query the System**
   Ask a question to see the self-healing pipeline in action:
   ```bash
   python main.py --query "What is the main topic of the sample document?"
   ```

## Web UI (recommended)

```bash
uvicorn api:app --reload --port 8000
# open http://localhost:8000
```

- Upload `.pdf` / `.txt` / `.md` files, click **Index documents**, then ask questions.
- The right-hand **Pipeline inspector** streams every graph step live (retrieve, grade, generate, verify, rewrite, fallback), including retrieved chunks and rewritten queries.
- Answers show a status badge (Verified / Self-healed / No grounded answer) and expandable sources.
- API: `GET /api/status`, `GET /api/documents`, `POST /api/upload`, `DELETE /api/documents/{name}`, `POST /api/ingest`, `POST /api/query/stream` (SSE).

## Workflow Architecture

```
START
  ↓
retrieve
  ↓
grade_documents
  ↓
if relevant → generate
if not relevant → rewrite_query
  ↓
generate
  ↓
grade_answer
  ↓
if good → END
if bad and retry_count < max → rewrite_query
if bad and retry_count >= max → fallback_response → END
```
