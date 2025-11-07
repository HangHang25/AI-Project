# Document Q&A (RAG) Prototype

This is a small prototype that lets users upload documents (PDF, DOCX, PPTX), extracts text, creates embeddings via OpenAI, and answers user questions using RAG (retrieve-and-generate) with source citations.

Important: This is a prototype/in-memory implementation intended for local testing. Replace the vector store with Pinecone/Weaviate for production and add auth, rate limits, virus scanning, and ACL checks.

Quick start

- Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
- Install dependencies and run:

```powershell
npm install
npm start
```

Open http://localhost:3000 in your browser.

Endpoints
- POST /upload (form-data file) — upload and index file
- GET /files — list indexed sources
- POST /query { q } — ask a question; returns answer and matched sources

Notes
- Answers are produced by the OpenAI Chat API using top document chunks as context. The response includes a simple 'SOURCES' listing (file names and chunk indexes).
- Chunking is simple and may need improvements (overlap, metadata, better splitting).

Environment
- OPENAI_API_KEY — required to enable OpenAI embeddings and chat (if using OpenAI provider)
- CHAT_PROVIDER — optional, `openai` (default) or `google` to use Google Vertex AI

- OPENAI_CHAT_MODEL — optional, default `gpt-4` (used when `CHAT_PROVIDER=openai`)

Google / Vertex AI usage
- If you set `CHAT_PROVIDER=google`, the server will try to call Google Vertex AI for embeddings and generation.
- Required env vars for Google:
	- `GOOGLE_PROJECT_ID` — your GCP project id
	- `GOOGLE_LOCATION` — region (default `us-central1`)
	- Set up Application Default Credentials / `GOOGLE_APPLICATION_CREDENTIALS` pointing to a service account JSON that has Vertex AI permissions.

Notes on Google support
- This prototype includes a light adapter that calls Vertex AI's REST endpoints. It requires Vertex AI enabled and service account credentials. Response formats may vary depending on model; adjust `server.js` parsing if needed.

Files
- `server.js` — main server
- `public/index.html` — simple frontend UI
