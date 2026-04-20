# Advanced RAG Chatbot

A Streamlit app for asking questions over one or more PDF files using a local RAG pipeline.

It combines:

- PDF extraction with PyMuPDF
- chunking + embeddings with LangChain and Hugging Face (`intfloat/e5-small`)
- FAISS vector search
- local LLM inference through Ollama

## What this project does well

- Upload and process multiple PDFs in one run
- Build a local FAISS index and reuse it
- Show source snippets with each answer
- Track processing stats (time, chunks, chunks/sec)
- Export chat history and processing stats as JSON

## Tech stack

- Python, Streamlit
- LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`)
- PyTorch (uses CUDA automatically when available)
- FAISS
- Ollama (`mistral:7b-instruct` expected by backend)

## Quick start

### 1) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Install and run Ollama

```bash
ollama pull mistral
ollama pull mistral:7b-instruct
ollama serve
```

### 4) Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501.

## How the pipeline works

1. PDFs are uploaded from the UI in `app.py`.
2. `create_rag_system(...)` in `rag_backend.py` processes files:
   - load PDF pages with `PyMuPDFLoader`
   - split into chunks with `RecursiveCharacterTextSplitter`
   - embed and index chunks into FAISS
3. Index + metadata are saved in `faiss_index/`.
4. Queries are answered with `RetrievalQA` using Ollama + retrieved context.
5. Answers, confidence estimate, and source docs are shown in the UI.

## Main files

- `app.py`: Streamlit interface, upload flow, progress UI, chat, exports
- `rag_backend.py`: GPU checks, PDF processing, embeddings, FAISS lifecycle, RAG chain
- `requirements.txt`: runtime and dev dependencies

## Runtime artifacts

- `faiss_index/`: persisted FAISS index + `metadata.json`
- `embedding_cache/`: optional pickle cache for embedding batches

If results look stale, use the app’s **Clear All Data** action or remove these folders.

## Important configuration

`ProcessingConfig` in `rag_backend.py`:

- `chunk_size` (default `500`)
- `chunk_overlap` (default `50`)
- `max_workers` (default CPU count)
- `batch_size` (default `100`)
- `embedding_model` (default `intfloat/e5-small`)
- `index_dir` (default `faiss_index`)

Tip: if you hit memory issues, reduce `batch_size` and `max_workers` first.

## Common issues

- **“Cannot connect to Ollama”**: make sure `ollama serve` is running.
- **Model not found**: pull the model used by backend (`mistral:7b-instruct`).
- **Slow processing**: verify CUDA with `nvidia-smi`; GPU is auto-used when available.
- **No index found on reload**: process documents once to create `faiss_index/`.

## License

MIT. See [LICENSE](LICENSE).
