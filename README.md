# 🔍 RAGIndex — Offline-First Document Q&A System

> AI-powered document Q&A using Groq (Llama 3.1), Redis Cloud, HuggingFace embeddings, and Streamlit.  
> **100% free cloud deployment. No GPU. No local RAM requirements.**

---

## 🏗️ Architecture

```
User Question
     │
     ▼
Streamlit UI (Streamlit Cloud — free)
     │
     ├──► HuggingFace Inference API ──► Embed question (bge-base-en-v1.5)
     │                                        │
     │                                        ▼
     ├──► Redis Cloud ──────────────► Vector similarity search (top-5 chunks)
     │                                        │
     │                                        ▼
     └──► Groq API ────────────────► Llama 3.1 8B generates answer
                                              │
                                              ▼
                                    Answer + Source Citations
```

---

## 🆓 Free Cloud Services Used

| Service | Purpose | Free Tier |
|---|---|---|
| [Groq](https://console.groq.com) | LLM (Llama 3.1 8B) | 14,400 req/day |
| [Redis Cloud](https://redis.io/try-free) | Vector store | 30MB storage |
| [HuggingFace](https://huggingface.co) | Embeddings API | 1,000 req/day |
| [Streamlit Cloud](https://share.streamlit.io) | App hosting | Free |

---

## 🚀 Deployment Guide

### Step 1 — Get Free API Keys

**Groq (LLM):**
1. Go to https://console.groq.com
2. Sign up → API Keys → Create key
3. Copy: `gsk_xxxxxxxx`

**Redis Cloud (Vector DB):**
1. Go to https://redis.io/try-free
2. Create free database
3. Copy connection string: `redis://default:password@host:port`

**HuggingFace (Embeddings):**
1. Go to https://huggingface.co/settings/tokens
2. New token → Read access
3. Copy: `hf_xxxxxxxx`

---

### Step 2 — Set Up GitHub Repository

```bash
git clone https://github.com/yourusername/ragindex
cd ragindex
git add .
git commit -m "Initial RAGIndex setup"
git push origin main
```

> ⚠️ Make sure `.env` and `.streamlit/secrets.toml` are in `.gitignore` — never commit API keys!

---

### Step 3 — Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io
2. Click **New app**
3. Connect your GitHub repo
4. Set **Main file path**: `app/main.py`
5. Click **Advanced settings** → **Secrets**
6. Paste your secrets:

```toml
GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxxxxxxxxxx"
LLM_MODEL = "llama-3.1-8b-instant"
REDIS_URL = "redis://default:password@host.redis.cloud:12345"
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxx"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
TOP_K = "5"
CHUNK_SIZE = "512"
CHUNK_OVERLAP = "64"
```

7. Click **Deploy** — your app is live in ~2 minutes!

---

### Step 4 — Local Development (Optional)

```bash
# Clone repo
git clone https://github.com/yourusername/ragindex
cd ragindex

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install system dependencies (for OCR)
# Ubuntu/Debian:
sudo apt-get install tesseract-ocr poppler-utils

# macOS:
brew install tesseract poppler

# Copy and fill environment
cp .env.example .env
# Edit .env with your API keys

# Run app
streamlit run app/main.py
```

---

## 📁 Project Structure

```
ragindex/
├── app/
│   ├── main.py                   # Streamlit entry point
│   ├── pages/
│   │   ├── chat.py               # Chat interface + RAG pipeline
│   │   └── upload.py             # Document upload + indexing UI
│   └── components/
│       └── sidebar.py            # Document list + settings
│
├── core/
│   ├── config.py                 # Settings (env + Streamlit secrets)
│   ├── ingestion/
│   │   ├── loader.py             # PDF/DOCX/TXT loader
│   │   ├── ocr.py                # Tesseract OCR fallback
│   │   ├── chunker.py            # Semantic chunking
│   │   ├── deduplicator.py       # Hash-based dedup
│   │   └── metadata.py           # Metadata tagging
│   ├── embeddings/
│   │   └── embedder.py           # HuggingFace Inference API
│   ├── vectorstore/
│   │   └── redis_store.py        # Redis Cloud vector store
│   ├── llm/
│   │   └── groq_client.py        # Groq Llama 3.1 client
│   └── retrieval/
│       └── retriever.py          # Query engine (retriever + LLM)
│
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_e2e.py
│
├── data/
│   ├── uploads/                  # Uploaded documents
│   └── processed/                # Post-processed docs
│
├── .streamlit/
│   ├── config.toml               # Streamlit theme + server config
│   └── secrets.toml.example      # Secrets template
│
├── .env.example                  # Environment template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔄 How It Works

### Document Ingestion
```
Upload File (PDF/DOCX/TXT)
    → loader.py     : Extract text (OCR fallback for scanned PDFs)
    → chunker.py    : Semantic chunking (splits at topic boundaries)
    → deduplicator  : Remove duplicate chunks (MD5 hash)
    → metadata.py   : Tag filename, page, type, timestamp
    → embedder.py   : HuggingFace API → 768-dim vectors
    → redis_store   : Store vectors + text + metadata in Redis Cloud
```

### Question Answering
```
User Question
    → embedder.py   : Embed question → vector
    → redis_store   : Cosine similarity search → top-5 chunks
    → groq_client   : Build prompt → Llama 3.1 generates answer
    → chat.py       : Display answer + source citations
```

---

## 🧪 Running Tests

```bash
# Install test dependencies
pip install pytest pytest-mock

# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_ingestion.py -v
pytest tests/test_e2e.py -v
```

---

## 🛠️ Configuration

| Variable | Description | Default |
|---|---|---|
| `GROQ_API_KEY` | Groq API key | Required |
| `LLM_MODEL` | Groq model name | `llama-3.1-8b-instant` |
| `REDIS_URL` | Redis connection string | Required |
| `HF_TOKEN` | HuggingFace token | Required |
| `EMBED_MODEL` | Embedding model | `BAAI/bge-base-en-v1.5` |
| `TOP_K` | Chunks retrieved per query | `5` |
| `CHUNK_SIZE` | Max tokens per chunk | `512` |
| `CHUNK_OVERLAP` | Overlap between chunks | `64` |

---

## 📈 Scaling Beyond Free Tier

| Need | Solution |
|---|---|
| More LLM requests | Upgrade Groq plan or switch to OpenRouter |
| More vector storage | Upgrade Redis Cloud or use Pinecone |
| Better embeddings | Use `bge-large-en-v1.5` (1024 dims) |
| Faster answers | Switch to `llama-3.3-70b-versatile` |
| Full privacy | Self-host Ollama + Redis on a VPS |

---

## 📄 License

MIT License — free to use, modify, and distribute.
