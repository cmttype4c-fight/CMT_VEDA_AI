# CMT Veda AI

A retrieval-augmented (RAG) assistant that answers **only** from the documents
you give it, cites its sources in **masked** form, adjusts answer length
(short/medium/long) on demand, and can format comparisons as a **Markdown table**.

Built to run first on a CPU-only laptop (Asus Zenbook 14), then move to a
GPU cloud box with almost no code changes.

---

## 1. How it works

```
docs/  (your PDF / DOCX / TXT / PPTX files)
   │
   ▼
ingest.py  ──► chunks text ──► embeds chunks (sentence-transformers)
   │                                      │
   ▼                                      ▼
data/faiss.index + metadata.json   (local vector DB, FAISS)

main.py (CLI) / app.py (Streamlit)
   │
   ├─ embed your question
   ├─ retrieve top-k relevant chunks from FAISS
   ├─ build a strict "use ONLY this context" prompt
   ├─ send to LLM (local Ollama OR cloud OpenAI/Anthropic — your choice)
   └─ show answer + masked source tags (e.g. SRC-7f3a2b1c.pdf)
```

Filenames are masked with a salted hash before they're ever shown to the UI
or sent to any LLM (`config.yaml -> masking`). A local, private lookup file
(`data/source_map.local.json`) is created only for your own reference and is
never read by the app or sent anywhere.

---

## 2. Setup (on the Zenbook)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
copy .env.example .env       # Windows: copy, macOS/Linux: cp
```

### Choose your LLM backend in `config.yaml`

- **Local (free, offline, good for the laptop):**
  1. Install [Ollama](https://ollama.com)
  2. With 32GB RAM + Ultra 9, the default `qwen2.5:14b` runs comfortably:
     `ollama pull qwen2.5:14b`
     - Want even better quality (and don't mind slower CPU inference)? Use
       `qwen2.5:32b` instead (~20GB RAM at q4).
     - Want snappier replies instead? Use `llama3.1:8b` or `llama3.2:3b`.
  3. In `config.yaml`, set `llm.backend: "ollama"` and match `ollama.model` to
     whichever you pulled.

- **Cloud (better quality, needs internet + API key):**
  1. Put your key in `.env` (`OPENAI_API_KEY=` or `ANTHROPIC_API_KEY=`)
  2. In `config.yaml`, set `llm.backend: "cloud"` and pick `cloud.provider`

You can switch backends any time — just edit `config.yaml`, nothing else changes.

---

## 3. Add your documents & ingest

1. Drop your `.pdf`, `.docx`, `.txt`, `.pptx` files into `docs/`
2. Build the knowledge base:
   ```bash
   python ingest.py
   ```
   Re-run this any time you add, remove, or change files in `docs/`.

---

## 4. Use it

**CLI:**
```bash
python main.py
# or a one-shot question:
python main.py --query "Compare the two strategies mentioned" --length long --table on
```

Inside the CLI you can type `/short`, `/medium`, `/long`, `/table on|off|auto`, `/exit`.

**Streamlit web app:**
```bash
streamlit run app.py
```
Opens a chat UI in your browser with length/table controls in the sidebar.

---

## 5. Moving to a GPU cloud box later

1. Copy the whole project folder (or just re-clone it) to the cloud instance.
2. Copy your `docs/` folder over (or re-upload documents there) and re-run
   `python ingest.py` — embeddings are cheap and fast to regenerate.
3. In `config.yaml`:
   - Set `embedding.device: "cuda"` for faster ingestion/embedding.
   - Either keep `llm.backend: "cloud"` (simplest), **or**
   - Run Ollama on the GPU box itself with a bigger model
     (e.g. `llama3.1:70b`) for local, high-quality generation.
4. Everything else — `ingest.py`, `main.py`, `app.py`, masking, prompts — is unchanged.

---

## 6. Tuning knobs (all in `config.yaml`)

| Setting | What it does |
|---|---|
| `chunking.chunk_size_words` / `overlap_words` | How documents are split before embedding |
| `retrieval.top_k` | How many chunks are pulled per question |
| `retrieval.min_score` | Similarity floor — raise it to reduce "off-topic" retrieval |
| `masking.style` | `"hash"` (SRC-xxxxxxxx.pdf) or `"partial"` (Fi***rt.pdf) |
| `llm.max_tokens.short/medium/long` | Rough length ceiling per answer size |

---

## 7. Project structure

```
cmt_veda_ai/
├── config.yaml          # all settings live here
├── .env.example          # API key template
├── requirements.txt
├── ingest.py              # build the knowledge base from docs/
├── main.py                # CLI chat
├── app.py                  # Streamlit chat UI
├── docs/                    # <- put your source documents here
├── data/                     # FAISS index + metadata (auto-generated)
└── rag/
    ├── config.py               # loads config.yaml
    ├── loader.py                # pdf/docx/txt/pptx readers
    ├── chunker.py                # text splitting
    ├── masker.py                  # filename masking
    ├── embedder.py                 # sentence-transformers wrapper
    ├── vectorstore.py               # FAISS wrapper
    ├── llm.py                        # local/cloud LLM abstraction
    ├── prompts.py                     # strict grounding + table/length logic
    ├── retriever.py                    # query -> top-k chunks
    └── pipeline.py                      # retriever + prompt + llm glue
```
