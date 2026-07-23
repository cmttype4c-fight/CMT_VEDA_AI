"""
CMT Veda AI - app.py (Streamlit)

Run with:  streamlit run app.py
"""

import streamlit as st
from dotenv import load_dotenv

from rag.config import get_config
from rag.pipeline import RAGPipeline
from rag.vectorstore import VectorStore

load_dotenv()

st.set_page_config(page_title="CMT Veda AI", page_icon="🕉️", layout="centered")

st.title("🕉️ CMT Veda AI")
st.caption("Answers are generated only from the documents you've ingested. Sources are shown in masked form.")

cfg = get_config()

# ---------------- sidebar ----------------

with st.sidebar:
    st.header("Settings")

    length = st.radio("Answer length", ["short", "medium", "long"], index=1, horizontal=True)
    table_mode = st.radio(
        "Table formatting",
        ["auto", "on", "off"],
        index=0,
        help="'auto' turns comparisons into a table automatically; 'on' always uses a table.",
    )

    st.divider()
    st.subheader("Knowledge base")

    store_check = VectorStore(cfg["paths"]["data_dir"])
    if store_check.exists():
        store_check.load()
        n_chunks = len(store_check.metadata)
        masked_sources = sorted(set(m["masked_source"] for m in store_check.metadata))
        st.success(f"{n_chunks} chunks indexed from {len(masked_sources)} document(s)")
        with st.expander("Indexed sources (masked)"):
            for s in masked_sources:
                st.text(s)
    else:
        st.warning("No knowledge base found yet. Run `python ingest.py` first.")

    st.divider()
    st.caption(f"LLM backend: **{cfg['llm']['backend']}**")
    if cfg["llm"]["backend"] == "cloud":
        st.caption(f"Provider: {cfg['llm']['cloud']['provider']}")
    else:
        st.caption(f"Model: {cfg['llm']['ollama']['model']}")


# ---------------- pipeline (cached) ----------------

@st.cache_resource(show_spinner=False)
def load_pipeline():
    return RAGPipeline(get_config())


# ---------------- chat state ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

question = st.chat_input("Ask something about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not store_check.exists():
            answer_text = "No knowledge base found yet. Please run `python ingest.py` first."
            sources = []
        else:
            with st.spinner("Reading your documents..."):
                try:
                    pipeline = load_pipeline()
                    result = pipeline.answer(question, length=length, table=table_mode)
                    answer_text = result["answer"]
                    sources = result["sources"]
                except Exception as e:
                    answer_text = f"Something went wrong: {e}"
                    sources = []
        st.markdown(answer_text)
        if sources:
            st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append({"role": "assistant", "content": answer_text, "sources": sources})
