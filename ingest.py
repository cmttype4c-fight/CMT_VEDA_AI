"""
CMT Veda AI - ingest.py

Reads every supported file in the docs/ folder, chunks it, embeds the
chunks, and builds a local FAISS knowledge base under data/.

Run this whenever you add/remove/change files in docs/:
    python ingest.py
"""

import os
import sys
from tqdm import tqdm

from rag.config import get_config
from rag.loader import load_file, LOADERS
from rag.chunker import chunk_text
from rag.masker import mask_filename
from rag.embedder import embed_texts
from rag.vectorstore import VectorStore


def collect_files(docs_dir: str):
    files = []
    for root, _, filenames in os.walk(docs_dir):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in LOADERS:
                files.append(os.path.join(root, fn))
    return sorted(files)


def main():
    cfg = get_config()
    docs_dir = cfg["paths"]["docs_dir"]
    os.makedirs(docs_dir, exist_ok=True)

    files = collect_files(docs_dir)
    if not files:
        print(f"No supported documents found in: {docs_dir}")
        print(f"Supported types: {', '.join(LOADERS.keys())}")
        sys.exit(1)

    print(f"Found {len(files)} document(s). Building knowledge base...\n")

    mask_style = cfg["masking"]["style"]
    mask_salt = cfg["masking"]["salt"]
    chunk_size = cfg["chunking"]["chunk_size_words"]
    overlap = cfg["chunking"]["overlap_words"]

    all_chunks = []
    all_metadata = []
    source_map = {}  # masked -> original (kept locally only, never shown to LLM/user by default)

    for filepath in files:
        filename = os.path.basename(filepath)
        masked = mask_filename(filename, style=mask_style, salt=mask_salt)
        source_map[masked] = filename

        blocks = load_file(filepath)
        if not blocks:
            print(f"  [skip] {filename} (no extractable text)")
            continue

        file_chunk_count = 0
        for text, unit in blocks:
            for piece in chunk_text(text, chunk_size_words=chunk_size, overlap_words=overlap):
                all_chunks.append(piece)
                all_metadata.append({
                    "text": piece,
                    "masked_source": masked,
                    "unit": unit,
                })
                file_chunk_count += 1

        print(f"  [ok] {filename} -> {masked}  ({file_chunk_count} chunks)")

    if not all_chunks:
        print("\nNo text could be extracted from any document. Nothing to ingest.")
        sys.exit(1)

    print(f"\nEmbedding {len(all_chunks)} chunks...")
    emb_cfg = cfg["embedding"]
    vectors = embed_texts(
        all_chunks,
        model_name=emb_cfg["model_name"],
        device=emb_cfg["device"],
        batch_size=emb_cfg["batch_size"],
    )

    print("Building FAISS index...")
    store = VectorStore(cfg["paths"]["data_dir"])
    store.build(vectors, all_metadata)
    store.save()

    # Save the source map locally (NOT sent to any LLM, NOT shown in the UI by default).
    # Useful only for you, the operator, to look up what a masked tag really is.
    import json
    with open(os.path.join(cfg["paths"]["data_dir"], "source_map.local.json"), "w", encoding="utf-8") as f:
        json.dump(source_map, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Knowledge base saved to: {cfg['paths']['data_dir']}")
    print(f"Documents indexed: {len(files)}  |  Chunks: {len(all_chunks)}")
    print("You can now run:  python main.py   or   streamlit run app.py")


if __name__ == "__main__":
    main()
