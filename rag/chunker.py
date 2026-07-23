"""Splits a block of text into overlapping word-based chunks."""


def chunk_text(text: str, chunk_size_words: int = 300, overlap_words: int = 60):
    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size_words:
        return [text.strip()]

    step = max(chunk_size_words - overlap_words, 1)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size_words]
        if not piece:
            break
        chunks.append(" ".join(piece).strip())
        if start + chunk_size_words >= len(words):
            break
    return chunks
