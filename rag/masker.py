"""
Masks real source filenames before they are ever shown to the user or
sent to an LLM (including cloud LLMs). Masking is deterministic per file
(same file -> same masked name every run) so citations stay consistent,
but it is not reversible without the salt + original filename.
"""

import hashlib
import os


def _hash_mask(filename: str, salt: str) -> str:
    ext = os.path.splitext(filename)[1].lstrip(".") or "doc"
    digest = hashlib.sha256((salt + filename).encode("utf-8")).hexdigest()[:8]
    return f"SRC-{digest}.{ext}"


def _partial_mask(filename: str) -> str:
    name, ext = os.path.splitext(filename)
    if len(name) <= 4:
        masked = name[0] + "*" * max(len(name) - 1, 1)
    else:
        masked = name[:2] + "*" * (len(name) - 4) + name[-2:]
    return f"{masked}{ext}"


def mask_filename(filename: str, style: str = "hash", salt: str = "") -> str:
    if style == "partial":
        return _partial_mask(filename)
    return _hash_mask(filename, salt)
