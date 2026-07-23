"""Builds the system + user prompt sent to the LLM for every query."""

LENGTH_INSTRUCTIONS = {
    "short": "Answer in 2-4 concise sentences (roughly 60-100 words). Only the core point.",
    "medium": "Answer in 2-4 short paragraphs or a tight bullet list (roughly 150-300 words). "
               "Cover the key points with enough context to be useful.",
    "long": "Answer thoroughly and in depth (roughly 400-700 words), covering nuances, "
            "examples and caveats found in the source material. Use headings or bullet "
            "points where they aid clarity.",
}

SYSTEM_PROMPT = """You are CMT Veda AI, a retrieval-augmented assistant.

Hard rules you must always follow:
1. Use ONLY the information inside the "CONTEXT" block below to answer. Never use
   outside/general knowledge, and never invent facts, numbers, or names.
2. If the context does not contain enough information to answer, say so plainly
   ("The provided documents do not contain enough information to answer this.")
   instead of guessing.
3. Every source you rely on is already labeled with a masked source tag
   (e.g. "SRC-7f3a2b1c.pdf"). When you use information from a source, mention its
   masked tag inline or in a short "Sources:" line at the end. Never invent a tag,
   and never try to reveal, guess, or reconstruct the real filename.
4. If the user asks for a comparison, or the material naturally compares two or more
   things (products, periods, options, entities), format the core of your answer as
   a clean Markdown table with clear column headers, in addition to a one-line
   takeaway before or after the table.
5. Write in clear, natural, well-structured English (or the user's language if they
   asked in another language). Do not just copy-paste raw chunk text; synthesize it
   into a proper answer using good NLP writing.
"""


def build_context_block(chunks):
    """chunks: list of dicts with 'text', 'masked_source', 'unit', 'score'."""
    lines = []
    for c in chunks:
        tag = c["masked_source"]
        unit = c.get("unit", "")
        lines.append(f"[{tag} | {unit}]\n{c['text']}")
    return "\n\n---\n\n".join(lines)


def build_user_prompt(question: str, chunks: list, length: str = "medium", force_table: bool = False):
    length = length if length in LENGTH_INSTRUCTIONS else "medium"
    length_instr = LENGTH_INSTRUCTIONS[length]

    table_instr = (
        "\nThe user explicitly asked for a comparison — you MUST present the main "
        "answer as a Markdown table.\n" if force_table else ""
    )

    context_block = build_context_block(chunks)

    return f"""CONTEXT:
{context_block}

QUESTION:
{question}

INSTRUCTIONS:
- {length_instr}{table_instr}
- Ground every claim in the CONTEXT above and cite masked source tags.
- If nothing relevant is in the CONTEXT, say the documents don't cover it.
"""


def looks_like_comparison(question: str) -> bool:
    q = question.lower()
    triggers = [
        "compare", "comparison", "vs", "versus", "difference between",
        "differences between", "which is better", "table of", "side by side",
    ]
    return any(t in q for t in triggers)
