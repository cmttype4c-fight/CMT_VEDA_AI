from .retriever import Retriever
from .llm import LLMClient
from .prompts import SYSTEM_PROMPT, build_user_prompt, looks_like_comparison


class RAGPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.retriever = Retriever(cfg)
        self.llm = LLMClient(cfg)

    def answer(self, question: str, length: str = "medium", table: str = "auto"):
        """
        length: "short" | "medium" | "long"
        table:  "auto" | "on" | "off"  -> whether to force markdown table formatting
        Returns dict: {answer, sources, chunks_used, grounded}
        """
        chunks = self.retriever.retrieve(question)

        if not chunks:
            return {
                "answer": (
                    "The provided documents do not contain enough information to "
                    "answer this. Try rephrasing, or add a relevant document to the "
                    "docs folder and re-run ingest.py."
                ),
                "sources": [],
                "chunks_used": 0,
                "grounded": False,
            }

        force_table = table == "on" or (table == "auto" and looks_like_comparison(question))

        user_prompt = build_user_prompt(question, chunks, length=length, force_table=force_table)
        max_tokens = self.cfg["llm"]["max_tokens"].get(length, 500)

        answer_text = self.llm.generate(SYSTEM_PROMPT, user_prompt, max_tokens)

        # de-duplicated, ordered list of masked sources actually used
        seen = []
        for c in chunks:
            tag = c["masked_source"]
            if tag not in seen:
                seen.append(tag)

        return {
            "answer": answer_text,
            "sources": seen,
            "chunks_used": len(chunks),
            "grounded": True,
        }
