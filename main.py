"""
CMT Veda AI - main.py (CLI)

Interactive terminal chat over your documents.

Usage:
    python main.py
    python main.py --query "Compare X and Y" --length long --table on
"""

import argparse
from dotenv import load_dotenv

from rag.config import get_config
from rag.pipeline import RAGPipeline

load_dotenv()

BANNER = r"""
=====================================================
   CMT Veda AI  -  Retrieval Augmented Assistant
=====================================================
Answers are generated ONLY from the documents you put
in the docs/ folder. Sources are shown in masked form.

Commands:
  /short /medium /long   -> change answer length
  /table on|off|auto     -> force / stop / auto table formatting
  /exit                  -> quit
=====================================================
"""


def print_answer(result: dict):
    print("\n" + result["answer"].strip() + "\n")
    if result["sources"]:
        print("Sources: " + ", ".join(result["sources"]))
    print("-" * 55)


def run_single_query(pipeline, query, length, table):
    result = pipeline.answer(query, length=length, table=table)
    print_answer(result)


def run_interactive(pipeline):
    length = "medium"
    table = "auto"
    print(BANNER)
    print(f"[settings] length={length}  table={table}\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not query:
            continue
        if query.lower() in ("/exit", "/quit"):
            print("Bye.")
            break
        if query.lower() in ("/short", "/medium", "/long"):
            length = query.lower().lstrip("/")
            print(f"[settings] length={length}")
            continue
        if query.lower().startswith("/table"):
            parts = query.split()
            table = parts[1] if len(parts) > 1 else "auto"
            print(f"[settings] table={table}")
            continue

        result = pipeline.answer(query, length=length, table=table)
        print_answer(result)


def main():
    parser = argparse.ArgumentParser(description="CMT Veda AI - CLI")
    parser.add_argument("--query", type=str, default=None, help="Ask a single question and exit")
    parser.add_argument("--length", type=str, default="medium", choices=["short", "medium", "long"])
    parser.add_argument("--table", type=str, default="auto", choices=["auto", "on", "off"])
    args = parser.parse_args()

    cfg = get_config()
    pipeline = RAGPipeline(cfg)

    if args.query:
        run_single_query(pipeline, args.query, args.length, args.table)
    else:
        run_interactive(pipeline)


if __name__ == "__main__":
    main()
