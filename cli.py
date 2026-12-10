"""Simple REPL to try the chatbot locally.

Reads a question per line from stdin and prints the answer. Exit with Ctrl-D.
"""
import sys

from chatbot import answer
from rag.logging_config import setup_logging


def main() -> None:
    setup_logging()  # library logs go to stderr; prompts/answers to stdout
    print("Product support chatbot — type a question, Ctrl-D to exit.\n")
    for line in sys.stdin:
        question = line.strip()
        if not question:
            continue
        try:
            print(answer(question))
        except NotImplementedError:
            print("[answer() is not implemented yet]")
        print()


if __name__ == "__main__":
    main()
