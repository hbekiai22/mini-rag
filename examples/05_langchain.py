"""Run the RAG pipeline as a LangChain chain with Claude.

    pip install -e ".[langchain]"
    export ANTHROPIC_API_KEY="your-key"
    python examples/05_langchain.py
"""

from pathlib import Path

from rag.langchain_pipeline import build_chain

DOCS = Path(__file__).resolve().parent.parent / "demo" / "course"

chain = build_chain(str(DOCS), top_k=3)

for question in [
    "What happens if I submit my assignment 2 days late?",
    "Can I use ChatGPT for my assignment?",
    "Who won the 2022 World Cup?",
]:
    print("Q:", question)
    print(chain.invoke(question))
    print()
