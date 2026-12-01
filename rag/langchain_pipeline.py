"""The same RAG pipeline built with LangChain.

The BM25 retriever and the prompt are reused from mini-rag. LangChain supplies the
plumbing: a retriever interface, a prompt template, the Claude chat model and the
chain that connects them. Install the extra first:

    pip install -e ".[langchain]"
"""

from typing import List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from .chunker import load_documents
from .pipeline import MODEL, SYSTEM_PROMPT
from .retriever import BM25Retriever


class BM25LangChainRetriever(BaseRetriever):
    """Exposes mini-rag's BM25 retriever through LangChain's retriever interface."""

    bm25: BM25Retriever
    k: int = 3

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return [
            Document(
                page_content=chunk.text,
                metadata={"id": chunk.id, "source": chunk.source, "score": score},
            )
            for chunk, score in self.bm25.search(query, k=self.k)
        ]


def format_docs(docs: List[Document]) -> str:
    """Number the passages so the model can cite them as [1], [2], ..."""
    return "\n\n".join(
        f"[{n}] (from {doc.metadata['source']})\n{doc.page_content}"
        for n, doc in enumerate(docs, 1)
    )


PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
    ]
)


def build_chain(docs_folder: str, top_k: int = 3, llm: BaseChatModel = None) -> Runnable:
    """Return a chain that takes a question string and returns the answer text."""
    retriever = BM25LangChainRetriever(bm25=BM25Retriever(load_documents(docs_folder)), k=top_k)
    if llm is None:
        from langchain_anthropic import ChatAnthropic  # reads ANTHROPIC_API_KEY

        llm = ChatAnthropic(model=MODEL, max_tokens=1024)

    return (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
