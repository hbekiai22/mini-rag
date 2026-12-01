"""Offline tests for the LangChain version. Skipped when LangChain isn't installed."""

import unittest
from pathlib import Path

try:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from rag.langchain_pipeline import BM25LangChainRetriever, build_chain, format_docs
    from rag.chunker import load_documents
    from rag.retriever import BM25Retriever

    HAVE_LANGCHAIN = True
except ImportError:
    HAVE_LANGCHAIN = False

ROOT = Path(__file__).resolve().parent.parent
COURSE = str(ROOT / "demo" / "course")


class RecordingChatModel(FakeListChatModel if HAVE_LANGCHAIN else object):
    """Fake chat model that remembers the prompt it was sent."""

    last_messages: list = []

    def _call(self, messages, *args, **kwargs):
        type(self).last_messages = messages
        return super()._call(messages, *args, **kwargs)


@unittest.skipUnless(HAVE_LANGCHAIN, "langchain-core not installed")
class LangChainPipelineTests(unittest.TestCase):
    def test_retriever_returns_documents_with_metadata(self):
        retriever = BM25LangChainRetriever(bm25=BM25Retriever(load_documents(COURSE)), k=2)
        docs = retriever.invoke("assignment deadline")
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0].metadata["source"], "late_submissions.md")
        self.assertIn("score", docs[0].metadata)

    def test_format_docs_numbers_passages(self):
        retriever = BM25LangChainRetriever(bm25=BM25Retriever(load_documents(COURSE)), k=2)
        text = format_docs(retriever.invoke("assignment deadline"))
        self.assertTrue(text.startswith("[1] (from late_submissions.md)"))
        self.assertIn("[2] (from ", text)

    def test_chain_sends_grounded_prompt_and_returns_text(self):
        llm = RecordingChatModel(responses=["5 points are deducted per day [1]."])
        chain = build_chain(COURSE, top_k=3, llm=llm)

        answer = chain.invoke("What happens if I submit 2 days late?")

        self.assertEqual(answer, "5 points are deducted per day [1].")
        system, human = RecordingChatModel.last_messages
        self.assertIn("Cite the passages", system.content)
        self.assertIn("<context>", human.content)
        self.assertIn("late_submissions.md", human.content)
        self.assertIn("Question: What happens if I submit 2 days late?", human.content)


if __name__ == "__main__":
    unittest.main()
