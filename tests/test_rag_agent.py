import json
import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from agent_rag.qa import rag_agent


class RagAgentTests(unittest.TestCase):
    def test_search_tool_uses_diversified_retrieval_options(self) -> None:
        results = [
            (
                Document(
                    page_content="Revenue grew.",
                    metadata={"ticker": "AAPL", "accession_number": "A1"},
                ),
                0.15,
            )
        ]
        metadata_filter = {"ticker": "AAPL"}

        with patch.object(
            rag_agent,
            "diversified_semantic_search",
            return_value=results,
        ) as search:
            output = rag_agent.search_edgar_filings.invoke(
                {
                    "query": "revenue growth",
                    "metadata_filter": metadata_filter,
                    "top_k": 3,
                    "candidate_pool_size": 30,
                }
            )

        search.assert_called_once_with(
            query="revenue growth",
            k=3,
            collection_name=rag_agent.DEFAULT_COLLECTION,
            metadata_filter=metadata_filter,
            candidate_pool_size=30,
        )
        self.assertEqual(json.loads(output)["results"][0]["rank"], 1)

    def test_create_rag_agent_excludes_unneeded_builtin_tools(self) -> None:
        rag_agent._get_agent.cache_clear()
        try:
            with (
                patch.object(rag_agent, "register_harness_profile") as register,
                patch.object(rag_agent, "create_deep_agent", return_value="agent") as create,
            ):
                agent = rag_agent.create_rag_agent("gpt-test")

            self.assertEqual(agent, "agent")
            register.assert_called_once()
            self.assertEqual(register.call_args.args[0], "openai:gpt-test")
            profile = register.call_args.args[1]
            self.assertTrue(
                rag_agent.EXCLUDED_BUILTIN_TOOLS.issubset(profile.excluded_tools)
            )
            self.assertFalse(profile.general_purpose_subagent.enabled)
            self.assertEqual(create.call_args.kwargs["tools"], [rag_agent.search_edgar_filings])
        finally:
            rag_agent._get_agent.cache_clear()

    def test_run_rag_agent_returns_final_answer(self) -> None:
        agent = Mock()
        agent.invoke.return_value = {
            "messages": [
                ToolMessage(
                    content=json.dumps(
                        {
                            "results": [
                                {
                                    "rank": 1,
                                    "distance": 0.15,
                                    "content": "Revenue grew.",
                                    "metadata": {
                                        "ticker": "AAPL",
                                        "accession_number": "A1",
                                    },
                                }
                            ]
                        }
                    ),
                    tool_call_id="call-1",
                    name="search_edgar_filings",
                ),
                AIMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Revenue increased based on the filing [1].",
                        }
                    ]
                )
            ]
        }
        with (
            patch.object(rag_agent, "_get_agent", return_value=agent) as get_agent,
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+psycopg://user:pass@localhost/db",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
        ):
            result = rag_agent.run_rag_agent("What changed?")

        self.assertEqual(
            result,
            {
                "answer": "Revenue increased based on the filing [1].",
                "sources": [
                    {
                        "citation": 1,
                        "distance": 0.15,
                        "content": "Revenue grew.",
                        "metadata": {
                            "ticker": "AAPL",
                            "accession_number": "A1",
                        },
                    }
                ],
            },
        )
        get_agent.assert_called_once_with("openai:gpt-5.6-luna")
        agent.invoke.assert_called_once_with(
            {"messages": [{"role": "user", "content": "What changed?"}]}
        )


if __name__ == "__main__":
    unittest.main()
