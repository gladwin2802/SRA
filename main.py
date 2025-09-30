#!/usr/bin/env python3

import sys
import os
from datetime import datetime

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.client import StardogClient
from src.core.agent import StardogAgent
from src.core.memory import SessionMemory
from src.workflow.graph import build_workflow
from src.config.settings import STARDOG_ENDPOINT, STARDOG_DATABASE, STARDOG_USERNAME, STARDOG_PASSWORD


def initialize_agent():
    """Initialize the Stardog agent and workflow"""
    try:
        # Initialize Stardog client
        stardog_client = StardogClient(
            STARDOG_ENDPOINT, STARDOG_DATABASE, STARDOG_USERNAME, STARDOG_PASSWORD
        )
        print("✅ Stardog KG client initialized")

        # Initialize agent
        agent = StardogAgent(stardog_client)

        # Attach memory
        memory = SessionMemory(max_history=10, llm=agent.llm)
        agent.memory = memory

        # Build workflow
        workflow = build_workflow(agent)
        print("✅ Workflow compiled")

        return stardog_client, agent, workflow
    except Exception as e:
        print(f"❌ Error initializing agent: {e}")
        return None, None, None


if __name__ == "__main__":
    stardog_client, agent, workflow = initialize_agent()
    if not agent or not workflow:
        sys.exit(1)

    # 🔹 Hardcoded test queries
    test_queries = [
        "List all products",
    ]

    for q in test_queries:
        print(f"\n💬 Query: {q}")
        try:
            result = workflow.invoke({"question": q, "attempts": 1})
            memory_info = agent.get_memory_info()

            print("--- Result ---")
            print("Response:", result.get("query_result", "No response"))
            if result.get("query_result_small"):
                print("Readable:", result["query_result_small"])
            if result.get("query_result_large"):
                print("Table:", result["query_result_large"])
            if result.get("sparql_query"):
                print("SPARQL:", result["sparql_query"])

            print("--- Memory ---")
            print("Session ID:", memory_info.get("session_id"))
            print("Conversations:", memory_info.get("conversation_count"))
            print("Schema cached:", memory_info.get("schema_cached"))
            print("Context summary:", agent.memory.context_summary)
            print("Timestamp:", datetime.now().isoformat())
            print("--------------")

        except Exception as e:
            print(f"❌ Error processing query '{q}': {e}")
