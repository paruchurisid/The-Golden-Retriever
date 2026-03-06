"""
MCP (Model Context Protocol) server for Golden Retriever.
Exposes retrieval capabilities as tools for AI agents.
"""

import json
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from golden_retriever.retrieval import Retriever, create_retriever
from golden_retriever.generation import OpenAIProvider, RAGPromptBuilder
from golden_retriever.config import settings


# Global instances
_retriever: Retriever | None = None
_llm: OpenAIProvider | None = None
_prompt_builder: RAGPromptBuilder | None = None


def get_retriever() -> Retriever:
    """Get or create the global retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = create_retriever()
    return _retriever


def get_llm() -> OpenAIProvider:
    """Get or create the global LLM instance."""
    global _llm
    if _llm is None:
        _llm = OpenAIProvider()
    return _llm


def get_prompt_builder() -> RAGPromptBuilder:
    """Get or create the global prompt builder."""
    global _prompt_builder
    if _prompt_builder is None:
        _prompt_builder = RAGPromptBuilder()
    return _prompt_builder


def create_mcp_server() -> Server:
    """Create and configure the MCP server."""
    server = Server("golden-retriever")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        """List available tools."""
        return [
            Tool(
                name="search_documents",
                description="Search the knowledge base for documents matching a query. Returns raw retrieval results with content, source, and relevance scores.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find relevant documents",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of results to return (default: 5, max: 20)",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 20,
                        },
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="retrieve_context",
                description="Retrieve formatted context passages for a query. Returns context formatted for use in prompts with source citations.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The query to find relevant context for",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of context passages to retrieve (default: 5)",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 20,
                        },
                        "max_length": {
                            "type": "integer",
                            "description": "Maximum character length for the formatted context",
                            "default": None,
                        },
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="ask_knowledge_base",
                description="Ask a question and get an AI-generated answer based on the knowledge base. Uses RAG to retrieve relevant context and generate a grounded response.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The question to answer",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of context documents to use (default: 5)",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 20,
                        },
                    },
                    "required": ["question"],
                },
            ),
            Tool(
                name="list_sources",
                description="List all document sources that have been indexed in the knowledge base.",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
            Tool(
                name="get_stats",
                description="Get statistics about the knowledge base including document count and indexed sources.",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        """Handle tool calls."""
        retriever = get_retriever()

        if name == "search_documents":
            query = arguments["query"]
            top_k = arguments.get("top_k", settings.top_k)

            result = retriever.retrieve(query=query, top_k=top_k)

            response = {
                "query": query,
                "results": [
                    {
                        "content": r.content,
                        "source": r.source,
                        "score": round(r.score, 4),
                        "metadata": r.metadata,
                    }
                    for r in result.results
                ],
                "total_results": len(result.results),
            }

            return [TextContent(type="text", text=json.dumps(response, indent=2))]

        elif name == "retrieve_context":
            query = arguments["query"]
            top_k = arguments.get("top_k", settings.top_k)
            max_length = arguments.get("max_length")

            result = retriever.retrieve(query=query, top_k=top_k)
            formatted_context = result.format_context(max_length=max_length)

            response = {
                "query": query,
                "context": formatted_context,
                "sources": result.sources,
                "num_passages": len(result.results),
            }

            return [TextContent(type="text", text=json.dumps(response, indent=2))]

        elif name == "ask_knowledge_base":
            question = arguments["question"]
            top_k = arguments.get("top_k", settings.top_k)

            llm = get_llm()
            prompt_builder = get_prompt_builder()

            retrieval_result = retriever.retrieve(query=question, top_k=top_k)

            if not retrieval_result.results:
                response = {
                    "question": question,
                    "answer": "I couldn't find any relevant information in the knowledge base to answer your question.",
                    "sources": [],
                    "context_used": 0,
                }
                return [TextContent(type="text", text=json.dumps(response, indent=2))]

            system_prompt, user_prompt = prompt_builder.build_prompt(
                question=question,
                retrieval_result=retrieval_result,
            )

            generation_result = await llm.generate(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.7,
            )

            response = {
                "question": question,
                "answer": generation_result.answer,
                "sources": retrieval_result.sources,
                "context_used": len(retrieval_result.results),
                "model": generation_result.model,
            }

            return [TextContent(type="text", text=json.dumps(response, indent=2))]

        elif name == "list_sources":
            sources = retriever.list_sources()
            response = {
                "sources": sources,
                "total": len(sources),
            }
            return [TextContent(type="text", text=json.dumps(response, indent=2))]

        elif name == "get_stats":
            stats = retriever.get_stats()
            response = {
                "collection_name": stats.get("collection_name", "unknown"),
                "total_chunks": stats.get("count", 0),
                "sources": stats.get("sources", []),
                "persist_directory": stats.get("persist_directory", "unknown"),
            }
            return [TextContent(type="text", text=json.dumps(response, indent=2))]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    return server


async def run_mcp_server():
    """Run the MCP server using stdio transport."""
    server = create_mcp_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main():
    """Entry point for the MCP server."""
    import asyncio
    asyncio.run(run_mcp_server())


if __name__ == "__main__":
    main()
