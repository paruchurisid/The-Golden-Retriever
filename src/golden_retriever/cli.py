"""
Command-line interface for Golden Retriever.
Provides commands for document ingestion, querying, and management.
"""

import argparse
import sys
from pathlib import Path

from golden_retriever import __version__
from golden_retriever.config import settings


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="golden-retriever",
        description="Golden Retriever - A RAG system for document retrieval and AI-powered Q&A",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into the knowledge base")
    ingest_parser.add_argument(
        "path",
        type=str,
        help="Path to file or directory to ingest",
    )
    ingest_parser.add_argument(
        "--pattern",
        type=str,
        default="**/*",
        help="Glob pattern for directory ingestion (default: **/*)",
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the knowledge base")
    query_parser.add_argument(
        "question",
        type=str,
        nargs="?",
        help="Question to ask (if not provided, enters interactive mode)",
    )
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=settings.top_k,
        help=f"Number of documents to retrieve (default: {settings.top_k})",
    )
    query_parser.add_argument(
        "--no-generate",
        action="store_true",
        help="Only retrieve documents, don't generate answer",
    )

    # Search command
    search_parser = subparsers.add_parser("search", help="Search documents without generation")
    search_parser.add_argument(
        "query",
        type=str,
        help="Search query",
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=settings.top_k,
        help=f"Number of results (default: {settings.top_k})",
    )

    # Stats command
    subparsers.add_parser("stats", help="Show knowledge base statistics")

    # List command
    subparsers.add_parser("list", help="List all indexed document sources")

    # Clear command
    clear_parser = subparsers.add_parser("clear", help="Clear the knowledge base")
    clear_parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt",
    )

    # Server command
    server_parser = subparsers.add_parser("server", help="Start the API server")
    server_parser.add_argument(
        "--host",
        type=str,
        default=settings.api_host,
        help=f"Host to bind to (default: {settings.api_host})",
    )
    server_parser.add_argument(
        "--port",
        type=int,
        default=settings.api_port,
        help=f"Port to bind to (default: {settings.api_port})",
    )

    # MCP command
    subparsers.add_parser("mcp", help="Start the MCP server for AI agents")

    return parser


def cmd_ingest(args):
    """Handle the ingest command."""
    from golden_retriever.retrieval import create_retriever

    path = Path(args.path)
    if not path.exists():
        print(f"Error: Path not found: {path}")
        return 1

    print(f"Ingesting: {path}")
    retriever = create_retriever()

    if path.is_dir():
        chunks_added = retriever.ingest_directory(path, glob_pattern=args.pattern)
    else:
        chunks_added = retriever.ingest_file(path)

    print(f"Successfully ingested {chunks_added} chunks")
    return 0


def cmd_query(args):
    """Handle the query command."""
    from golden_retriever.retrieval import create_retriever
    from golden_retriever.generation import OpenAIProvider, RAGPromptBuilder
    import asyncio

    retriever = create_retriever()

    if args.question:
        return run_single_query(retriever, args.question, args.top_k, not args.no_generate)
    else:
        return run_interactive_mode(retriever, args.top_k, not args.no_generate)


def run_single_query(retriever, question: str, top_k: int, generate: bool) -> int:
    """Run a single query."""
    import asyncio
    from golden_retriever.generation import OpenAIProvider, RAGPromptBuilder

    print(f"\nQuestion: {question}\n")

    result = retriever.retrieve(query=question, top_k=top_k)

    if not result.results:
        print("No relevant documents found.")
        return 0

    if not generate:
        print("Retrieved Context:")
        print("-" * 40)
        for i, r in enumerate(result.results, 1):
            source = Path(r.source).name if r.source != "unknown" else "Unknown"
            print(f"\n[{i}] (Source: {source}, Score: {r.score:.3f})")
            print(r.content[:500] + "..." if len(r.content) > 500 else r.content)
        return 0

    print("Generating answer...")

    try:
        llm = OpenAIProvider()
        prompt_builder = RAGPromptBuilder()

        system_prompt, user_prompt = prompt_builder.build_prompt(
            question=question,
            retrieval_result=result,
        )

        gen_result = llm.generate_sync(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
        )

        print("\nAnswer:")
        print("-" * 40)
        print(gen_result.answer)
        print("\nSources:")
        for source in result.sources:
            print(f"  - {Path(source).name}")

    except Exception as e:
        print(f"Error generating answer: {e}")
        print("\nRetrieved Context:")
        print("-" * 40)
        print(result.format_context())

    return 0


def run_interactive_mode(retriever, top_k: int, generate: bool) -> int:
    """Run interactive query mode."""
    print("\nGolden Retriever Interactive Mode")
    print("Type your questions (or 'quit' to exit)\n")

    while True:
        try:
            question = input("Question: ").strip()
            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            run_single_query(retriever, question, top_k, generate)
            print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except EOFError:
            break

    return 0


def cmd_search(args):
    """Handle the search command."""
    from golden_retriever.retrieval import create_retriever

    retriever = create_retriever()
    result = retriever.retrieve(query=args.query, top_k=args.top_k)

    print(f"\nSearch Results for: {args.query}\n")
    print("-" * 40)

    if not result.results:
        print("No results found.")
        return 0

    for i, r in enumerate(result.results, 1):
        source = Path(r.source).name if r.source != "unknown" else "Unknown"
        print(f"\n[{i}] Score: {r.score:.3f} | Source: {source}")
        content = r.content[:300] + "..." if len(r.content) > 300 else r.content
        print(content)

    return 0


def cmd_stats(args):
    """Handle the stats command."""
    from golden_retriever.retrieval import create_retriever

    retriever = create_retriever()
    stats = retriever.get_stats()

    print("\nKnowledge Base Statistics")
    print("-" * 40)
    print(f"Collection: {stats.get('collection_name', 'unknown')}")
    print(f"Total Chunks: {stats.get('count', 0)}")
    print(f"Storage: {stats.get('persist_directory', 'unknown')}")
    print(f"\nIndexed Sources ({len(stats.get('sources', []))}):")
    for source in stats.get("sources", []):
        print(f"  - {Path(source).name}")

    return 0


def cmd_list(args):
    """Handle the list command."""
    from golden_retriever.retrieval import create_retriever

    retriever = create_retriever()
    sources = retriever.list_sources()

    print("\nIndexed Document Sources")
    print("-" * 40)

    if not sources:
        print("No documents indexed.")
        return 0

    for i, source in enumerate(sources, 1):
        print(f"{i}. {source}")

    return 0


def cmd_clear(args):
    """Handle the clear command."""
    from golden_retriever.retrieval import create_retriever

    if not args.yes:
        response = input("Are you sure you want to clear all documents? [y/N] ")
        if response.lower() not in ("y", "yes"):
            print("Cancelled.")
            return 0

    retriever = create_retriever()
    retriever.clear()
    print("Knowledge base cleared.")
    return 0


def cmd_server(args):
    """Handle the server command."""
    from golden_retriever.api import run_server

    print(f"Starting API server on {args.host}:{args.port}")
    run_server(host=args.host, port=args.port)
    return 0


def cmd_mcp(args):
    """Handle the MCP command."""
    from golden_retriever.mcp import run_mcp

    run_mcp()
    return 0


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    commands = {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "search": cmd_search,
        "stats": cmd_stats,
        "list": cmd_list,
        "clear": cmd_clear,
        "server": cmd_server,
        "mcp": cmd_mcp,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        return cmd_func(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
