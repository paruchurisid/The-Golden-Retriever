# Golden Retriever Documentation

## Introduction

Golden Retriever is a Retrieval-Augmented Generation (RAG) system designed to help users query their documents using natural language. It combines the power of vector embeddings with large language models to provide accurate, context-grounded answers.

## Key Features

1. **Document Ingestion**: Supports PDF, Markdown, and plain text files
2. **Semantic Search**: Uses vector embeddings for similarity-based retrieval
3. **AI-Powered Answers**: Generates responses using OpenAI's language models
4. **MCP Integration**: Exposes tools for AI agents via Model Context Protocol

## Architecture Overview

The system consists of several components:

- **Ingestion Pipeline**: Loads documents, chunks them into smaller pieces, and generates embeddings
- **Vector Store**: Uses ChromaDB to store and search embeddings efficiently
- **Retriever**: Performs semantic search to find relevant document chunks
- **Generator**: Constructs prompts and calls the LLM to generate answers

## Usage Examples

### Ingesting Documents

To add documents to the knowledge base:

```bash
golden-retriever ingest ./documents/
```

### Querying the System

To ask a question:

```bash
golden-retriever query "What are the key features of Golden Retriever?"
```

## Configuration

The system can be configured via environment variables:

- `OPENAI_API_KEY`: Your OpenAI API key for LLM generation
- `EMBEDDING_MODEL`: The sentence-transformers model to use (default: all-MiniLM-L6-v2)
- `CHUNK_SIZE`: Maximum size of document chunks (default: 500)
- `TOP_K`: Number of results to retrieve (default: 5)

## API Endpoints

The FastAPI server exposes the following endpoints:

- `POST /api/v1/ingest/text` - Ingest raw text
- `POST /api/v1/ingest/file` - Upload and ingest a file
- `POST /api/v1/query` - Ask a question and get an AI-generated answer
- `GET /api/v1/stats` - Get knowledge base statistics

## MCP Tools

The MCP server provides these tools for AI agents:

- `search_documents` - Search for relevant documents
- `retrieve_context` - Get formatted context passages
- `ask_knowledge_base` - Full RAG pipeline with answer generation
