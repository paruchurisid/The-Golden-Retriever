# Golden Retriever

A modular Retrieval-Augmented Generation (RAG) system for document retrieval and AI-powered question answering. Golden Retriever allows you to ingest documents, search them semantically, and get AI-generated answers grounded in your content.

## Features

- **Document Ingestion**: Load PDFs, Markdown, plain text, and entire directories
- **Semantic Search**: Find relevant content using vector embeddings
- **RAG Pipeline**: Generate answers grounded in retrieved context
- **Multiple Interfaces**: CLI, REST API, and MCP tools for AI agents
- **Modular Architecture**: Easily swap embedding models, LLM providers, and vector stores

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Document      │     │   Embedding     │     │   Vector        │
│   Ingestion     │────▶│   Generation    │────▶│   Storage       │
│   (PDF/MD/TXT)  │     │   (Sentence     │     │   (ChromaDB)    │
│                 │     │   Transformers) │     │                 │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
┌─────────────────┐     ┌─────────────────┐              │
│   Answer        │     │   Retrieval     │◀─────────────┘
│   Generation    │◀────│   (Semantic     │
│   (OpenAI)      │     │   Search)       │
└─────────────────┘     └─────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Interfaces                                │
│   ┌─────────┐     ┌─────────────┐     ┌───────────────────┐    │
│   │   CLI   │     │  REST API   │     │   MCP Server      │    │
│   │         │     │  (FastAPI)  │     │   (AI Agents)     │    │
│   └─────────┘     └─────────────┘     └───────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/golden-retriever.git
cd golden-retriever

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Configuration

Copy the example environment file and configure your settings:

```bash
cp .env.example .env
```

Edit `.env` with your configuration:

```env
# Required for LLM generation
OPENAI_API_KEY=sk-your-api-key-here

# Optional settings (defaults shown)
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=5
```

### Basic Usage

#### 1. Ingest Documents

```bash
# Ingest a single file
golden-retriever ingest document.pdf

# Ingest a directory
golden-retriever ingest ./docs/

# Ingest with a specific pattern
golden-retriever ingest ./code/ --pattern "**/*.py"
```

#### 2. Query the Knowledge Base

```bash
# Single question
golden-retriever query "What is the main purpose of this document?"

# Interactive mode
golden-retriever query

# Search without generating an answer
golden-retriever search "authentication flow"
```

#### 3. View Statistics

```bash
# Show knowledge base stats
golden-retriever stats

# List indexed sources
golden-retriever list
```

## API Usage

### Start the API Server

```bash
golden-retriever server
# Server runs at http://localhost:8000
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/ingest/text` | POST | Ingest raw text |
| `/api/v1/ingest/file` | POST | Upload and ingest a file |
| `/api/v1/ingest/directory` | POST | Ingest a directory |
| `/api/v1/query` | POST | Query with RAG generation |
| `/api/v1/search` | POST | Semantic search only |
| `/api/v1/documents` | GET | List indexed sources |
| `/api/v1/stats` | GET | Get statistics |
| `/api/v1/documents` | DELETE | Clear all documents |
| `/api/v1/documents/{source}` | DELETE | Delete specific source |

### Example API Requests

```bash
# Ingest text
curl -X POST http://localhost:8000/api/v1/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Golden Retriever is a RAG system.", "source": "intro"}'

# Query the knowledge base
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Golden Retriever?"}'

# Semantic search
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "RAG system", "top_k": 5}'
```

## MCP Integration

Golden Retriever exposes tools via the Model Context Protocol (MCP) for AI agent integration.

### Start the MCP Server

```bash
golden-retriever mcp
```

### Available MCP Tools

| Tool | Description |
|------|-------------|
| `search_documents` | Search for documents matching a query |
| `retrieve_context` | Get formatted context passages |
| `ask_knowledge_base` | Full RAG pipeline with generation |
| `list_sources` | List indexed document sources |
| `get_stats` | Get knowledge base statistics |

### Cursor Integration

Add to your Cursor MCP settings:

```json
{
  "mcpServers": {
    "golden-retriever": {
      "command": "python",
      "args": ["-m", "golden_retriever.mcp.server"],
      "cwd": "/path/to/golden-retriever"
    }
  }
}
```

## Python API

Use Golden Retriever programmatically:

```python
from golden_retriever.retrieval import create_retriever
from golden_retriever.generation import OpenAIProvider, RAGPromptBuilder

# Create a retriever
retriever = create_retriever()

# Ingest documents
retriever.ingest_file("document.pdf")
retriever.ingest_directory("./docs/")

# Retrieve relevant context
result = retriever.retrieve("What is the main topic?", top_k=5)
print(result.format_context())

# Generate an answer
llm = OpenAIProvider()
prompt_builder = RAGPromptBuilder()
system_prompt, user_prompt = prompt_builder.build_prompt(
    question="What is the main topic?",
    retrieval_result=result,
)
answer = llm.generate_sync(user_prompt, system_prompt=system_prompt)
print(answer.answer)
```

## Project Structure

```
golden_retriever/
├── src/golden_retriever/
│   ├── __init__.py           # Package init
│   ├── config.py             # Configuration management
│   ├── cli.py                # Command-line interface
│   ├── ingestion/            # Document loading and chunking
│   │   ├── loaders.py        # PDF, Markdown, Text loaders
│   │   └── chunker.py        # Text chunking logic
│   ├── embeddings/           # Embedding models
│   │   ├── base.py           # Abstract interface
│   │   └── sentence_transformer.py
│   ├── vectorstore/          # Vector storage
│   │   └── chroma_store.py   # ChromaDB integration
│   ├── retrieval/            # Retrieval pipeline
│   │   └── retriever.py      # High-level retriever
│   ├── generation/           # LLM generation
│   │   ├── base.py           # Abstract LLM interface
│   │   ├── openai_provider.py
│   │   └── prompt_templates.py
│   ├── api/                  # REST API
│   │   ├── main.py           # FastAPI app
│   │   ├── routes.py         # API endpoints
│   │   └── schemas.py        # Pydantic models
│   └── mcp/                  # MCP server
│       └── server.py         # MCP tool definitions
├── tests/                    # Test suite
├── data/                     # Sample documents
├── .env.example              # Example configuration
├── pyproject.toml            # Project metadata
└── requirements.txt          # Dependencies
```

## Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | OpenAI API key (required for generation) |
| `LLM_PROVIDER` | `openai` | LLM provider to use |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `CHUNK_SIZE` | `500` | Maximum tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K` | `5` | Default number of results |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Vector store directory |
| `COLLECTION_NAME` | `golden_retriever` | ChromaDB collection name |
| `API_HOST` | `0.0.0.0` | API server host |
| `API_PORT` | `8000` | API server port |

## Development

### Running Tests

```bash
pip install -e ".[dev]"
pytest
```

### Code Formatting

```bash
black src/
ruff check src/
```

## Extending Golden Retriever

### Custom Embedding Model

```python
from golden_retriever.embeddings import EmbeddingModel

class CustomEmbeddings(EmbeddingModel):
    @property
    def dimension(self) -> int:
        return 768
    
    @property
    def model_name(self) -> str:
        return "custom-model"
    
    def embed_text(self, text: str) -> list[float]:
        # Your implementation
        pass
    
    def embed_batch(self, texts) -> list[list[float]]:
        # Your implementation
        pass
```

### Custom LLM Provider

```python
from golden_retriever.generation import LLMProvider, GenerationResult

class CustomLLM(LLMProvider):
    @property
    def model_name(self) -> str:
        return "custom-llm"
    
    async def generate(self, prompt, system_prompt=None, **kwargs) -> GenerationResult:
        # Your async implementation
        pass
    
    def generate_sync(self, prompt, system_prompt=None, **kwargs) -> GenerationResult:
        # Your sync implementation
        pass
```

## Future Enhancements

- Hybrid search (keyword + semantic)
- Reranking with cross-encoders
- Support for additional LLM providers (Anthropic, Ollama)
- Multi-modal document support (images, tables)
- Conversation memory for multi-turn queries
- Advanced chunking strategies

## License

MIT License - see LICENSE for details.
