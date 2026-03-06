"""LLM generation module."""

from golden_retriever.generation.base import LLMProvider, GenerationResult
from golden_retriever.generation.openai_provider import OpenAIProvider, get_default_llm
from golden_retriever.generation.prompt_templates import (
    RAGPromptBuilder,
    get_prompt_builder,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_RAG_TEMPLATE,
)

__all__ = [
    "LLMProvider",
    "GenerationResult",
    "OpenAIProvider",
    "get_default_llm",
    "RAGPromptBuilder",
    "get_prompt_builder",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_RAG_TEMPLATE",
]
