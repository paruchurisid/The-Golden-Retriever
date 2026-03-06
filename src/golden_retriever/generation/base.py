"""
Abstract base class for LLM providers.
Defines the interface for text generation.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    """Represents the result of an LLM generation."""

    answer: str
    model: str
    usage: dict = field(default_factory=dict)
    raw_response: Any = None

    @property
    def total_tokens(self) -> int:
        """Get total tokens used."""
        return self.usage.get("total_tokens", 0)

    @property
    def prompt_tokens(self) -> int:
        """Get prompt tokens used."""
        return self.usage.get("prompt_tokens", 0)

    @property
    def completion_tokens(self) -> int:
        """Get completion tokens used."""
        return self.usage.get("completion_tokens", 0)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name/identifier."""
        pass

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The user prompt/question.
            system_prompt: Optional system prompt for context.
            temperature: Sampling temperature (0-2).
            max_tokens: Maximum tokens in the response.
            
        Returns:
            GenerationResult with the generated text and metadata.
        """
        pass

    @abstractmethod
    def generate_sync(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """
        Synchronous version of generate.
        
        Args:
            prompt: The user prompt/question.
            system_prompt: Optional system prompt for context.
            temperature: Sampling temperature (0-2).
            max_tokens: Maximum tokens in the response.
            
        Returns:
            GenerationResult with the generated text and metadata.
        """
        pass
