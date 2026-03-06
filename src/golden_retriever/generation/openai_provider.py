"""
OpenAI LLM provider implementation.
"""

import asyncio
from typing import Any

from golden_retriever.config import settings
from golden_retriever.generation.base import LLMProvider, GenerationResult


class OpenAIProvider(LLMProvider):
    """LLM provider using OpenAI's API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ):
        """
        Initialize the OpenAI provider.
        
        Args:
            api_key: OpenAI API key. Uses settings if not provided.
            model: Model to use. Defaults to settings.llm_model.
        """
        self._api_key = api_key or settings.openai_api_key
        self._model = model or settings.llm_model
        self._client = None
        self._async_client = None

    def _get_client(self):
        """Get or create the synchronous OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "openai is required for the OpenAI provider. "
                    "Install with: pip install openai"
                )

            if not self._api_key:
                raise ValueError(
                    "OpenAI API key is required. Set OPENAI_API_KEY in your environment "
                    "or .env file, or pass it directly to OpenAIProvider."
                )

            self._client = OpenAI(api_key=self._api_key)

        return self._client

    def _get_async_client(self):
        """Get or create the async OpenAI client."""
        if self._async_client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError(
                    "openai is required for the OpenAI provider. "
                    "Install with: pip install openai"
                )

            if not self._api_key:
                raise ValueError(
                    "OpenAI API key is required. Set OPENAI_API_KEY in your environment "
                    "or .env file, or pass it directly to OpenAIProvider."
                )

            self._async_client = AsyncOpenAI(api_key=self._api_key)

        return self._async_client

    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate a response asynchronously."""
        client = self._get_async_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        response = await client.chat.completions.create(**kwargs)

        return GenerationResult(
            answer=response.choices[0].message.content or "",
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
            raw_response=response,
        )

    def generate_sync(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate a response synchronously."""
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        response = client.chat.completions.create(**kwargs)

        return GenerationResult(
            answer=response.choices[0].message.content or "",
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
            raw_response=response,
        )


def get_default_llm() -> OpenAIProvider:
    """Get the default LLM provider based on settings."""
    return OpenAIProvider()
