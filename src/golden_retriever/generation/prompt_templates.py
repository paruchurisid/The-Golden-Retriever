"""
Prompt templates for RAG generation.
Provides structured prompts for the LLM to generate grounded answers.
"""

from golden_retriever.retrieval import RetrievalResult


DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context. 

Guidelines:
- Only use information from the provided context to answer questions
- If the context doesn't contain enough information to answer, say so clearly
- Cite your sources by referring to the context numbers [1], [2], etc.
- Be concise but thorough
- If you're unsure, acknowledge the uncertainty"""


DEFAULT_RAG_TEMPLATE = """Based on the following context, please answer the question.

Context:
{context}

Question: {question}

Please provide a clear, accurate answer based only on the information in the context above. If the context doesn't contain enough information to fully answer the question, acknowledge what's missing."""


class RAGPromptBuilder:
    """Builds prompts for RAG-based question answering."""

    def __init__(
        self,
        system_prompt: str | None = None,
        rag_template: str | None = None,
    ):
        """
        Initialize the prompt builder.
        
        Args:
            system_prompt: Custom system prompt. Uses default if None.
            rag_template: Custom RAG template. Uses default if None.
        """
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.rag_template = rag_template or DEFAULT_RAG_TEMPLATE

    def build_prompt(
        self,
        question: str,
        retrieval_result: RetrievalResult,
        max_context_length: int | None = None,
    ) -> tuple[str, str]:
        """
        Build the system and user prompts for RAG generation.
        
        Args:
            question: The user's question.
            retrieval_result: The retrieval results with context.
            max_context_length: Optional max length for context.
            
        Returns:
            Tuple of (system_prompt, user_prompt).
        """
        context = retrieval_result.format_context(max_length=max_context_length)

        user_prompt = self.rag_template.format(
            context=context,
            question=question,
        )

        return self.system_prompt, user_prompt

    def build_simple_prompt(
        self,
        question: str,
        contexts: list[str],
    ) -> tuple[str, str]:
        """
        Build prompts from raw context strings.
        
        Args:
            question: The user's question.
            contexts: List of context text strings.
            
        Returns:
            Tuple of (system_prompt, user_prompt).
        """
        if not contexts:
            context_str = "No relevant context found."
        else:
            context_parts = [f"[{i+1}] {ctx}" for i, ctx in enumerate(contexts)]
            context_str = "\n\n".join(context_parts)

        user_prompt = self.rag_template.format(
            context=context_str,
            question=question,
        )

        return self.system_prompt, user_prompt


# Specialized prompt templates for different use cases

CONCISE_SYSTEM_PROMPT = """You are a concise AI assistant. Answer questions briefly based on the provided context. Cite sources as [1], [2], etc."""

DETAILED_SYSTEM_PROMPT = """You are a thorough AI assistant that provides comprehensive answers based on the provided context.

Guidelines:
- Analyze all relevant information from the context
- Provide detailed explanations with examples when available
- Cite all sources used with [1], [2], etc.
- Organize your response with clear structure
- Acknowledge any gaps in the available information"""

CODE_SYSTEM_PROMPT = """You are a technical AI assistant specialized in code and documentation.

Guidelines:
- Provide code examples when relevant
- Explain technical concepts clearly
- Reference specific files and line numbers when available
- Use proper code formatting
- Cite sources as [1], [2], etc."""


def get_prompt_builder(style: str = "default") -> RAGPromptBuilder:
    """
    Get a prompt builder with a specific style.
    
    Args:
        style: One of 'default', 'concise', 'detailed', or 'code'.
        
    Returns:
        Configured RAGPromptBuilder.
    """
    styles = {
        "default": DEFAULT_SYSTEM_PROMPT,
        "concise": CONCISE_SYSTEM_PROMPT,
        "detailed": DETAILED_SYSTEM_PROMPT,
        "code": CODE_SYSTEM_PROMPT,
    }

    system_prompt = styles.get(style, DEFAULT_SYSTEM_PROMPT)
    return RAGPromptBuilder(system_prompt=system_prompt)
