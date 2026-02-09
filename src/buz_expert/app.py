"""Dependency injection and wiring for the application."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from buz_expert.agents.llm_provider import ClaudeProvider, LLMProvider
from buz_expert.config import AppSettings


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings.load()


def get_llm_provider(task: str | None = None) -> LLMProvider:
    """Get an LLM provider, optionally for a specific task."""
    settings = get_settings()
    api_key = settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    model = settings.model_for_task(task) if task else settings.llm.default_model
    return ClaudeProvider(api_key=api_key, model=model)


def get_knowledge_store():
    """Get the configured knowledge store backend."""
    from buz_expert.knowledge.factory import create_knowledge_store

    settings = get_settings()
    return create_knowledge_store(settings.knowledge_store)


def get_agent_registry():
    """Get the agent registry."""
    from buz_expert.agents.chromadb_registry import ChromaDBAgentRegistry

    settings = get_settings()
    persist_dir = Path(settings.knowledge_store.chromadb_persist_dir)
    return ChromaDBAgentRegistry(persist_dir=persist_dir)


def get_data_dir() -> Path:
    """Get the data directory path."""
    settings = get_settings()
    return Path(settings.knowledge_store.chromadb_persist_dir)
