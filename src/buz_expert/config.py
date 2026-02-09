"""Configuration management using Pydantic Settings."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


class LLMConfig(BaseModel):
    provider: str = "anthropic"
    default_model: str = "claude-opus-4-6"
    overrides: dict[str, str] = Field(default_factory=dict)


class KnowledgeStoreConfig(BaseModel):
    backend: str = "chromadb"
    chromadb_persist_dir: str = ".buz-expert-data"


class IngestionConfig(BaseModel):
    knowledge_base_dir: str = "knowledge_base"
    embedding_model: str = "all-MiniLM-L6-v2"
    max_chunk_tokens: int = 1000
    min_chunk_chars: int = 50
    context_token_budget: int = 5000


class ReviewConfig(BaseModel):
    score_threshold: float = 0.3
    top_k: int = 5
    faithfulness_threshold: float = 0.90
    faithfulness_warning_threshold: float = 0.70


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BUZ_EXPERT_",
        env_nested_delimiter="__",
    )

    anthropic_api_key: str = ""
    llm: LLMConfig = Field(default_factory=LLMConfig)
    knowledge_store: KnowledgeStoreConfig = Field(default_factory=KnowledgeStoreConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)

    @classmethod
    def load(cls, config_path: Path | None = None) -> AppSettings:
        """Load settings from .buz-expert.toml + environment variables."""
        toml_data: dict[str, Any] = {}
        search_path = config_path or Path(".buz-expert.toml")
        if search_path.exists():
            toml_data = tomllib.loads(search_path.read_text())
        return cls(**toml_data)

    def model_for_task(self, task: str) -> str:
        """Get model ID for a specific task, falling back to default."""
        return self.llm.overrides.get(task, self.llm.default_model)
