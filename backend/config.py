"""Environment configuration for AI Music to Piano."""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider (Nebius Token Factory or ai& Inference)
    llm_base_url: str = "https://api.tokenfactory.nebius.com/v1/"
    llm_api_key: str = ""
    llm_model: str = "NousResearch/Hermes-4-405B"

    # Neo4j (Local bolt://localhost:7687 or Aura neo4j+s://...)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "suno2piano_local_pass"

    # Audio Engine
    enable_demucs: bool = False
    max_audio_seconds: int = 45

    @property
    def llm_provider_label(self) -> str:
        url = self.llm_base_url.lower()
        if "nebius" in url:
            return "Nebius Token Factory"
        if "aiand" in url:
            return "ai& Inference"
        return self.llm_base_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
