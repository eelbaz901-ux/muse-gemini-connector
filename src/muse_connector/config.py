"""Runtime settings, loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # self_hosted: one owner, every backend (incl. subscriptions on this machine).
    # hosted: multi-user, API-key backends only (see docs/provider-policies.md).
    mode: Literal["self_hosted", "hosted"] = "self_hosted"

    public_url: str = "http://localhost:8000"
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = Path("data")

    # Fernet key for encrypting stored credentials. Generate with:
    #   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    master_key: str = ""
    # Self-hosted login for the OAuth consent screen and the /connect page.
    owner_password: str = ""
    # Hosted login (Google Sign-In). Redirect URI: {public_url}/auth/google/callback
    google_client_id: str = ""
    google_client_secret: str = ""

    # Optional env-provided API keys (self-hosted convenience; stored keys take precedence).
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""
    openrouter_api_key: str = ""
    # Hugging Face token used for the background-removal segmenter and state snapshots.
    hf_token: str = ""
    ollama_base_url: str = ""

    # Subscription backends (self-hosted only).
    enable_claude_code: bool = True
    claude_bin: str = "claude"
    claude_timeout_s: int = 300
    enable_chatgpt_plan: bool = True

    # Routing rules for route_task: task kind -> model reference.
    routes: dict[str, str] = Field(
        default_factory=lambda: {
            "code": "claude:claude-opus-5-5",
            "long_document": "gemini:gemini-4-argon",
            "quick": "claude:claude-haiku-5-5",
            "general": "openai:gpt-6.1-sol",
        }
    )

    request_timeout_s: float = 300.0
    rate_limit_per_minute: int = 30
    max_output_tokens: int = 16000

    # Billing (off until a paid hosted tier exists).
    billing_enabled: bool = False
    paypro_backend_url: str = ""
    paypro_app: str = "muse_connector"
    free_daily_calls: int = 50

    support_email: str = "support@example.com"

    @property
    def self_hosted(self) -> bool:
        return self.mode == "self_hosted"


@lru_cache
def get_settings() -> Settings:
    return Settings()
