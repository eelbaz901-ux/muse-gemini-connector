"""Common backend interface."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

ErrorCode = Literal[
    "no_access_for_provider",
    "provider_auth_failed",
    "provider_limit_reached",
    "provider_error",
    "unknown_model",
    "rate_limited",
    "plan_limit",
]


class BackendError(Exception):
    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass
class Completion:
    text: str
    model: str
    backend: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None


@dataclass
class ModelInfo:
    id: str
    provider: str
    backend: str
    display_name: str | None = None


@dataclass
class Request:
    model: str
    messages: list[Message]
    system: str | None = None
    max_tokens: int = 16000
    extra: dict = field(default_factory=dict)


class Backend(Protocol):
    name: str
    """Backend id, e.g. 'anthropic_api' or 'claude_code'."""
    provider: str
    """Provider family a model ref names, e.g. 'claude', 'openai', 'gemini'."""
    access: Literal["api_key", "subscription", "local"]

    async def complete(self, req: Request) -> Completion: ...

    async def list_models(self) -> list[ModelInfo]: ...
