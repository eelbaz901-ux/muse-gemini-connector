"""Resolves a model reference to a backend the user has access to, and runs calls
with rate limiting, plan limits and usage accounting."""

import asyncio
from dataclasses import dataclass
from typing import Literal

from ..backends.anthropic_api import AnthropicAPIBackend
from ..backends.base import Backend, BackendError, Completion, Message, ModelInfo, Request
from ..backends.chatgpt_plan import ChatGPTPlanBackend, ChatGPTStore
from ..backends.claude_code import ClaudeCodeBackend
from ..backends.gemini_api import GeminiAPIBackend
from ..backends.openai_api import OpenAIAPIBackend, OpenAICompatBackend
from ..config import Settings
from .billing import Billing
from .crypto import CredentialCipher
from .db import Database
from .ratelimit import RateLimiter

Via = Literal["auto", "subscription", "api_key"]

# Credential providers a user can store via /connect.
KEY_PROVIDERS = {
    "anthropic": "Anthropic API key",
    "openai": "OpenAI API key",
    "gemini": "Gemini API key (Google AI Studio)",
    "openrouter": "OpenRouter API key",
    "ollama": "Ollama base URL (e.g. http://localhost:11434/v1)",
}
PROVIDERS = ("claude", "openai", "gemini", "openrouter", "ollama")


def parse_model_ref(ref: str) -> tuple[str, str]:
    """'claude:claude-opus-5-5' -> ('claude', 'claude-opus-5-5'); bare ids are inferred."""
    if ":" in ref:
        provider, model = ref.split(":", 1)
        provider = provider.strip().lower()
        if provider == "anthropic":
            provider = "claude"
        if provider == "google":
            provider = "gemini"
        if provider not in PROVIDERS:
            raise BackendError("unknown_model", f"Unknown provider '{provider}'. Use one of: {', '.join(PROVIDERS)}.")
        return provider, model.strip()
    model = ref.strip()
    if model.startswith("claude"):
        return "claude", model
    if model.startswith("gemini"):
        return "gemini", model
    if model.startswith(("gpt", "o1", "o3", "o4", "codex")):
        return "openai", model
    raise BackendError("unknown_model", f"Cannot infer the provider of '{ref}'. Use 'provider:model'.")


@dataclass
class UserContext:
    user_id: str
    user_token: str


class Router:
    def __init__(self, settings: Settings, db: Database, cipher: CredentialCipher, billing: Billing):
        self.settings = settings
        self.db = db
        self.cipher = cipher
        self.billing = billing
        self.limiter = RateLimiter(settings.rate_limit_per_minute)
        self.chatgpt = ChatGPTPlanBackend(ChatGPTStore(settings.data_dir), settings.request_timeout_s)
        self.claude_code = ClaudeCodeBackend(settings.claude_bin, settings.claude_timeout_s)

    # credentials
    def _credential(self, user_id: str, provider: str) -> dict | None:
        enc = self.db.get_credential(user_id, provider)
        if enc:
            return self.cipher.decrypt(enc)
        if self.settings.self_hosted:
            env = {
                "anthropic": self.settings.anthropic_api_key,
                "openai": self.settings.openai_api_key,
                "gemini": self.settings.gemini_api_key,
                "openrouter": self.settings.openrouter_api_key,
            }.get(provider)
            if env:
                return {"api_key": env}
            if provider == "ollama" and self.settings.ollama_base_url:
                return {"base_url": self.settings.ollama_base_url}
        return None

    def set_credential(self, user_id: str, provider: str, value: str) -> None:
        if provider not in KEY_PROVIDERS:
            raise ValueError(f"Unknown provider {provider}")
        field = "base_url" if provider == "ollama" else "api_key"
        self.db.save_credential(user_id, provider, self.cipher.encrypt({field: value.strip()}))

    # backends
    def subscriptions_allowed(self) -> bool:
        return self.settings.self_hosted

    def backends_for(self, user_id: str, provider: str, via: Via = "auto") -> list[Backend]:
        """Candidate backends in preference order (subscription first, then API key)."""
        timeout = self.settings.request_timeout_s
        subs: list[Backend] = []
        keys: list[Backend] = []
        if provider == "claude":
            if self.subscriptions_allowed() and self.settings.enable_claude_code:
                subs.append(self.claude_code)
            if cred := self._credential(user_id, "anthropic"):
                keys.append(AnthropicAPIBackend(cred["api_key"], timeout))
        elif provider == "openai":
            if self.subscriptions_allowed() and self.settings.enable_chatgpt_plan and self.chatgpt.connected():
                subs.append(self.chatgpt)
            if cred := self._credential(user_id, "openai"):
                keys.append(OpenAIAPIBackend(cred["api_key"], timeout))
        elif provider == "gemini":
            if cred := self._credential(user_id, "gemini"):
                keys.append(GeminiAPIBackend(cred["api_key"], timeout))
        elif provider == "openrouter":
            if cred := self._credential(user_id, "openrouter"):
                keys.append(
                    OpenAICompatBackend(
                        "openrouter", "openrouter", "OpenRouter", "https://openrouter.ai/api/v1", cred["api_key"], timeout
                    )
                )
        elif provider == "ollama":
            if cred := self._credential(user_id, "ollama"):
                keys.append(OpenAICompatBackend("ollama", "ollama", "Ollama", cred["base_url"], "", timeout))
        if via == "subscription":
            return subs
        if via == "api_key":
            return keys
        return subs + keys

    async def connections(self, user_id: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for provider in KEY_PROVIDERS:
            out[f"{provider}_key"] = {"connected": self._credential(user_id, provider) is not None}
        if self.subscriptions_allowed():
            out["claude_subscription"] = (
                await self.claude_code.status() if self.settings.enable_claude_code else {"enabled": False}
            )
            out["chatgpt_plan"] = {
                "connected": self.chatgpt.connected(),
                "account": (self.chatgpt.account() or {}).get("email"),
            }
        return out

    async def list_models(self, user_id: str) -> list[ModelInfo]:
        seen: set[tuple[str, str]] = set()
        tasks = []
        for provider in PROVIDERS:
            for backend in self.backends_for(user_id, provider):
                if (backend.name, provider) in seen:
                    continue
                seen.add((backend.name, provider))
                tasks.append(backend.list_models())
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [m for r in results if isinstance(r, list) for m in r]

    # calls
    async def _check_limits(self, user: UserContext) -> None:
        if not self.limiter.allow(user.user_id):
            raise BackendError(
                "rate_limited", f"More than {self.settings.rate_limit_per_minute} calls per minute; try again shortly."
            )
        plan = await self.billing.plan_for(user.user_token)
        if plan.daily_calls is not None and self.db.calls_today(user.user_id) >= plan.daily_calls:
            raise BackendError("plan_limit", f"Daily limit of {plan.daily_calls} calls reached on the {plan.name} plan.")

    async def complete(
        self,
        user: UserContext,
        model_ref: str,
        messages: list[Message],
        system: str | None = None,
        max_tokens: int | None = None,
        via: Via = "auto",
    ) -> Completion:
        provider, model = parse_model_ref(model_ref)
        candidates = self.backends_for(user.user_id, provider, via)
        if not candidates:
            raise BackendError("no_access_for_provider", self._no_access_message(provider, via))
        await self._check_limits(user)
        req = Request(
            model=model,
            messages=messages,
            system=system,
            max_tokens=min(max_tokens or self.settings.max_output_tokens, self.settings.max_output_tokens),
        )
        last_error: BackendError | None = None
        for backend in candidates:
            try:
                result = await backend.complete(req)
            except BackendError as e:
                # Fall through to the next access method only when this one is unavailable;
                # a provider limit is reported back, never worked around.
                if e.code == "no_access_for_provider" and via == "auto":
                    last_error = e
                    continue
                raise
            self.db.record_usage(user.user_id, result.backend, result.input_tokens, result.output_tokens, result.cost_usd)
            return result
        assert last_error is not None
        raise last_error

    def _no_access_message(self, provider: str, via: Via) -> str:
        connect = f"{self.settings.public_url}/connect"
        hints = {
            "claude": "Add an Anthropic API key"
            + (", or sign in to Claude Code on this machine (`claude auth login`)" if self.subscriptions_allowed() else ""),
            "openai": "Add an OpenAI API key"
            + (", or connect your ChatGPT plan (`muse-connector-chatgpt-login`)" if self.subscriptions_allowed() else ""),
            "gemini": "Add a Gemini API key from Google AI Studio",
            "openrouter": "Add an OpenRouter API key",
            "ollama": "Add your Ollama base URL",
        }
        scope = {"subscription": " via subscription", "api_key": " via API key"}.get(via, "")
        return f"No access to {provider}{scope}. {hints[provider]} at {connect}."
