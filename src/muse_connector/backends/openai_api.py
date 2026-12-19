"""OpenAI (Responses API) and OpenAI-compatible endpoints (OpenRouter, Ollama)
using the user's own API key or local endpoint."""

import openai

from .base import BackendError, Completion, ModelInfo, Request


def _map_error(e: Exception, label: str, model: str) -> BackendError:
    if isinstance(e, openai.AuthenticationError):
        return BackendError("provider_auth_failed", f"{label} rejected the credentials.")
    if isinstance(e, openai.NotFoundError):
        return BackendError("unknown_model", f"{label} has no model '{model}'.")
    if isinstance(e, openai.RateLimitError):
        return BackendError("provider_limit_reached", f"{label} rate limit or quota reached.")
    if isinstance(e, openai.APIStatusError):
        return BackendError("provider_error", f"{label} API error {e.status_code}.")
    return BackendError("provider_error", f"Could not reach {label}.")


class OpenAIAPIBackend:
    name = "openai_api"
    provider = "openai"
    access = "api_key"

    def __init__(self, api_key: str, timeout_s: float = 300.0, http_client=None):
        self._client = openai.AsyncOpenAI(api_key=api_key, timeout=timeout_s, max_retries=2, http_client=http_client)

    async def complete(self, req: Request) -> Completion:
        try:
            resp = await self._client.responses.create(
                model=req.model,
                instructions=req.system,
                input=[{"role": m.role, "content": m.content} for m in req.messages],
                max_output_tokens=req.max_tokens,
                store=False,
            )
        except openai.APIError as e:
            raise _map_error(e, "OpenAI", req.model) from e
        usage = resp.usage
        return Completion(
            text=resp.output_text,
            model=resp.model,
            backend=self.name,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            stop_reason=resp.status,
        )

    async def list_models(self) -> list[ModelInfo]:
        try:
            page = await self._client.models.list()
        except openai.APIError:
            return []
        return [ModelInfo(m.id, self.provider, self.name) for m in page.data if m.id.startswith(("gpt", "o"))]


class OpenAICompatBackend:
    """Chat Completions against an OpenAI-compatible base URL."""

    access = "api_key"

    def __init__(
        self,
        name: str,
        provider: str,
        label: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 300.0,
        http_client=None,
    ):
        self.name = name
        self.provider = provider
        self.label = label
        if provider == "ollama":
            self.access = "local"
        self._client = openai.AsyncOpenAI(
            api_key=api_key or "unused", base_url=base_url, timeout=timeout_s, max_retries=1, http_client=http_client
        )

    async def complete(self, req: Request) -> Completion:
        messages = [{"role": "system", "content": req.system}] if req.system else []
        messages += [{"role": m.role, "content": m.content} for m in req.messages]
        try:
            resp = await self._client.chat.completions.create(
                model=req.model, messages=messages, max_tokens=req.max_tokens
            )
        except openai.APIError as e:
            raise _map_error(e, self.label, req.model) from e
        choice = resp.choices[0]
        usage = resp.usage
        return Completion(
            text=choice.message.content or "",
            model=resp.model or req.model,
            backend=self.name,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            stop_reason=choice.finish_reason,
        )

    async def list_models(self) -> list[ModelInfo]:
        try:
            page = await self._client.models.list()
        except openai.APIError:
            return []
        return [ModelInfo(m.id, self.provider, self.name) for m in page.data][:100]
