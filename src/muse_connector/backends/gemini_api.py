"""Gemini via the Gemini API with the user's own API key (Google AI Studio).

Google does not permit third-party tools to use Gemini subscriptions or Gemini CLI
OAuth, so an API key is the only supported path."""

from google import genai
from google.genai import errors, types

from .base import BackendError, Completion, ModelInfo, Request

DEFAULT_MODELS = ["gemini-4-argon"]


class GeminiAPIBackend:
    name = "gemini_api"
    provider = "gemini"
    access = "api_key"

    def __init__(self, api_key: str, timeout_s: float = 300.0):
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
        )

    async def complete(self, req: Request) -> Completion:
        contents = [
            types.Content(role="model" if m.role == "assistant" else "user", parts=[types.Part(text=m.content)])
            for m in req.messages
        ]
        try:
            resp = await self._client.aio.models.generate_content(
                model=req.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=req.system, max_output_tokens=req.max_tokens
                ),
            )
        except errors.ClientError as e:
            if e.code in (401, 403):
                raise BackendError("provider_auth_failed", "Gemini rejected the API key.") from e
            if e.code == 404:
                raise BackendError("unknown_model", f"Gemini has no model '{req.model}'.") from e
            if e.code == 429:
                raise BackendError("provider_limit_reached", "Gemini rate limit or quota reached.") from e
            raise BackendError("provider_error", f"Gemini API error {e.code}.") from e
        except errors.APIError as e:
            raise BackendError("provider_error", f"Gemini API error {e.code}.") from e
        usage = resp.usage_metadata
        return Completion(
            text=resp.text or "",
            model=req.model,
            backend=self.name,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )

    async def list_models(self) -> list[ModelInfo]:
        try:
            models = []
            async for m in await self._client.aio.models.list():
                actions = m.supported_actions or []
                if "generateContent" in actions and m.name:
                    models.append(ModelInfo(m.name.removeprefix("models/"), self.provider, self.name, m.display_name))
            return models
        except errors.APIError:
            return [ModelInfo(m, self.provider, self.name) for m in DEFAULT_MODELS]
