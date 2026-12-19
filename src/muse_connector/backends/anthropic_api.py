"""Claude via the Anthropic API with the user's own API key."""

import anthropic

from .base import BackendError, Completion, ModelInfo, Request

# USD per million tokens (input, output); used for usage estimates only.
PRICES = {
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
DEFAULT_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]


class AnthropicAPIBackend:
    name = "anthropic_api"
    provider = "claude"
    access = "api_key"

    def __init__(self, api_key: str, timeout_s: float = 300.0, http_client=None):
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout_s, max_retries=2, http_client=http_client
        )

    async def complete(self, req: Request) -> Completion:
        try:
            async with self._client.messages.stream(
                model=req.model,
                max_tokens=req.max_tokens,
                system=req.system or anthropic.NOT_GIVEN,
                messages=[{"role": m.role, "content": m.content} for m in req.messages],
            ) as stream:
                msg = await stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise BackendError("provider_auth_failed", "Anthropic rejected the API key.") from e
        except anthropic.NotFoundError as e:
            raise BackendError("unknown_model", f"Anthropic has no model '{req.model}'.") from e
        except anthropic.RateLimitError as e:
            raise BackendError("provider_limit_reached", "Anthropic rate limit or quota reached.") from e
        except anthropic.APIStatusError as e:
            raise BackendError("provider_error", f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise BackendError("provider_error", "Could not reach the Anthropic API.") from e

        if msg.stop_reason == "refusal":
            text = "The model declined this request."
        else:
            text = "".join(b.text for b in msg.content if b.type == "text")
        price_in, price_out = PRICES.get(msg.model, (0.0, 0.0))
        usage = msg.usage
        return Completion(
            text=text,
            model=msg.model,
            backend=self.name,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=(usage.input_tokens * price_in + usage.output_tokens * price_out) / 1e6,
            stop_reason=msg.stop_reason,
        )

    async def list_models(self) -> list[ModelInfo]:
        try:
            page = await self._client.models.list(limit=50)
            return [
                ModelInfo(m.id, self.provider, self.name, getattr(m, "display_name", None)) for m in page.data
            ]
        except anthropic.APIError:
            return [ModelInfo(m, self.provider, self.name) for m in DEFAULT_MODELS]
