"""GPT models via the user's own ChatGPT Plus/Pro plan, using OpenAI's official
"Sign in with ChatGPT" plan-usage flow for open-source / self-hosted apps:
https://developers.openai.com/siwc/token-sharing-open-source

Credentials live in a 0600 JSON file (as the docs prescribe), not in the DB.
Sign-in is done once with `muse-connector-chatgpt-login` (see chatgpt_login.py).
"""

import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import openai

from .base import BackendError, Completion, ModelInfo, Request

AUTH_BASE = "https://auth.openai.com"
AUTHORIZE_URL = f"{AUTH_BASE}/api/accounts/authorize"
TOKEN_URL = f"{AUTH_BASE}/api/accounts/oauth/token"
RESOURCE = "https://api.openai.com/v1"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
APP_NAME = "MuseAiConnector"
REFRESH_MARGIN_S = 120

USAGE_LIMIT_CODES = {"subscription_sharing_usage_limit_exceeded", "subscription_sharing_usage_unavailable"}


def _write_private(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


class ChatGPTStore:
    """Host ID + credential record for one ChatGPT account."""

    def __init__(self, data_dir: Path):
        self.dir = data_dir / "chatgpt"
        self.host_file = self.dir / "chatgpt-host.json"
        self.cred_file = self.dir / "chatgpt-auth.json"

    def host_id(self) -> str:
        if self.host_file.exists():
            return json.loads(self.host_file.read_text())["ext_agent_host_id"]
        host_id = f"urn:uuid:{uuid.uuid4()}"
        _write_private(self.host_file, {"ext_agent_host_id": host_id})
        return host_id

    def load(self) -> dict[str, Any] | None:
        if not self.cred_file.exists():
            return None
        return json.loads(self.cred_file.read_text())

    def save(self, record: dict[str, Any]) -> None:
        _write_private(self.cred_file, record)

    def clear(self) -> None:
        self.cred_file.unlink(missing_ok=True)


class ChatGPTPlanBackend:
    name = "chatgpt_plan"
    provider = "openai"
    access = "subscription"

    def __init__(self, store: ChatGPTStore, timeout_s: float = 300.0, http: httpx.AsyncClient | None = None):
        self.store = store
        self.timeout_s = timeout_s
        self._http = http or httpx.AsyncClient(timeout=30)
        self._refresh_lock = asyncio.Lock()

    def connected(self) -> bool:
        record = self.store.load()
        return bool(record and PLAN_SCOPE in record.get("scopes", []))

    def account(self) -> dict[str, Any] | None:
        record = self.store.load()
        return {"email": record.get("email")} if record else None

    async def _access_token(self) -> str:
        record = self.store.load()
        if not record:
            raise BackendError(
                "no_access_for_provider",
                "ChatGPT plan is not connected. Run `muse-connector-chatgpt-login` on the connector's machine.",
            )
        if PLAN_SCOPE not in record.get("scopes", []):
            raise BackendError(
                "no_access_for_provider",
                "ChatGPT plan usage was not granted for this connection. Sign in again and allow plan usage.",
            )
        expires_at = record.get("saved_at_epoch", 0) + int(record.get("expires_in", 0))
        if expires_at - REFRESH_MARGIN_S > time.time():
            return record["access_token"]
        async with self._refresh_lock:
            record = self.store.load() or record  # another task may have refreshed already
            expires_at = record.get("saved_at_epoch", 0) + int(record.get("expires_in", 0))
            if expires_at - REFRESH_MARGIN_S > time.time():
                return record["access_token"]
            return await self._refresh(record)

    async def _refresh(self, record: dict[str, Any]) -> str:
        resp = await self._http.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "client_id": record["client_id"],
                "refresh_token": record["refresh_token"],
                "resource": RESOURCE,
            },
        )
        if resp.status_code != 200:
            raise BackendError(
                "no_access_for_provider",
                "ChatGPT sign-in expired or was revoked. Run `muse-connector-chatgpt-login` again.",
            )
        tokens = resp.json()
        record.update(
            access_token=tokens["access_token"],
            refresh_token=tokens.get("refresh_token", record["refresh_token"]),
            expires_in=tokens.get("expires_in", 3600),
            saved_at_epoch=time.time(),
        )
        if tokens.get("scope"):
            record["scopes"] = sorted(tokens["scope"].split())
        self.store.save(record)
        return record["access_token"]

    def _client(self, token: str) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(api_key=token, base_url=RESOURCE, timeout=self.timeout_s, max_retries=0)

    async def complete(self, req: Request) -> Completion:
        client = self._client(await self._access_token())
        text_parts: list[str] = []
        final = None
        try:
            stream = await client.responses.create(
                model=req.model,
                instructions=req.system,
                input=[{"role": m.role, "content": m.content} for m in req.messages],
                max_output_tokens=req.max_tokens,
                store=False,
                stream=True,
            )
            async for event in stream:
                if event.type == "response.output_text.delta":
                    text_parts.append(event.delta)
                elif event.type == "response.failed":
                    error = event.response.error
                    code = error.code if error else "unknown_error"
                    if code in USAGE_LIMIT_CODES:
                        raise BackendError("provider_limit_reached", f"ChatGPT plan usage limit reached ({code}).")
                    raise BackendError("provider_error", f"ChatGPT request failed ({code}).")
                elif event.type in ("response.completed", "response.incomplete"):
                    final = event.response
        except openai.AuthenticationError as e:
            raise BackendError("no_access_for_provider", "ChatGPT sign-in is no longer valid. Sign in again.") from e
        except openai.NotFoundError as e:
            raise BackendError("unknown_model", f"Model '{req.model}' is not available on this ChatGPT plan.") from e
        except openai.RateLimitError as e:
            raise BackendError("provider_limit_reached", "ChatGPT plan usage limit reached.") from e
        except openai.APIError as e:
            raise BackendError("provider_error", "ChatGPT request failed.") from e
        if final is None:
            raise BackendError("provider_error", "ChatGPT stream ended before the response completed.")
        usage = final.usage
        return Completion(
            text="".join(text_parts),
            model=final.model or req.model,
            backend=self.name,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            stop_reason=final.status,
        )

    async def list_models(self) -> list[ModelInfo]:
        if not self.connected():
            return []
        try:
            token = await self._access_token()
            resp = await self._http.get(f"{RESOURCE}/models", headers={"Authorization": f"Bearer {token}"})
            resp.raise_for_status()
        except (BackendError, httpx.HTTPError):
            return []
        return [
            ModelInfo(m["slug"], self.provider, self.name, m.get("display_name"))
            for m in resp.json().get("models", [])
            if m.get("visibility") == "list"
        ]
