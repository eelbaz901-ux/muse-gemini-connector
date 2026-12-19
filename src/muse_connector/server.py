"""MuseAiConnector MCP server: tools + transports."""

import argparse
import asyncio
from datetime import date, timedelta
from typing import Annotated, Literal
from urllib.parse import urlparse

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import Field

from . import __version__
from .auth.oauth import ALL_SCOPES, SCOPE_INVOKE, SCOPE_READ
from .backends.base import BackendError, Completion, Message
from .config import Settings, get_settings
from .core.app import OWNER_ID, App
from .core.router import PROVIDERS, UserContext
from .web import pages

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
SEND = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)

TaskKind = Literal["code", "long_document", "quick", "general"]


def _messages(prompt: str, context: str | None) -> list[Message]:
    content = f"{context}\n\n---\n\n{prompt}" if context else prompt
    return [Message(role="user", content=content)]


def _result(c: Completion) -> dict:
    return {
        "model": c.model,
        "via": c.backend,
        "answer": c.text,
        "usage": {"input_tokens": c.input_tokens, "output_tokens": c.output_tokens, "estimated_cost_usd": round(c.cost_usd, 6)},
    }


def build_server(settings: Settings, transport: str) -> tuple[MCPServer, App]:
    app = App(settings)
    use_auth = transport != "stdio"
    base = settings.public_url.rstrip("/")
    auth = (
        AuthSettings(
            issuer_url=base,
            resource_server_url=f"{base}/mcp",
            validate_token_resource=False,
            service_documentation_url=f"{base}/",
            client_registration_options=ClientRegistrationOptions(
                enabled=True, valid_scopes=ALL_SCOPES, default_scopes=ALL_SCOPES
            ),
            revocation_options=RevocationOptions(enabled=True),
            required_scopes=[SCOPE_READ],
        )
        if use_auth
        else None
    )
    mcp = MCPServer(
        name="MuseAiConnector",
        title="AI Model Connector",
        description="Ask Claude, GPT, Gemini and other models using your own API keys or AI subscriptions.",
        version=__version__,
        website_url=base,
        auth=auth,
        auth_server_provider=app.oauth if use_auth else None,
    )

    def current_user(require_invoke: bool = False) -> UserContext:
        token = get_access_token()
        if token is None:
            if use_auth or not settings.self_hosted:
                raise ToolError("unauthorized: no access token")
            return app.user_context(OWNER_ID)
        if require_invoke and SCOPE_INVOKE not in token.scopes:
            raise ToolError("read_only_connection: this connection was granted read-only access")
        return app.user_context(token.subject or "")

    def fail(e: BackendError) -> ToolError:
        return ToolError(f"{e.code}: {e.message}")

    @mcp.tool(
        title="List available models",
        description="Lists the AI models this connector can reach for the signed-in user, and the access method"
        " for each (API key or subscription). Returns model ids usable as 'provider:model'.",
        annotations=READ,
    )
    async def list_models(
        provider: Annotated[
            Literal["claude", "openai", "gemini", "openrouter", "ollama"] | None,
            Field(description="Only list models from this provider."),
        ] = None,
    ) -> dict:
        user = current_user()
        models = await app.router.list_models(user.user_id)
        if provider:
            models = [m for m in models if m.provider == provider]
        return {
            "models": [
                {"ref": f"{m.provider}:{m.id}", "name": m.display_name or m.id, "via": m.backend} for m in models
            ],
            "count": len(models),
        }

    @mcp.tool(
        title="Ask a model",
        description="Sends a prompt (with optional context) to one AI model and returns its answer and token usage."
        " The prompt is sent to the chosen provider using the user's own credentials.",
        annotations=SEND,
    )
    async def ask_model(
        model: Annotated[str, Field(description="Model reference, e.g. 'claude:claude-opus-5-5', 'openai:gpt-6.1-sol', 'gemini:gemini-4-argon'.")],
        prompt: Annotated[str, Field(description="The request for the model.")],
        context: Annotated[str | None, Field(description="Supporting material (document text, code, notes).")] = None,
        system: Annotated[str | None, Field(description="Optional system instructions for the model.")] = None,
        max_tokens: Annotated[int | None, Field(ge=1, le=128000, description="Maximum answer length in tokens.")] = None,
        via: Annotated[
            Literal["auto", "subscription", "api_key"],
            Field(description="Access method. 'auto' uses a connected subscription first, then an API key."),
        ] = "auto",
    ) -> dict:
        user = current_user(require_invoke=True)
        try:
            c = await app.router.complete(user, model, _messages(prompt, context), system, max_tokens, via)
        except BackendError as e:
            raise fail(e) from e
        return _result(c)

    @mcp.tool(
        title="Compare models",
        description="Sends the same prompt to 2-4 AI models in parallel and returns each answer side by side."
        " A model that fails is reported with its error instead of an answer.",
        annotations=SEND,
    )
    async def compare_models(
        models: Annotated[list[str], Field(min_length=2, max_length=4, description="Model references to compare.")],
        prompt: Annotated[str, Field(description="The request sent to every model.")],
        context: Annotated[str | None, Field(description="Supporting material sent with the prompt.")] = None,
        system: Annotated[str | None, Field(description="Optional system instructions for every model.")] = None,
        max_tokens: Annotated[int | None, Field(ge=1, le=128000)] = None,
    ) -> dict:
        user = current_user(require_invoke=True)
        msgs = _messages(prompt, context)
        results = await asyncio.gather(
            *(app.router.complete(user, m, msgs, system, max_tokens) for m in models), return_exceptions=True
        )
        out = []
        for ref, r in zip(models, results, strict=True):
            if isinstance(r, Completion):
                out.append({"ref": ref, **_result(r)})
            elif isinstance(r, BackendError):
                out.append({"ref": ref, **r.as_dict()})
            else:
                out.append({"ref": ref, "error": "provider_error", "message": "Unexpected error."})
        return {"results": out}

    @mcp.tool(
        title="Route a task",
        description="Picks a model for the task kind using the connector's routing rules"
        " (configured by the user) and sends the prompt to it. Returns the answer and which model handled it.",
        annotations=SEND,
    )
    async def route_task(
        task_kind: Annotated[TaskKind, Field(description="code, long_document, quick or general.")],
        prompt: Annotated[str, Field(description="The request for the model.")],
        context: Annotated[str | None, Field(description="Supporting material sent with the prompt.")] = None,
    ) -> dict:
        user = current_user(require_invoke=True)
        model = settings.routes.get(task_kind) or settings.routes["general"]
        try:
            c = await app.router.complete(user, model, _messages(prompt, context))
        except BackendError as e:
            raise fail(e) from e
        return {"task_kind": task_kind, "routed_to": model, **_result(c)}

    @mcp.tool(
        title="Usage report",
        description="Returns call counts and token usage per access method for a recent period."
        " Cost is estimated only for API-key calls; subscription calls count against the user's own plan.",
        annotations=READ,
    )
    async def usage_report(
        days: Annotated[int, Field(ge=1, le=365, description="Number of days to include, ending today.")] = 30,
    ) -> dict:
        user = current_user()
        end = date.today()
        start = end - timedelta(days=days - 1)
        rows = app.db.usage_between(user.user_id, start.isoformat(), end.isoformat())
        for row in rows:
            row["cost_usd"] = round(row["cost_usd"] or 0.0, 6)
        return {"from": start.isoformat(), "to": end.isoformat(), "by_backend": rows}

    @mcp.tool(
        title="Account status",
        description="Returns the connector mode, the user's plan and limits, pricing, which providers are connected,"
        " and the link for managing connections.",
        annotations=READ,
    )
    async def account_status() -> dict:
        user = current_user()
        plan = await app.billing.plan_for(user.user_token)
        return {
            "mode": settings.mode,
            "plan": plan.name,
            "pricing": plan.price_note,
            "daily_call_limit": plan.daily_calls,
            "rate_limit_per_minute": settings.rate_limit_per_minute,
            "connections": await app.router.connections(user.user_id),
            "providers": list(PROVIDERS),
            "manage_url": f"{base}/connect",
            "region_note": "Meta Muse is available in the United States and Canada.",
        }

    pages.register(mcp, app)
    return mcp, app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MuseAiConnector MCP server")
    parser.add_argument("--transport", choices=["http", "stdio"], default="http")
    args = parser.parse_args()
    settings = get_settings()
    if args.transport == "stdio":
        if not settings.self_hosted:
            raise SystemExit("stdio transport is only available in self_hosted mode")
        mcp, _ = build_server(settings, "stdio")
        mcp.run("stdio")
        return
    if not settings.master_key:
        raise SystemExit("Set MASTER_KEY in .env (see .env.example)")
    if settings.self_hosted and not settings.owner_password:
        raise SystemExit("Set OWNER_PASSWORD in .env (see .env.example)")
    import uvicorn

    mcp, _ = build_server(settings, "http")
    public_host = urlparse(settings.public_url).netloc
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[public_host, f"127.0.0.1:{settings.port}", f"localhost:{settings.port}"],
        allowed_origins=[settings.public_url.rstrip("/"), f"http://localhost:{settings.port}"],
    )
    starlette_app = mcp.streamable_http_app(host=settings.host, transport_security=security)
    uvicorn.run(starlette_app, host=settings.host, port=settings.port, proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
