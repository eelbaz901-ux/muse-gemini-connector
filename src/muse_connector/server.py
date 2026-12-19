"""MuseAiConnector MCP server: tools + transports."""

import argparse
import asyncio
import json
import urllib.error
import urllib.request
import uuid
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
from . import imaging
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

    # ---- product photo editing -------------------------------------------------
    edits_dir = settings.data_dir / "edits"
    edits_index = settings.data_dir / "edits.jsonl"

    def _record(edit_id: str, filename: str, preset: str, instruction: str, source: str, note: str,
                width: int, height: int) -> dict:
        row = {
            "edit_id": edit_id,
            "file": filename,
            "url": f"{base}/edits/{filename}",
            "preset": preset,
            "instruction": instruction,
            "source": source,
            "note": note,
            "width": width,
            "height": height,
            "created_at": imaging.stamp(),
        }
        edits_dir.mkdir(parents=True, exist_ok=True)
        with edits_index.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def _recent(limit: int = 20) -> list[dict]:
        if not edits_index.exists():
            return []
        lines = edits_index.read_text(encoding="utf-8").splitlines()[-limit:]
        out = []
        for line in reversed(lines):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def _find(edit_id: str) -> dict | None:
        for row in _recent(500):
            if row.get("edit_id") == edit_id:
                return row
        return None

    def _fetch(url: str) -> tuple[bytes, str]:
        req = urllib.request.Request(url, headers={"User-Agent": "MuseConnector/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read(), (resp.headers.get("Content-Type") or "image/jpeg")
        except urllib.error.HTTPError as e:
            raise imaging.EditError(f"could not download the photo (HTTP {e.code})") from e
        except urllib.error.URLError as e:
            raise imaging.EditError(f"could not reach the photo: {e.reason}") from e

    def _run_edit(image_url: str | None, source_edit_id: str | None, instruction: str, preset: str) -> dict:
        from PIL import Image
        import io as _io

        preset = preset or "auto"
        if preset == "auto":
            preset = imaging.infer_preset(instruction)
        if preset not in imaging.PRESETS:
            raise imaging.EditError(f"unknown preset '{preset}'; use one of {', '.join(imaging.PRESETS)}")

        source_label = image_url or ""
        raw = None
        if source_edit_id:
            row = _find(source_edit_id)
            if not row:
                raise imaging.EditError(f"no edit with id {source_edit_id}")
            with open(settings.data_dir / "edits" / row["file"], "rb") as f:
                raw = f.read()
            source_label = row["url"]
        if raw is None:
            if not image_url:
                raise imaging.EditError("give image_url or source_edit_id")
            raw, _ctype = _fetch(image_url)

        note = ""
        try:
            src = Image.open(_io.BytesIO(raw))
            src.load()
        except Exception as e:  # noqa: BLE001
            raise imaging.EditError(f"that URL is not a readable image: {e}") from e

        if preset in ("remove_background", "unify_background_cream"):
            cut = imaging.cut_out(raw, "photo.png", settings.hf_token)
            ok, why = imaging.mask_quality(cut)
            if not ok:
                note = f"left as is: {why}. The photo was returned unchanged rather than with a bad cut."
                result = src.convert("RGB")
            else:
                result = imaging.on_cream(cut)
                note = "background removed; the product pixels are untouched and placed on the store cream with a soft shadow"
            result = imaging.pad_to_ratio(result, 4 / 5)
        elif preset == "crop_4x5":
            result = imaging.pad_to_ratio(src.convert("RGB"), 4 / 5)
            note = "padded to 4:5 without cropping any of the product"
        else:
            result = imaging.square(src.convert("RGB"))
            note = "square thumbnail on the store cream"

        data, ext, _mime = imaging.encode(result, "JPEG")
        edit_id = uuid.uuid4().hex[:12]
        filename = f"{edit_id}.{ext}"
        edits_dir.mkdir(parents=True, exist_ok=True)
        (edits_dir / filename).write_bytes(data)
        return _record(edit_id, filename, preset, instruction, source_label, note, result.width, result.height)

    @mcp.tool(
        title="Edit a product photo",
        description="Edits a product photo without regenerating it: background removal onto the store cream,"
        " 4:5 padding, or a square thumbnail. Pass an image URL (or the edit_id of a previous edit) and"
        " either a preset or a plain-language instruction. The garment itself is never reshaped, recoloured"
        " or smoothed - only what is behind it changes. Returns a public https URL of the result plus a note."
        " If the cut is not clean the original comes back unchanged with the reason.",
        annotations=SEND,
    )
    async def edit_product_photo(
        image_url: Annotated[str | None, Field(description="Public URL of the photo to edit.")] = None,
        source_edit_id: Annotated[str | None, Field(description="Edit this earlier result instead of a new URL.")] = None,
        instruction: Annotated[str, Field(description="Plain-language instruction, e.g. 'remove the background'.")] = "",
        preset: Annotated[
            Literal["auto", "remove_background", "unify_background_cream", "crop_4x5", "square_thumb"],
            Field(description="auto reads the instruction; or name the operation directly."),
        ] = "auto",
    ) -> dict:
        current_user(require_invoke=True)
        try:
            row = await asyncio.to_thread(_run_edit, image_url, source_edit_id, instruction, preset)
        except imaging.EditError as e:
            raise ToolError(f"edit_failed: {e}") from e
        return row

    @mcp.tool(
        title="List recent photo edits",
        description="Recent edited product photos with their public URLs, the preset and instruction used, and the"
        " source photo, so two versions can be compared.",
        annotations=READ,
    )
    async def list_edits(
        limit: Annotated[int, Field(ge=1, le=100, description="How many recent edits to return.")] = 10,
    ) -> dict:
        current_user()
        rows = _recent(limit)
        return {"count": len(rows), "edits": rows}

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
    from starlette.staticfiles import StaticFiles

    edits_dir = settings.data_dir / "edits"
    edits_dir.mkdir(parents=True, exist_ok=True)
    starlette_app.mount("/edits", StaticFiles(directory=str(edits_dir)), name="edits")
    uvicorn.run(starlette_app, host=settings.host, port=settings.port, proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
