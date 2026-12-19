"""Claude via the user's own Claude subscription, by running the unmodified
Claude Code CLI on this machine in headless mode (`claude -p`).

Anthropic's terms allow an end user to sign in to the unmodified Claude Code
binary with their own subscription; they do not allow third parties to collect,
store or relay Claude.ai credentials. So this backend:
  * only runs in self-hosted mode, on the owner's own machine,
  * never reads Claude Code's credential store (login is `claude auth login`,
    done by the user through Anthropic's own flow),
  * runs Claude Code with no tools, no MCP servers and no saved sessions.
"""

import asyncio
import json
import os
import shutil
import tempfile

from .base import BackendError, Completion, ModelInfo, Request

MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
DEFAULT_SYSTEM = "You are a helpful assistant answering a request relayed from another AI assistant."


def _render_prompt(req: Request) -> str:
    if len(req.messages) == 1:
        return req.messages[0].content
    parts = [f"<{m.role}>\n{m.content}\n</{m.role}>" for m in req.messages]
    return "Conversation so far:\n\n" + "\n\n".join(parts) + "\n\nReply as the assistant to the last user message."


class ClaudeCodeBackend:
    name = "claude_code"
    provider = "claude"
    access = "subscription"

    def __init__(self, claude_bin: str = "claude", timeout_s: int = 300):
        self.claude_bin = claude_bin
        self.timeout_s = timeout_s

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        # An API key in the environment would make Claude Code bill the key instead of
        # the user's subscription; this backend is the subscription path.
        for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            env.pop(var, None)
        return env

    async def _run(self, args: list[str], stdin: str | None, timeout: float) -> tuple[int, str, str]:
        if not shutil.which(self.claude_bin):
            raise BackendError("no_access_for_provider", "Claude Code is not installed on this machine.")
        with tempfile.TemporaryDirectory(prefix="muse-claude-") as cwd:
            proc = await asyncio.create_subprocess_exec(
                self.claude_bin,
                *args,
                cwd=cwd,
                env=self._env(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(
                    proc.communicate(stdin.encode() if stdin is not None else None), timeout
                )
            except TimeoutError as e:
                proc.kill()
                await proc.wait()
                raise BackendError("provider_error", f"Claude Code did not answer within {timeout:.0f}s.") from e
        return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")

    async def status(self) -> dict:
        """Login state reported by Claude Code itself (no credential files are read)."""
        try:
            code, out, _ = await self._run(["auth", "status", "--json"], None, 30)
        except BackendError as e:
            return {"installed": False, "logged_in": False, "detail": e.message}
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            return {"installed": True, "logged_in": False, "detail": "Unexpected `claude auth status` output."}
        return {
            "installed": True,
            "logged_in": bool(data.get("loggedIn")) and data.get("authMethod") == "claude.ai",
            "auth_method": data.get("authMethod"),
            "subscription": data.get("subscriptionType"),
        }

    async def complete(self, req: Request) -> Completion:
        args = [
            "-p",
            "--output-format", "json",
            "--model", req.model,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--no-session-persistence",
            "--system-prompt", req.system or DEFAULT_SYSTEM,
        ]  # fmt: skip
        code, out, err = await self._run(args, _render_prompt(req), self.timeout_s)
        try:
            data = json.loads(out)
        except json.JSONDecodeError as e:
            if "login" in (out + err).lower() or "auth" in (out + err).lower():
                raise BackendError(
                    "no_access_for_provider",
                    "Claude Code is not signed in. Run `claude auth login` on the connector's machine.",
                ) from e
            raise BackendError("provider_error", f"Claude Code failed (exit {code}).") from e

        result = data.get("result") or ""
        if data.get("is_error"):
            lowered = result.lower()
            if "limit" in lowered:
                raise BackendError("provider_limit_reached", f"Claude subscription limit reached: {result[:300]}")
            if "log in" in lowered or "login" in lowered or "auth" in lowered:
                raise BackendError(
                    "no_access_for_provider",
                    "Claude Code is not signed in. Run `claude auth login` on the connector's machine.",
                )
            raise BackendError("provider_error", f"Claude Code error: {result[:300]}")

        usage = data.get("usage") or {}
        model_usage = data.get("modelUsage") or {}
        model = next(iter(model_usage), req.model)
        return Completion(
            text=result,
            model=model,
            backend=self.name,
            input_tokens=int(usage.get("input_tokens", 0)) + int(usage.get("cache_read_input_tokens", 0))
            + int(usage.get("cache_creation_input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            stop_reason=data.get("stop_reason"),
        )

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(m, self.provider, self.name) for m in MODELS]
