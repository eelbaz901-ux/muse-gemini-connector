"""Browser pages: OAuth login/consent, /connect (credentials), legal pages."""

import hmac
import html
import secrets

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from ..auth.oauth import SCOPE_INVOKE, SCOPE_READ
from ..core.app import OWNER_ID, App
from ..core.router import KEY_PROVIDERS

SESSION_COOKIE = "mac_session"
SESSION_TTL_S = 12 * 3600

CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#57534e;--card:#fff;--line:#e7e5e4;--accent:#2563eb;--ok:#15803d;--bad:#b91c1c}
@media (prefers-color-scheme:dark){:root{--bg:#0c0a09;--fg:#e7e5e4;--muted:#a8a29e;--card:#1c1917;--line:#292524;--accent:#60a5fa;--ok:#4ade80;--bad:#f87171}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:640px;margin:0 auto;padding:32px 16px}h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.1rem;margin:24px 0 8px}
.muted{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
input[type=password],input[type=text]{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
button{padding:8px 14px;border:0;border-radius:6px;background:var(--accent);color:#fff;font-weight:600;cursor:pointer}
button.secondary{background:transparent;color:var(--fg);border:1px solid var(--line)}button.danger{background:var(--bad)}
.row{display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap}.ok{color:var(--ok)}.bad{color:var(--bad)}
code{font-size:.9em}label{display:block;margin:6px 0}
"""


def page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(
        f"<!doctype html><html lang=en><head><meta charset=utf-8>"
        f"<meta name=viewport content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
        f"<style>{CSS}</style></head><body><main>{body}</main></body></html>",
        status_code=status,
    )


def esc(value: object) -> str:
    return html.escape(str(value or ""))


def key_row(provider: str, label: str, connected: bool, csrf: str) -> str:
    status = "<span class=ok>connected</span>" if connected else "<span class=muted>not set</span>"
    remove = (
        f"<form method=post action=/connect/key/delete><input type=hidden name=csrf value='{csrf}'>"
        f"<input type=hidden name=provider value={provider}><button class=secondary>Remove</button></form>"
        if connected
        else ""
    )
    field_type = "text" if provider == "ollama" else "password"
    return (
        f"<div class=card><div class=row><b>{esc(label)}</b>{status}</div>"
        f"<form method=post action=/connect/key class=row><input type=hidden name=csrf value='{csrf}'>"
        f"<input type=hidden name=provider value={provider}>"
        f"<input type={field_type} name=value placeholder='{'Replace' if connected else 'Add'}' autocomplete=off required>"
        f"<button>Save</button></form>{remove}</div>"
    )


def subscriptions_section(conns: dict) -> str:
    if "claude_subscription" not in conns:
        return ""
    cc = conns["claude_subscription"]
    if cc.get("logged_in"):
        cc_status = f"<span class=ok>signed in ({esc(cc.get('subscription'))})</span>"
    elif cc.get("installed"):
        cc_status = "<span class=bad>not signed in</span> — run <code>claude auth login</code> on this machine"
    else:
        cc_status = "<span class=muted>Claude Code not installed</span>"
    gpt = conns["chatgpt_plan"]
    gpt_status = (
        f"<span class=ok>connected ({esc(gpt.get('account'))})</span>"
        " · <a href='https://chatgpt.com/#settings' target=_blank rel=noopener>Manage usage</a>"
        if gpt["connected"]
        else "<span class=muted>not connected</span> — run <code>muse-connector-chatgpt-login</code> on this machine"
    )
    return (
        "<h2>Subscriptions on this machine</h2>"
        f"<div class=card><div class=row><b>Claude (via Claude Code)</b></div>{cc_status}</div>"
        f"<div class=card><div class=row><b>ChatGPT plan (Continue with ChatGPT)</b></div>{gpt_status}</div>"
    )


def register(mcp, app: App) -> None:
    s = app.settings
    secure_cookie = s.public_url.startswith("https://")

    def new_session(response: Response, user_id: str) -> None:
        sid = secrets.token_urlsafe(32)
        app.db.kv_put("web_session", sid, {"user_id": user_id, "csrf": secrets.token_urlsafe(16)}, SESSION_TTL_S)
        response.set_cookie(
            SESSION_COOKIE, sid, max_age=SESSION_TTL_S, httponly=True, secure=secure_cookie, samesite="lax"
        )

    def session(request: Request) -> dict | None:
        sid = request.cookies.get(SESSION_COOKIE)
        return app.db.kv_get("web_session", sid) if sid else None

    def check_password(password: str) -> bool:
        return bool(s.owner_password) and hmac.compare_digest(password.encode(), s.owner_password.encode())

    def login_form(pending: str = "", error: str = "") -> str:
        err = f"<p class=bad>{esc(error)}</p>" if error else ""
        if s.self_hosted:
            return (
                f"{err}<form method=post action=/login><input type=hidden name=pending value='{esc(pending)}'>"
                "<label>Owner password<input type=password name=password autocomplete=current-password required></label>"
                + (
                    "<label><input type=checkbox name=invoke checked> Allow sending prompts to models"
                    " (without this, the connection is read-only)</label>"
                    if pending
                    else ""
                )
                + "<p><button>Sign in</button></p></form>"
            )
        if not app.google.configured:
            return "<p class=bad>Sign-in is not configured on this server.</p>"
        return f"{err}<p><a href='/auth/google/start?pending={esc(pending)}'><button type=button>Continue with Google</button></a></p>"

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request) -> Response:
        return JSONResponse({"ok": True, "mode": s.mode})

    @mcp.custom_route("/", methods=["GET"])
    async def index(request: Request) -> Response:
        return page(
            "MuseAiConnector",
            "<h1>MuseAiConnector</h1><p class=muted>Lets Meta Muse ask other AI models — Claude, GPT, Gemini and more —"
            " using your own API keys or your own AI subscriptions.</p>"
            f"<div class=card><b>MCP endpoint</b><br><code>{esc(s.public_url.rstrip('/'))}/mcp</code><br>"
            "<span class=muted>Transport: streamable HTTP · Auth: OAuth</span></div>"
            "<p><a href=/connect>Manage connections</a> · <a href=/privacy>Privacy</a> · <a href=/terms>Terms</a></p>",
        )

    @mcp.custom_route("/login", methods=["GET"])
    async def login_get(request: Request) -> Response:
        pending_id = request.query_params.get("pending", "")
        pending = app.oauth.pending(pending_id) if pending_id else None
        if pending_id and not pending:
            return page("Expired", "<h1>Request expired</h1><p>Start connecting again from Muse.</p>", 400)
        intro = (
            f"<p><b>{esc(pending.get('client_name') or 'An MCP client')}</b> wants to use MuseAiConnector on your behalf:"
            " list your available models and send prompts to them with your connected keys and subscriptions.</p>"
            if pending
            else ""
        )
        deny = (
            f"<form method=post action=/login/deny><input type=hidden name=pending value='{esc(pending_id)}'>"
            "<button class=secondary>Cancel</button></form>"
            if pending
            else ""
        )
        return page("Sign in", f"<h1>Sign in</h1>{intro}<div class=card>{login_form(pending_id)}</div>{deny}")

    @mcp.custom_route("/login", methods=["POST"])
    async def login_post(request: Request) -> Response:
        if not s.self_hosted:
            return page("Not allowed", "<p>Use Google sign-in.</p>", 400)
        form = await request.form()
        pending_id = str(form.get("pending", ""))
        if not check_password(str(form.get("password", ""))):
            return page("Sign in", f"<h1>Sign in</h1><div class=card>{login_form(pending_id, 'Wrong password.')}</div>", 401)
        app.db.get_or_create_user(OWNER_ID)
        if pending_id:
            scopes = [SCOPE_READ] + ([SCOPE_INVOKE] if form.get("invoke") else [])
            try:
                target = app.oauth.complete_authorization(pending_id, OWNER_ID, scopes)
            except ValueError as e:
                return page("Expired", f"<p>{esc(e)}</p>", 400)
        else:
            target = "/connect"
        response = RedirectResponse(target, status_code=302)
        new_session(response, OWNER_ID)
        return response

    @mcp.custom_route("/login/deny", methods=["POST"])
    async def login_deny(request: Request) -> Response:
        form = await request.form()
        target = app.oauth.deny_authorization(str(form.get("pending", "")))
        return RedirectResponse(target or "/", status_code=302)

    @mcp.custom_route("/auth/google/start", methods=["GET"])
    async def google_start(request: Request) -> Response:
        if s.self_hosted or not app.google.configured:
            return page("Not available", "<p>Google sign-in is not enabled.</p>", 404)
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        app.db.kv_put("google_state", state, {"nonce": nonce, "pending": request.query_params.get("pending", "")}, 600)
        return RedirectResponse(await app.google.authorize_url(state, nonce), status_code=302)

    @mcp.custom_route("/auth/google/callback", methods=["GET"])
    async def google_callback(request: Request) -> Response:
        state = request.query_params.get("state", "")
        saved = app.db.kv_get("google_state", state)
        if not saved or "code" not in request.query_params:
            return page("Sign-in failed", "<p>Sign-in failed or expired. Try again.</p>", 400)
        app.db.kv_delete("google_state", state)
        try:
            claims = await app.google.exchange(request.query_params["code"], saved["nonce"])
        except Exception:
            return page("Sign-in failed", "<p>Could not verify your Google sign-in.</p>", 400)
        user_id = f"google:{claims['sub']}"
        user = app.db.get_or_create_user(user_id, claims.get("email"))
        await app.billing.sync_user(user["user_token"], claims.get("email"))
        target = "/connect"
        if saved["pending"]:
            try:
                target = app.oauth.complete_authorization(saved["pending"], user_id, [SCOPE_READ, SCOPE_INVOKE])
            except ValueError as e:
                return page("Expired", f"<p>{esc(e)}</p>", 400)
        response = RedirectResponse(target, status_code=302)
        new_session(response, user_id)
        return response

    @mcp.custom_route("/connect", methods=["GET"])
    async def connect(request: Request) -> Response:
        sess = session(request)
        if not sess:
            return page("Sign in", f"<h1>Sign in</h1><div class=card>{login_form()}</div>")
        user_id = sess["user_id"]
        conns = await app.router.connections(user_id)
        csrf = esc(sess["csrf"])

        rows = [key_row(provider, label, conns[f"{provider}_key"]["connected"], csrf) for provider, label in KEY_PROVIDERS.items()]
        subs = subscriptions_section(conns)

        plan = await app.billing.plan_for(app.user_context(user_id).user_token)
        body = (
            "<h1>Connections</h1><p class=muted>Keys are encrypted at rest and never shown again or returned to Muse.</p>"
            f"{subs}<h2>API keys</h2>{''.join(rows)}"
            f"<h2>Plan</h2><div class=card>{esc(plan.price_note)}</div>"
            "<h2>Your data</h2><div class=card><p>Delete your account, stored keys, sessions and usage counters.</p>"
            f"<form method=post action=/account/delete><input type=hidden name=csrf value='{csrf}'>"
            "<button class=danger>Delete my data</button></form></div>"
            "<p class=muted><a href=/privacy>Privacy</a> · <a href=/terms>Terms</a></p>"
        )
        return page("Connections", body)

    async def authed_form(request: Request) -> tuple[dict, dict] | None:
        sess = session(request)
        if not sess:
            return None
        form = dict(await request.form())
        if not hmac.compare_digest(str(form.get("csrf", "")), sess["csrf"]):
            return None
        return sess, form

    @mcp.custom_route("/connect/key", methods=["POST"])
    async def connect_key(request: Request) -> Response:
        auth = await authed_form(request)
        if not auth:
            return RedirectResponse("/connect", status_code=303)
        sess, form = auth
        provider, value = str(form.get("provider", "")), str(form.get("value", ""))
        if provider in KEY_PROVIDERS and value.strip():
            app.router.set_credential(sess["user_id"], provider, value)
        return RedirectResponse("/connect", status_code=303)

    @mcp.custom_route("/connect/key/delete", methods=["POST"])
    async def connect_key_delete(request: Request) -> Response:
        auth = await authed_form(request)
        if auth:
            sess, form = auth
            app.db.delete_credential(sess["user_id"], str(form.get("provider", "")))
        return RedirectResponse("/connect", status_code=303)

    @mcp.custom_route("/account/delete", methods=["POST"])
    async def account_delete(request: Request) -> Response:
        auth = await authed_form(request)
        if not auth:
            return RedirectResponse("/connect", status_code=303)
        sess, _ = auth
        app.db.delete_user_data(sess["user_id"])
        app.db.kv_delete("web_session", request.cookies.get(SESSION_COOKIE, ""))
        response = page("Deleted", "<h1>Your data was deleted</h1><p>Remove the connector in Muse to finish.</p>")
        response.delete_cookie(SESSION_COOKIE)
        return response

    @mcp.custom_route("/privacy", methods=["GET"])
    async def privacy(request: Request) -> Response:
        return page(
            "Privacy",
            "<h1>Privacy policy</h1>"
            "<p>MuseAiConnector forwards the prompts you send through Muse to the AI provider you choose, using your own"
            " credentials, and returns the answer.</p>"
            "<h2>What we store</h2><ul><li>Your account identifier (and email when signing in with Google).</li>"
            "<li>Your provider API keys, encrypted at rest.</li><li>OAuth tokens for your Muse connection.</li>"
            "<li>Daily usage counters per provider (number of calls and tokens).</li></ul>"
            "<h2>What we never store</h2><ul><li>Prompts, conversation content or model responses.</li>"
            "<li>Claude.ai credentials — the Claude subscription path runs Claude Code under your own login.</li></ul>"
            "<h2>Sharing</h2><p>We do not sell your data or use it to train models. Prompts go only to the provider you"
            " select, under that provider's terms.</p>"
            "<h2>Deletion</h2><p>Delete everything at any time from <a href=/connect>Connections</a>. Removing the connector"
            " in Muse revokes its tokens.</p>"
            f"<h2>Contact</h2><p>{esc(s.support_email)}</p>",
        )

    @mcp.custom_route("/terms", methods=["GET"])
    async def terms(request: Request) -> Response:
        return page(
            "Terms",
            "<h1>Terms of use</h1>"
            "<p>MuseAiConnector is a connector to AI providers you already have access to. You are responsible for"
            " complying with each provider's terms; usage counts against your own provider plan or API billing.</p>"
            "<p>The connector does not work around any provider's or Muse's usage limits: when a limit is reached,"
            " the error is returned to you.</p>"
            "<p>Price: free during early access. Any future paid plan will be announced on this page and in the"
            " connector's account status before it applies.</p>"
            "<p>Availability follows Meta Muse availability (currently the United States and Canada).</p>"
            "<p>The service is provided as is, without warranty.</p>"
            f"<p>Contact: {esc(s.support_email)}</p>",
        )
