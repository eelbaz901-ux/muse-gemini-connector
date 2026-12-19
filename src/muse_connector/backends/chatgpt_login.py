"""One-time "Continue with ChatGPT" sign-in for the chatgpt_plan backend.

Runs OpenAI's documented loopback flow: starts a listener on 127.0.0.1, opens the
browser, exchanges the code with PKCE, validates the ID token and saves the
credential record (0600) under DATA_DIR/chatgpt/.

On a remote VPS, forward the callback port first so the browser on your laptop
reaches the VPS listener, then run the command on the VPS:
    ssh -L 1455:127.0.0.1:1455 you@vps   # then: muse-connector-chatgpt-login --no-browser
"""

import argparse
import base64
import hashlib
import http.server
import secrets
import threading
import time
import urllib.parse
import webbrowser
from typing import Any

import httpx
import jwt

from ..config import get_settings
from .chatgpt_plan import (
    APP_NAME,
    AUTH_BASE,
    AUTHORIZE_URL,
    PLAN_SCOPE,
    RESOURCE,
    SCOPES,
    TOKEN_URL,
    ChatGPTStore,
)

CALLBACK_PATH = "/auth/callback"


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def build_authorize_url(
    *, host_id: str, redirect_uri: str, state: str, nonce: str, challenge: str, saved: dict[str, Any] | None
) -> str:
    params = {
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SCOPES,
        "resource": RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
        "ext_agent_host_id": host_id,
    }
    if saved and saved.get("client_id"):
        params["client_id"] = saved["client_id"]
        if saved.get("id_token"):
            params["id_token_hint"] = saved["id_token"]
        if saved.get("email"):
            params["login_hint"] = saved["email"]
    else:
        params["client_id"] = "dynamic_agent_client"
        params["agent_name_hint"] = APP_NAME
    return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"


def validate_id_token(id_token: str, client_id: str, nonce: str) -> dict[str, Any]:
    oidc = httpx.get(f"{AUTH_BASE}/.well-known/openid-configuration", timeout=15).json()
    signing_key = jwt.PyJWKClient(oidc["jwks_uri"]).get_signing_key_from_jwt(id_token)
    claims = jwt.decode(
        id_token,
        signing_key.key,
        algorithms=["RS256", "ES256"],
        audience=client_id,
        issuer=oidc.get("issuer", AUTH_BASE),
    )
    if claims.get("nonce") != nonce:
        raise ValueError("ID token nonce mismatch")
    return claims


def _wait_for_callback(port: int, timeout_s: int) -> dict[str, str]:
    result: dict[str, str] = {}
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != CALLBACK_PATH:
                self.send_response(404)
                self.end_headers()
                return
            result.update({k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<p>Signed in. You can close this tab and return to the terminal.</p>")
            done.set()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if not done.wait(timeout_s):
            raise TimeoutError("Timed out waiting for the ChatGPT sign-in callback")
    finally:
        server.shutdown()
    return result


def login(port: int = 1455, open_browser: bool = True, timeout_s: int = 600) -> dict[str, Any]:
    store = ChatGPTStore(get_settings().data_dir)
    saved = store.load()
    host_id = store.host_id()
    redirect_uri = f"http://127.0.0.1:{port}{CALLBACK_PATH}"
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    verifier, challenge = _pkce()
    url = build_authorize_url(
        host_id=host_id, redirect_uri=redirect_uri, state=state, nonce=nonce, challenge=challenge, saved=saved
    )

    print("Open this URL to continue with ChatGPT:\n\n" + url + "\n")
    if open_browser:
        webbrowser.open(url)
    cb = _wait_for_callback(port, timeout_s)

    if cb.get("state") != state:
        raise RuntimeError("State mismatch in callback; aborting")
    if cb.get("error"):
        raise RuntimeError(f"Sign-in was not completed: {cb['error']}")
    client_id = cb.get("client_id") or (saved or {}).get("client_id")
    if saved and cb.get("client_id") and cb["client_id"] != saved.get("client_id"):
        raise RuntimeError("Callback returned a different client_id than the saved registration")
    if not client_id or client_id == "dynamic_agent_client":
        raise RuntimeError("Registration incomplete: no issued client_id in callback")

    tokens = _exchange_code(client_id, cb["code"], verifier, redirect_uri)
    claims = validate_id_token(tokens["id_token"], client_id, nonce)
    if saved and saved.get("subject") and saved["subject"] != claims["sub"]:
        raise RuntimeError("Signed in as a different ChatGPT account than the saved one")
    scopes = sorted((tokens.get("scope") or cb.get("scope", "")).split())
    record = _credential_record(tokens, claims, client_id, host_id, scopes)
    store.save(record)
    return record


def _exchange_code(client_id: str, code: str, verifier: str, redirect_uri: str) -> dict[str, Any]:
    resp = httpx.post(
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
            "resource": RESOURCE,
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Code exchange failed ({resp.status_code}); run the login again")
    return resp.json()


def _credential_record(
    tokens: dict[str, Any], claims: dict[str, Any], client_id: str, host_id: str, scopes: list[str]
) -> dict[str, Any]:
    return {
        "email": claims.get("email"),
        "issuer": claims.get("iss"),
        "subject": claims["sub"],
        "client_id": client_id,
        "ext_agent_host_id": host_id,
        "id_token": tokens["id_token"],
        "access_token": tokens["access_token"],
        "refresh_token": tokens.get("refresh_token"),
        "token_type": tokens.get("token_type", "Bearer"),
        "expires_in": tokens.get("expires_in", 3600),
        "scopes": scopes,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "saved_at_epoch": time.time(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect your ChatGPT plan to MuseAiConnector")
    parser.add_argument("--port", type=int, default=1455)
    parser.add_argument("--no-browser", action="store_true", help="print the URL instead of opening a browser")
    parser.add_argument("--logout", action="store_true", help="forget the saved ChatGPT connection")
    args = parser.parse_args()
    store = ChatGPTStore(get_settings().data_dir)
    if args.logout:
        store.clear()
        print("ChatGPT connection removed. Revoke app access in ChatGPT settings as well.")
        return
    record = login(port=args.port, open_browser=not args.no_browser)
    if PLAN_SCOPE in record["scopes"]:
        print(f"Connected ChatGPT account {record['email']} with plan usage enabled.")
    else:
        print(f"Signed in as {record['email']}, but ChatGPT plan usage was not granted.")


if __name__ == "__main__":
    main()
