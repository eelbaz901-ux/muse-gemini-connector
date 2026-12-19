"""OAuth 2.0 authorization server that Muse (or any MCP client) connects through.

/authorize parks the request and sends the browser to /login. After the user
signs in (owner password when self-hosted, Google when hosted) the login page
calls `complete_authorization`, which issues the code and redirects back.
"""

import secrets
import time

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    RefreshToken,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from ..core.db import Database

SCOPE_READ = "models:read"
SCOPE_INVOKE = "models:invoke"
ALL_SCOPES = [SCOPE_READ, SCOPE_INVOKE]

CODE_TTL_S = 300
PENDING_TTL_S = 900
ACCESS_TTL_S = 3600
REFRESH_TTL_S = 90 * 24 * 3600


class ConnectorOAuthProvider:
    def __init__(self, db: Database, public_url: str):
        self.db = db
        self.public_url = public_url.rstrip("/")

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        info = self.db.get_client(client_id)
        return OAuthClientInformationFull.model_validate(info) if info else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        self.db.save_client(client_info.client_id, client_info.model_dump(mode="json", exclude_none=True))

    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        scopes = params.scopes or ALL_SCOPES
        unknown = set(scopes) - set(ALL_SCOPES)
        if unknown:
            raise AuthorizeError("invalid_scope", f"Unknown scopes: {', '.join(sorted(unknown))}")
        pending_id = secrets.token_urlsafe(24)
        self.db.kv_put(
            "pending_auth",
            pending_id,
            {
                "client_id": client.client_id,
                "client_name": client.client_name,
                "state": params.state,
                "scopes": scopes,
                "code_challenge": params.code_challenge,
                "redirect_uri": str(params.redirect_uri),
                "redirect_uri_provided_explicitly": params.redirect_uri_provided_explicitly,
                "resource": params.resource,
            },
            PENDING_TTL_S,
        )
        return f"{self.public_url}/login?pending={pending_id}"

    def pending(self, pending_id: str) -> dict | None:
        return self.db.kv_get("pending_auth", pending_id)

    def complete_authorization(self, pending_id: str, user_id: str, granted_scopes: list[str]) -> str:
        """Called by the login page after the user signed in and approved. Returns the redirect URL."""
        pending = self.db.kv_get("pending_auth", pending_id)
        if not pending:
            raise ValueError("Authorization request expired; start again from Muse.")
        self.db.kv_delete("pending_auth", pending_id)
        scopes = [s for s in pending["scopes"] if s in granted_scopes] or [SCOPE_READ]
        code = secrets.token_urlsafe(32)
        self.db.kv_put(
            "auth_code",
            code,
            {**pending, "scopes": scopes, "user_id": user_id, "expires_at": time.time() + CODE_TTL_S},
            CODE_TTL_S,
        )
        return construct_redirect_uri(pending["redirect_uri"], code=code, state=pending["state"])

    def deny_authorization(self, pending_id: str) -> str | None:
        pending = self.db.kv_get("pending_auth", pending_id)
        if not pending:
            return None
        self.db.kv_delete("pending_auth", pending_id)
        return construct_redirect_uri(pending["redirect_uri"], error="access_denied", state=pending["state"])

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        data = self.db.kv_get("auth_code", authorization_code)
        if not data or data["client_id"] != client.client_id:
            return None
        return AuthorizationCode(
            code=authorization_code,
            scopes=data["scopes"],
            expires_at=data["expires_at"],
            client_id=data["client_id"],
            code_challenge=data["code_challenge"],
            redirect_uri=data["redirect_uri"],
            redirect_uri_provided_explicitly=data["redirect_uri_provided_explicitly"],
            resource=data.get("resource"),
            subject=data["user_id"],
        )

    def _issue(self, client_id: str, user_id: str, scopes: list[str], resource: str | None) -> OAuthToken:
        grant_id = secrets.token_urlsafe(16)
        access = secrets.token_urlsafe(32)
        refresh = secrets.token_urlsafe(32)
        now = time.time()
        self.db.save_token(access, "access", client_id, user_id, scopes, resource, now + ACCESS_TTL_S, grant_id)
        self.db.save_token(refresh, "refresh", client_id, user_id, scopes, resource, now + REFRESH_TTL_S, grant_id)
        return OAuthToken(
            access_token=access, expires_in=ACCESS_TTL_S, scope=" ".join(scopes), refresh_token=refresh
        )

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        if not self.db.kv_get("auth_code", authorization_code.code):
            raise TokenError("invalid_grant", "Authorization code already used or expired")
        self.db.kv_delete("auth_code", authorization_code.code)
        return self._issue(
            client.client_id, authorization_code.subject or "", authorization_code.scopes, authorization_code.resource
        )

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        row = self.db.get_token(refresh_token, "refresh")
        if not row or row["client_id"] != client.client_id:
            return None
        return RefreshToken(
            token=refresh_token,
            client_id=row["client_id"],
            scopes=row["scopes"].split(),
            expires_at=int(row["expires_at"]) if row["expires_at"] else None,
            resource=row["resource"],
            subject=row["user_id"],
        )

    async def exchange_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]
    ) -> OAuthToken:
        row = self.db.get_token(refresh_token.token, "refresh")
        if not row:
            raise TokenError("invalid_grant", "Refresh token revoked")
        self.db.revoke_grant(row["grant_id"])
        granted = [s for s in (scopes or refresh_token.scopes) if s in refresh_token.scopes]
        return self._issue(client.client_id, row["user_id"], granted, refresh_token.resource)

    async def load_access_token(self, token: str) -> AccessToken | None:
        row = self.db.get_token(token, "access")
        if not row:
            return None
        return AccessToken(
            token=token,
            client_id=row["client_id"],
            scopes=row["scopes"].split(),
            expires_at=int(row["expires_at"]) if row["expires_at"] else None,
            resource=row["resource"],
            subject=row["user_id"],
        )

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        for kind in ("access", "refresh"):
            row = self.db.get_token(token.token, kind)
            if row:
                self.db.revoke_grant(row["grant_id"])
