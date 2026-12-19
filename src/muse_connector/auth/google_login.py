"""Google Sign-In (OpenID Connect) for hosted mode."""

import secrets
import urllib.parse

import httpx
import jwt

DISCOVERY_URL = "https://accounts.google.com/.well-known/openid-configuration"


class GoogleLogin:
    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self._config: dict | None = None
        self._jwks: jwt.PyJWKClient | None = None

    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    async def _discovery(self) -> dict:
        if self._config is None:
            async with httpx.AsyncClient(timeout=15) as client:
                self._config = (await client.get(DISCOVERY_URL)).json()
            self._jwks = jwt.PyJWKClient(self._config["jwks_uri"])
        return self._config

    async def authorize_url(self, state: str, nonce: str) -> str:
        config = await self._discovery()
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": "openid email",
            "state": state,
            "nonce": nonce,
            "prompt": "select_account",
        }
        return f"{config['authorization_endpoint']}?{urllib.parse.urlencode(params)}"

    async def exchange(self, code: str, nonce: str) -> dict:
        """Returns verified ID token claims (sub, email)."""
        config = await self._discovery()
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                config["token_endpoint"],
                data={
                    "code": code,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "redirect_uri": self.redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
        resp.raise_for_status()
        id_token = resp.json()["id_token"]
        key = self._jwks.get_signing_key_from_jwt(id_token)
        claims = jwt.decode(
            id_token, key.key, algorithms=["RS256"], audience=self.client_id, issuer=config["issuer"]
        )
        if not secrets.compare_digest(claims.get("nonce", ""), nonce):
            raise ValueError("nonce mismatch")
        return claims
