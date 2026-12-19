"""Wires settings, storage and services together."""

from dataclasses import dataclass
from functools import cached_property

from ..auth.google_login import GoogleLogin
from ..auth.oauth import ConnectorOAuthProvider
from ..config import Settings
from .billing import Billing
from .crypto import CredentialCipher
from .db import Database
from .router import Router, UserContext

OWNER_ID = "owner"


@dataclass
class App:
    settings: Settings

    @cached_property
    def db(self) -> Database:
        return Database(self.settings.data_dir / "connector.db")

    @cached_property
    def cipher(self) -> CredentialCipher:
        return CredentialCipher(self.settings.master_key)

    @cached_property
    def billing(self) -> Billing:
        return Billing(self.settings)

    @cached_property
    def router(self) -> Router:
        return Router(self.settings, self.db, self.cipher, self.billing)

    @cached_property
    def oauth(self) -> ConnectorOAuthProvider:
        return ConnectorOAuthProvider(self.db, self.settings.public_url)

    @cached_property
    def google(self) -> GoogleLogin:
        s = self.settings
        return GoogleLogin(s.google_client_id, s.google_client_secret, f"{s.public_url.rstrip('/')}/auth/google/callback")

    def user_context(self, user_id: str) -> UserContext:
        user = self.db.get_or_create_user(user_id)
        return UserContext(user_id=user["id"], user_token=user["user_token"])
