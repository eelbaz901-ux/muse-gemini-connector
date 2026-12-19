"""Encryption at rest for stored credentials."""

import json
from typing import Any

from cryptography.fernet import Fernet, InvalidToken


class CredentialCipher:
    def __init__(self, master_key: str):
        self._fernet = Fernet(master_key.encode()) if master_key else None

    def _require(self) -> Fernet:
        if self._fernet is None:
            raise ValueError(
                "MASTER_KEY is not set. Generate one with: python -c "
                '"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
            )
        return self._fernet

    def encrypt(self, value: dict[str, Any]) -> str:
        return self._require().encrypt(json.dumps(value).encode()).decode()

    def decrypt(self, token: str) -> dict[str, Any]:
        try:
            return json.loads(self._require().decrypt(token.encode()))
        except InvalidToken as e:
            raise ValueError("Stored credential could not be decrypted (wrong MASTER_KEY?)") from e
