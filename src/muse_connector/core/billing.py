"""Plan lookup. Free for now; when BILLING_ENABLED is on, the hosted tier asks a
PayPro-style subscription backend:

  POST {backend}/api/v1/user/sync            {user_token, email}
  GET  {backend}/api/v1/subscription/?user_token=...  -> {subscribed, plan, status, expires_at}

Any backend failure fails open (never blocks the user).
"""

import time
from dataclasses import dataclass

import httpx

from ..config import Settings

CACHE_TTL_S = 600


@dataclass
class Plan:
    name: str
    daily_calls: int | None  # None = unlimited
    price_note: str


FREE_UNLIMITED = Plan("free", None, "Free during early access. Provider usage is billed by your own provider account.")


class Billing:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client or httpx.AsyncClient(timeout=10)
        self._cache: dict[str, tuple[float, Plan]] = {}

    @property
    def active(self) -> bool:
        s = self.settings
        return s.billing_enabled and not s.self_hosted and bool(s.paypro_backend_url)

    async def plan_for(self, user_token: str) -> Plan:
        if not self.active:
            return FREE_UNLIMITED
        cached = self._cache.get(user_token)
        if cached and cached[0] > time.time():
            return cached[1]
        plan = await self._fetch(user_token)
        self._cache[user_token] = (time.time() + CACHE_TTL_S, plan)
        return plan

    async def _fetch(self, user_token: str) -> Plan:
        free = Plan("free", self.settings.free_daily_calls, f"Free: {self.settings.free_daily_calls} calls/day.")
        url = f"{self.settings.paypro_backend_url}/api/v1/subscription/"
        try:
            resp = await self._client.get(url, params={"user_token": user_token})
        except httpx.HTTPError:
            return FREE_UNLIMITED
        if resp.status_code >= 500:
            return FREE_UNLIMITED
        if resp.status_code != 200:
            return free
        data = resp.json()
        if data.get("subscribed"):
            return Plan(data.get("plan") or "pro", None, "Pro: unlimited calls.")
        return free

    async def sync_user(self, user_token: str, email: str | None) -> None:
        if not self.active:
            return
        try:
            await self._client.post(
                f"{self.settings.paypro_backend_url}/api/v1/user/sync",
                json={"user_token": user_token, "email": email, "app": self.settings.paypro_app},
            )
        except httpx.HTTPError:
            pass
