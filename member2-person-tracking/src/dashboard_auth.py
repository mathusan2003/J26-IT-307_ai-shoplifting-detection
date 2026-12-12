"""Authentication for the Admin and Developer dashboard modes.

Basic mode needs no login. Admin and Developer functions need a role granted by a password.
- Passwords are never stored: only salted PBKDF2-SHA256 hashes, in outputs/dashboard_data/auth.json.
- A session is an HttpOnly, SameSite=Strict cookie holding an HMAC-signed role + expiry.
- Each role has one account with a username (default: the role name). The first password for a role
  can only be set from this computer (loopback address); afterwards changing it needs that role
  (or the developer role).
- Local demo accounts: when the server is started on the loopback address, roles that have no
  account yet get a demo account (see DEMO_ACCOUNTS) flagged `must_change`. They are never
  re-created over an existing password, cannot sign in from another computer, and the server refuses
  to listen on a network address while one still exists.
- Repeated wrong passwords lock that client out for a minute.
The Developer role includes the Admin role. The visual mode switch is NOT a security control: every
protected endpoint checks the role on the server.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

ROLE_RANK = {"basic": 0, "admin": 1, "developer": 2}
PASSWORD_MIN = 8
ITERATIONS = 200_000
SESSION_SECONDS = 8 * 3600
MAX_FAILURES, LOCKOUT_SECONDS = 5, 60
# Initial local-development/demo credentials. Only ever written (hashed) by seed_demo_accounts().
DEMO_ACCOUNTS = {"developer": ("developer", "developer"), "admin": ("admin", "admin")}


class AuthError(ValueError):
    pass


class AuthStore:
    def __init__(self, path: str | Path, clock=time.time) -> None:
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}
        self._revoked: set[str] = set()  # tokens signed out before they expired (this process only)
        self.data = {"secret": None, "users": {}}
        if self.path.is_file():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        if not self.data.get("secret"):
            self.data["secret"] = secrets.token_hex(32)
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _hash(password: str, salt: bytes) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()

    def configured(self, role: str) -> bool:
        return role in self.data["users"]

    def username(self, role: str) -> str | None:
        user = self.data["users"].get(role)
        return (user.get("username") or role) if user else None

    def must_change(self, role: str) -> bool:
        return bool(self.data["users"].get(role, {}).get("must_change"))

    def must_change_roles(self) -> list[str]:
        return [r for r in ("admin", "developer") if self.must_change(r)]

    def set_password(self, role: str, password: str) -> None:
        if role not in ("admin", "developer"):
            raise AuthError("unknown role")
        if not isinstance(password, str) or len(password) < PASSWORD_MIN:
            raise AuthError(f"password must be at least {PASSWORD_MIN} characters")
        username = self.username(role) or role
        if password.lower() == username.lower() or password.lower() in {v[1] for v in DEMO_ACCOUNTS.values()}:
            raise AuthError("Choose a password that is not the username or a demo password.")
        self._store(role, password, username, must_change=False)

    def _store(self, role: str, password: str, username: str, must_change: bool) -> None:
        salt = secrets.token_bytes(16)
        with self._lock:
            self.data["users"][role] = {"username": username, "salt": salt.hex(), "hash": self._hash(password, salt),
                                        "iterations": ITERATIONS, "must_change": must_change}
            self._save()

    def seed_demo_accounts(self) -> list[str]:
        """Create the demo accounts for roles that have none. Never overwrites an existing password."""
        created = []
        for role, (username, password) in DEMO_ACCOUNTS.items():
            if not self.configured(role):
                self._store(role, password, username, must_change=True)
                created.append(role)
        return created

    def verify(self, role: str, password: str) -> bool:
        user = self.data["users"].get(role)
        if not user:
            return False
        return hmac.compare_digest(self._hash(str(password), bytes.fromhex(user["salt"])), user["hash"])

    def role_for_username(self, username: str) -> str | None:
        for role in ("admin", "developer"):
            if self.configured(role) and self.username(role) == username:
                return role
        return None

    def _locked(self, client: str, role: str) -> bool:
        now = self._clock()
        key = f"{client}:{role}"
        recent = [t for t in self._failures.get(key, []) if now - t < LOCKOUT_SECONDS]
        self._failures[key] = recent
        return len(recent) >= MAX_FAILURES

    def login(self, role: str | None, password: str, client: str = "local", username: str | None = None,
              local_client: bool = True) -> str:
        """Return a signed session token, or raise AuthError. Give a username, or a role (its account)."""
        if username:
            role = self.role_for_username(username)
            if role is None:
                # same work and message as a wrong password, so usernames are not revealed
                self._hash(str(password), b"\0" * 16)
                with self._lock:
                    if self._locked(client, "?"):
                        raise AuthError("Too many wrong attempts. Try again in a minute.")
                    self._failures.setdefault(f"{client}:?", []).append(self._clock())
                raise AuthError("Wrong username or password.")
        if role not in ("admin", "developer") or not self.configured(role):
            raise AuthError("That access level has no password yet.")
        with self._lock:
            if self._locked(client, role):
                raise AuthError("Too many wrong attempts. Try again in a minute.")
            if not self.verify(role, password):
                self._failures.setdefault(f"{client}:{role}", []).append(self._clock())
                raise AuthError("Wrong username or password.")
            self._failures.pop(f"{client}:{role}", None)
        if self.must_change(role) and not local_client:
            raise AuthError("This account still has its initial password. Change it on the computer running the dashboard first.")
        return self._sign(role)

    def _sign(self, role: str) -> str:
        expiry = int(self._clock()) + SESSION_SECONDS
        body = f"{role}.{expiry}"
        sig = hmac.new(bytes.fromhex(self.data["secret"]), body.encode(), hashlib.sha256).hexdigest()
        return base64.urlsafe_b64encode(f"{body}.{sig}".encode()).decode()

    def role_for(self, token: str | None) -> str:
        """Role granted by a session token ('basic' when missing, invalid or expired)."""
        if not token or token in self._revoked:
            return "basic"
        try:
            role, expiry, sig = base64.urlsafe_b64decode(token.encode()).decode().split(".")
            body = f"{role}.{expiry}"
            good = hmac.new(bytes.fromhex(self.data["secret"]), body.encode(), hashlib.sha256).hexdigest()
            if hmac.compare_digest(sig, good) and int(expiry) > self._clock() and role in ROLE_RANK \
                    and (role == "basic" or self.configured(role)):
                return role
        except Exception:  # noqa: BLE001 - any malformed token is simply "not logged in"
            pass
        return "basic"

    def revoke(self, token: str | None) -> None:
        """Sign a token out on the server, so a copy of the cookie stops working too."""
        if token:
            self._revoked.add(token)
            if len(self._revoked) > 5000:
                self._revoked.clear()


def allows(role: str, required: str) -> bool:
    return ROLE_RANK.get(role, 0) >= ROLE_RANK[required]
