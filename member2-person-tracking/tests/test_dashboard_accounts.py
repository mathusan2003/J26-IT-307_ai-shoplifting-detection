import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from serve_dashboard import create_app
from src.dashboard_auth import AuthError, AuthStore, DEMO_ACCOUNTS, SESSION_SECONDS
from tests.test_dashboard_modes import FakeLive


class DemoAccountTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.live = FakeLive(self.tmp)
        self.app = create_app(self.live, data_dir=self.tmp, seed_demo_accounts=True)
        self.client = TestClient(self.app)

    def tearDown(self):
        self._tmp.cleanup()

    def login(self, username, password):
        return self.client.post("/api/auth/login", json={"username": username, "password": password})

    # ---- initialisation
    def test_demo_accounts_are_created_hashed_and_flagged(self):
        raw = (self.tmp / "auth.json").read_text()
        data = json.loads(raw)
        self.assertEqual(sorted(data["users"]), ["admin", "developer"])
        for user in data["users"].values():
            self.assertTrue(user["must_change"])
            self.assertEqual(user["iterations"], 200_000)
            self.assertEqual(len(user["salt"]), 32)
        self.assertNotIn('"hash": "developer"', raw)
        self.assertNotIn("developer\"", raw.replace('"developer": {', "").replace('"username": "developer"', ""))
        self.assertNotEqual(data["users"]["admin"]["hash"], data["users"]["developer"]["hash"])
        status = self.client.get("/api/auth/status").text
        self.assertNotIn("hash", status)

    def test_no_seeding_unless_requested_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as other:
            create_app(FakeLive(Path(other)), data_dir=other)
            self.assertFalse((Path(other) / "auth.json").exists() and json.loads((Path(other) / "auth.json").read_text())["users"])
            store = AuthStore(Path(other) / "auth.json")
            store.set_password("admin", "my-own-password-9")
            self.assertEqual(store.seed_demo_accounts(), ["developer"])
            self.assertTrue(store.verify("admin", "my-own-password-9"))
            self.assertFalse(store.must_change("admin"))
            self.assertEqual(store.seed_demo_accounts(), [])

    def test_server_start_refuses_network_with_demo_passwords(self):
        import subprocess, sys, os
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, SHOP_DATA_DIR=str(self.tmp), PYTHONPATH=str(root))
        result = subprocess.run([sys.executable, str(root / "serve_dashboard.py"), "--host", "0.0.0.0", "--port", "8799"],
                                capture_output=True, text=True, env=env, timeout=120, cwd=root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("initial demo password", result.stderr + result.stdout)

    # ---- login per account
    def test_developer_login_and_identity(self):
        r = self.login("developer", "developer")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"role": "developer", "username": "developer", "must_change_password": True})
        self.assertNotIn("password", r.text.lower().replace("must_change_password", ""))
        st = self.client.get("/api/auth/status").json()
        self.assertEqual((st["role"], st["username"]), ("developer", "developer"))
        for path in ("/api/system-info/model", "/api/system-info/overview", "/api/state", "/api/cameras/health/settings"):
            self.assertEqual(self.client.get(path).status_code, 200, path)

    def test_admin_login_and_limits(self):
        r = self.login("admin", "admin")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["role"], "admin")
        st = self.client.get("/api/auth/status").json()
        self.assertEqual((st["role"], st["username"]), ("admin", "admin"))
        for path in ("/api/state", "/api/cameras/health/settings", "/api/shop/reports"):
            self.assertEqual(self.client.get(path).status_code, 200, path)
        for path in ("/api/system-info/model", "/api/system-info/overview", "/api/system-info/pipeline",
                     "/api/system-info/evaluation", "/api/system-info/performance"):
            self.assertEqual(self.client.get(path).status_code, 403, path)
        self.assertEqual(self.client.post("/api/system-info/project", json={"values": {"developer_name": "x"}}).status_code, 403)

    # ---- rejection
    def test_wrong_credentials_rejected_without_revealing_which_part(self):
        a = self.login("admin", "wrong")
        b = self.login("nobody", "admin")
        c = self.login("admin", "developer")
        for r in (a, b, c):
            self.assertEqual(r.status_code, 401)
            self.assertEqual(r.json()["error"], "Wrong username or password.")
        self.assertNotIn("shop_session", self.client.cookies)
        self.assertEqual(self.client.get("/api/state").status_code, 401)
        self.assertEqual(self.login("developer", "Developer").status_code, 401)  # case-sensitive

    def test_unknown_usernames_are_rate_limited_too(self):
        for _ in range(5):
            self.login("ghost", "x")
        self.assertIn("Too many", self.login("ghost", "x").json()["error"])

    def test_demo_account_cannot_sign_in_from_another_computer(self):
        store = self.app.state.auth
        with self.assertRaises(AuthError) as ctx:
            store.login(None, "admin", "10.0.0.5", username="admin", local_client=False)
        self.assertIn("initial password", str(ctx.exception))
        store.set_password("admin", "a-real-password-1")
        self.assertTrue(store.login(None, "a-real-password-1", "10.0.0.5", username="admin", local_client=False))

    # ---- logout and expiry
    def test_logout_revokes_the_cookie_server_side(self):
        self.login("admin", "admin")
        stolen = self.client.cookies.get("shop_session")
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
        self.assertEqual(self.client.get("/api/state").status_code, 401)
        self.client.cookies.set("shop_session", stolen)  # replaying the old cookie must not work
        self.assertEqual(self.client.get("/api/state").status_code, 401)
        self.assertEqual(self.client.get("/api/auth/status").json()["role"], "basic")

    def test_session_expires(self):
        now = [1000.0]
        store = AuthStore(self.tmp / "other.json", clock=lambda: now[0])
        store.seed_demo_accounts()
        token = store.login(None, "admin", username="admin")
        self.assertEqual(store.role_for(token), "admin")
        now[0] += SESSION_SECONDS - 1
        self.assertEqual(store.role_for(token), "admin")
        now[0] += 2
        self.assertEqual(store.role_for(token), "basic")

    # ---- basic mode and public API
    def test_basic_mode_needs_no_login_and_protected_stay_protected(self):
        self.assertEqual(self.client.get("/api/shop/summary").status_code, 200)
        self.assertEqual(self.client.get("/api/cameras").status_code, 200)
        self.assertEqual(self.client.get("/api/auth/status").json()["role"], "basic")
        for path in ("/api/state", "/api/models", "/api/system-info/model", "/api/analytics", "/api/behaviour"):
            self.assertEqual(self.client.get(path).status_code, 401, path)
        self.assertNotIn("password", self.client.get("/api/auth/status").text.lower().replace("must_change_password", ""))

    # ---- changing passwords
    def test_password_change_flow(self):
        self.login("admin", "admin")
        bad = self.client.post("/api/auth/setup", json={"role": "admin", "password": "brand-new-pass-1", "current_password": "nope"})
        self.assertEqual(bad.status_code, 403)
        for weak in ("short", "admin", "developer"):
            r = self.client.post("/api/auth/setup", json={"role": "admin", "password": weak, "current_password": "admin"})
            self.assertEqual(r.status_code, 400, weak)
        ok = self.client.post("/api/auth/setup", json={"role": "admin", "password": "brand-new-pass-1", "current_password": "admin"})
        self.assertEqual(ok.status_code, 200)
        self.assertFalse(self.client.get("/api/auth/status").json()["must_change_password"])
        self.client.post("/api/auth/logout")
        self.assertEqual(self.login("admin", "admin").status_code, 401)
        self.assertEqual(self.login("admin", "brand-new-pass-1").status_code, 200)
        self.assertEqual(self.client.get("/api/state").status_code, 200)
        # an admin cannot change the developer password
        r = self.client.post("/api/auth/setup", json={"role": "developer", "password": "another-pass-22", "current_password": "x"})
        self.assertEqual(r.status_code, 403)
        # basic users cannot change anything
        self.client.post("/api/auth/logout")
        r = self.client.post("/api/auth/setup", json={"role": "developer", "password": "another-pass-22"})
        self.assertEqual(r.status_code, 403)

    def test_developer_can_reset_admin_password(self):
        self.login("developer", "developer")
        r = self.client.post("/api/auth/setup", json={"role": "admin", "password": "reset-by-dev-1"})
        self.assertEqual(r.status_code, 200)
        self.client.post("/api/auth/logout")
        self.assertEqual(self.login("admin", "reset-by-dev-1").status_code, 200)

    def test_credentials_not_in_frontend_or_logs(self):
        root = Path(__file__).resolve().parents[1]
        src = "".join(p.read_text(encoding="utf-8") for p in (root / "dashboard" / "src").rglob("*.js*"))
        self.assertNotIn(DEMO_ACCOUNTS["admin"][1] + '"', src.replace('"admin"', "").replace("admin", "A"))
        self.assertNotRegex(src, r"password\s*[:=]\s*[\"'](admin|developer)[\"']")


if __name__ == "__main__":
    unittest.main()
