import { useCallback, useEffect, useState } from "react";
import App from "../App.jsx";
import { getJson, postJson } from "./api.js";
import BasicDashboard from "./BasicDashboard.jsx";
import DeveloperDashboard from "./DeveloperDashboard.jsx";
import LoginDialog from "./LoginDialog.jsx";
import ModeBar from "./ModeBar.jsx";

const STORAGE_KEY = "shopViewMode";
const RANK = { basic: 0, admin: 1, developer: 2 };

function storedMode() {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    return value === "admin" || value === "developer" ? value : "basic";
  } catch {
    return "basic";
  }
}

// Chooses what to show. Basic is the default. The mode buttons are only a convenience: the server
// checks the logged-in role on every protected request, so a hidden or edited UI gains nothing.
export default function Root() {
  const [mode, setMode] = useState("basic");
  const [auth, setAuth] = useState({ role: "basic", configured: {}, local_setup_allowed: false });
  const [login, setLogin] = useState(null); // target mode while the login dialog is open
  const [ready, setReady] = useState(false);

  const refreshAuth = useCallback(async () => {
    try {
      const status = await getJson("/api/auth/status");
      setAuth(status);
      return status;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => {
    refreshAuth().then((status) => {
      const wanted = storedMode();
      // restore the saved mode only if the server still grants it; otherwise stay in Basic
      if (status && RANK[status.role] >= RANK[wanted]) setMode(wanted);
      setReady(true);
    });
  }, [refreshAuth]);

  function choose(next) {
    if (next === mode) return;
    if (next === "basic" || RANK[auth.role] >= RANK[next]) {
      setMode(next);
      try { window.localStorage.setItem(STORAGE_KEY, next); } catch { /* private mode */ }
    } else {
      setLogin(next);
    }
  }

  async function loggedIn(next) {
    const status = await refreshAuth();
    setLogin(null);
    if (status && RANK[status.role] >= RANK[next]) {
      setMode(next);
      try { window.localStorage.setItem(STORAGE_KEY, next); } catch { /* ignore */ }
    }
  }

  async function logout() {
    try { await postJson("/api/auth/logout", {}); } catch { /* ignore */ }
    await refreshAuth();
    setMode("basic");
    try { window.localStorage.setItem(STORAGE_KEY, "basic"); } catch { /* ignore */ }
  }

  if (!ready) return <div className="mode-loading">Loading…</div>;

  return (
    <div className="mode-root">
      <ModeBar mode={mode} role={auth.role} username={auth.username} mustChange={auth.must_change_password} onChoose={choose} onLogout={logout} onReturnToBasic={() => choose("basic")} />
      <div className="mode-content">
        {mode === "basic" && <BasicDashboard />}
        {mode === "admin" && <App onLogout={logout} role={auth.role} authInfo={auth} onAuthChanged={refreshAuth} />}
        {mode === "developer" && (
          <App
            onLogout={logout}
            role={auth.role}
            authInfo={auth}
            onAuthChanged={refreshAuth}
            extraNav={[{ label: "System Information", page: "sysinfo", element: <DeveloperDashboard authInfo={auth} onAuthChanged={refreshAuth} /> }]}
          />
        )}
      </div>
      {login && <LoginDialog target={login} auth={auth} onClose={() => setLogin(null)} onSuccess={() => loggedIn(login)} />}
    </div>
  );
}
