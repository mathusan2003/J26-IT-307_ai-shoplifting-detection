import { useState } from "react";
import { postJson } from "./api.js";

function PasswordForm({ role, label, configured, canChange, onDone }) {
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const [current, setCurrent] = useState("");
  const [message, setMessage] = useState("");

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    if (password !== again) { setMessage("The two passwords do not match."); return; }
    try {
      await postJson("/api/auth/setup", { role, password, current_password: current });
      setPassword(""); setAgain(""); setCurrent("");
      setMessage("Password saved.");
      onDone?.();
    } catch (err) {
      setMessage(err.message);
    }
  }

  return (
    <form className="pw-form" onSubmit={submit}>
      <h4>{label} password {configured ? "(set)" : "(not set)"}</h4>
      {canChange ? (
        <>
          {configured && (
            <input type="password" placeholder="Current password" value={current} onChange={(e) => setCurrent(e.target.value)} autoComplete="current-password" />
          )}
          <input type="password" placeholder="New password (8+ characters)" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="new-password" />
          <input type="password" placeholder="Repeat new password" value={again} onChange={(e) => setAgain(e.target.value)} autoComplete="new-password" />
          <button type="submit" disabled={!password}>{configured ? "Change password" : "Create password"}</button>
        </>
      ) : <p className="muted-small">Sign in as {role === "developer" ? "Developer" : "Admin"} to change this password.</p>}
      {message && <p className="muted-small">{message}</p>}
    </form>
  );
}

export default function AdminSettings({ role, authInfo, onAuthChanged }) {
  const rank = { basic: 0, admin: 1, developer: 2 };
  return (
    <section className="page admin-page">
      <h1>SETTINGS</h1>
      <div className="card">
        <details className="expander" open>
          <summary>Access and passwords</summary>
          <p className="muted-small">
            There are two shared access levels, not individual user accounts: Admin (managers) and Developer (system information).
            Passwords are stored only as salted hashes. A visual mode switch is not security: the server checks the signed-in level on every request.
          </p>
          <div className="pw-grid">
            <PasswordForm role="admin" label="Admin" configured={!!authInfo?.configured?.admin} canChange={rank[role] >= 1} onDone={onAuthChanged} />
            <PasswordForm role="developer" label="Developer" configured={!!authInfo?.configured?.developer} canChange={rank[role] >= 2} onDone={onAuthChanged} />
          </div>
        </details>
      </div>
      <div className="card">
        <details className="expander">
          <summary>Camera obstruction settings</summary>
          <p className="muted-small">Thresholds for camera health alerts are on the Camera Health page.</p>
        </details>
      </div>
    </section>
  );
}
