import { useState } from "react";
import { postJson } from "./api.js";

// Password prompt for Admin / Developer. If no password exists yet, the first one can be created
// from the computer that runs the dashboard.
export default function LoginDialog({ target, auth, onClose, onSuccess }) {
  const role = target === "developer" ? "developer" : "admin";
  const label = role === "developer" ? "Developer" : "Admin";
  const configured = !!auth.configured?.[role];
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      if (!configured) {
        if (password !== again) throw new Error("The two passwords do not match.");
        await postJson("/api/auth/setup", { role, password });
      } else {
        const result = await postJson("/api/auth/login", { username, password });
        if ((result.role === "admin" && role === "developer")) {
          throw new Error("This account is signed in as Admin and cannot open Developer mode.");
        }
      }
      await onSuccess();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const blocked = !configured && !auth.local_setup_allowed;
  return (
    <div className="login-backdrop" role="dialog" aria-modal="true" aria-label={`${label} sign in`}>
      <form className="login-box" onSubmit={submit}>
        <h2>{configured ? `${label} sign in` : `Create the ${label} password`}</h2>
        <p className="muted-small">
          {configured
            ? `${label} mode needs a sign-in. Enter your username and password.`
            : blocked
              ? "No password has been created yet. It can only be created on the computer that runs the dashboard."
              : `No ${label.toLowerCase()} password exists yet. Choose one (at least 8 characters). It is stored only as a salted hash.`}
        </p>
        {!blocked && (
          <>
            {configured && (
              <input type="text" autoFocus placeholder="Username" value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" />
            )}
            <input type="password" placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete={configured ? "current-password" : "new-password"} />
            {!configured && (
              <input type="password" placeholder="Repeat password" value={again} onChange={(e) => setAgain(e.target.value)} autoComplete="new-password" />
            )}
          </>
        )}
        {error && <p className="login-error">{error}</p>}
        <div className="login-actions">
          <button type="button" className="secondary" onClick={onClose}>Cancel</button>
          {!blocked && <button type="submit" disabled={busy || !password || (configured && !username)}>{configured ? "Sign in" : "Create and sign in"}</button>}
        </div>
      </form>
    </div>
  );
}
