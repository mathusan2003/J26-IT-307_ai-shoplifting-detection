const MODES = [
  { id: "basic", label: "Basic", hint: "Shop owner" },
  { id: "admin", label: "Admin", hint: "Manager" },
  { id: "developer", label: "Developer", hint: "System information" },
];

export default function ModeBar({ mode, role, username, mustChange, onChoose, onLogout, onReturnToBasic }) {
  return (
    <div className="mode-bar" role="navigation" aria-label="Viewing mode">
      <div className="mode-bar-title">AI Shoplifting Detection System</div>
      <div className="mode-switch" role="tablist">
        {MODES.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={mode === item.id}
            className={mode === item.id ? "active" : ""}
            onClick={() => onChoose(item.id)}
            aria-label={`${item.label} mode (${item.hint})`}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div className="mode-bar-right">
        {mustChange && <span className="pw-warning">Initial password in use: change it in Settings</span>}
        {mode !== "basic" && (
          <button type="button" className="return-basic" onClick={onReturnToBasic}>Return to Basic Mode</button>
        )}
        {role !== "basic" && (
          <span className="mode-user">
            Signed in as <strong>{username || role}</strong> ({role === "developer" ? "Developer" : "Admin"})
            <button type="button" className="link-btn" onClick={onLogout}>Sign out</button>
          </span>
        )}
      </div>
    </div>
  );
}
