// Small fetch helpers shared by the three viewing modes. Cookies are sent automatically (same origin).
export async function getJson(path) {
  const response = await fetch(path);
  let body = null;
  try { body = await response.json(); } catch { /* not JSON */ }
  if (!response.ok) {
    const error = new Error((body && body.error) || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return body;
}

export async function postJson(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload ?? {}),
  });
  let body = null;
  try { body = await response.json(); } catch { /* not JSON */ }
  if (!response.ok) {
    const error = new Error((body && body.error) || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return body;
}

export function formatWhen(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

export function formatDuration(seconds) {
  if (seconds == null) return "—";
  const s = Math.round(Number(seconds));
  if (s < 60) return `${s} sec`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} sec`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

import { useEffect, useRef, useState } from "react";

// Poll a JSON endpoint. Keeps the last good value if one request fails.
export function usePoll(path, intervalMs, enabled = true) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    if (!enabled) return undefined;
    let timer;
    async function tick() {
      try {
        const value = await getJson(path);
        if (alive.current) { setData(value); setError(null); }
      } catch (err) {
        if (alive.current) setError(err);
      }
      if (alive.current) timer = setTimeout(tick, intervalMs);
    }
    tick();
    return () => { alive.current = false; clearTimeout(timer); };
  }, [path, intervalMs, enabled]);
  return { data, error };
}
