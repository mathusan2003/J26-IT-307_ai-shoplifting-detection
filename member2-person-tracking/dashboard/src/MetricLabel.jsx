import { useEffect, useId, useRef, useState } from "react";
import { METRIC_HELP } from "./metricHelp.js";

// A metric title with a question-mark tooltip.
// Desktop: shows on mouse hover and on keyboard focus.
// Mobile/touch: tap toggles it. Escape closes it. Click outside closes it.
export default function MetricLabel({ metric, children }) {
  const help = METRIC_HELP[metric];
  const id = useId();
  const rootRef = useRef(null);
  const [open, setOpen] = useState(false);
  const [hover, setHover] = useState(false);
  const [focus, setFocus] = useState(false);

  useEffect(() => {
    if (!open) return undefined;
    function onPointerDown(event) {
      if (rootRef.current && !rootRef.current.contains(event.target)) setOpen(false);
    }
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  if (!help) return <span>{children}</span>;
  const visible = open || hover || focus;

  return (
    <span className="metric-label" ref={rootRef}>
      <span className="metric-name">{children}</span>
      <button
        type="button"
        className="metric-help"
        aria-label={`About ${help.name}`}
        aria-describedby={visible ? id : undefined}
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        onPointerEnter={(event) => {
          if (event.pointerType === "mouse") setHover(true);
        }}
        onPointerLeave={(event) => {
          if (event.pointerType === "mouse") setHover(false);
        }}
        onFocus={(event) => {
          if (event.target.matches(":focus-visible")) setFocus(true);
        }}
        onBlur={() => setFocus(false)}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            setOpen(false);
            setHover(false);
            setFocus(false);
          }
        }}
      >
        ?
      </button>
      {visible && (
        <span role="tooltip" id={id} className="metric-tip">
          <strong>{help.name}</strong>
          <span>{help.measures}</span>
          <span><b>Calculation:</b> {help.calc}</span>
          <span><b>Desirable:</b> {help.direction}</span>
          <span><b>Example:</b> {help.example}</span>
          <span><b>Limitation:</b> {help.limitation}</span>
        </span>
      )}
    </span>
  );
}
