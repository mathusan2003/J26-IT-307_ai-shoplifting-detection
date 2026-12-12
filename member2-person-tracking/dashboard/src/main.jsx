import React from "react";
import { createRoot } from "react-dom/client";
import Root from "./modes/Root.jsx";
import "./styles.css";
import "./modes/modes.css";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>,
);
