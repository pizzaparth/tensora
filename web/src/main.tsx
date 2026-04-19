import "@fontsource-variable/anybody/wdth.css";
import "@fontsource-variable/hanken-grotesk/wght.css";
import "@fontsource-variable/martian-mono/wght.css";
import "./style.css";
import { createRoot, hydrateRoot } from "react-dom/client";
import { App } from "./App";

const root = document.getElementById("root")!;
if (root.firstElementChild) hydrateRoot(root, <App />);
else createRoot(root).render(<App />);
