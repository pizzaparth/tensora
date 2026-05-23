import "@fontsource-variable/geist-mono/wght.css";
import "@fontsource-variable/imbue/opsz.css";
import "@fontsource-variable/instrument-sans/wght.css";
import "@fontsource-variable/newsreader/opsz-italic.css";
import "lenis/dist/lenis.css";
import "./style.css";
import { createRoot, hydrateRoot } from "react-dom/client";
import { App } from "./App";

const root = document.getElementById("root")!;
if (root.firstElementChild) hydrateRoot(root, <App />);
else createRoot(root).render(<App />);
