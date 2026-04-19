// Puts the page's text into index.html, so that it is readable before (or
// without) JavaScript.
import { readFile, rm, writeFile } from "node:fs/promises";

const { render } = await import("../.prerender/prerender.js");
const page = new URL("../dist/index.html", import.meta.url);
const html = await readFile(page, "utf8");
if (!html.includes("<!--app-->")) throw new Error("index.html has no <!--app--> marker");
await writeFile(page, html.replace("<!--app-->", () => render()));
await rm(new URL("../.prerender", import.meta.url), { recursive: true });
