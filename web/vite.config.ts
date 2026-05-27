import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Link previews need the full address of the page. Vercel provides its own.
const host = process.env.VERCEL_PROJECT_PRODUCTION_URL;
const site = host ? `https://${host}/` : "https://pizzaparth.github.io/tensora/";

export default defineConfig({
  // Relative paths work at any address: a domain, or a folder on GitHub Pages.
  base: "./",
  plugins: [
    react(),
    { name: "site-address", transformIndexHtml: (html) => html.replaceAll("%SITE%", site) },
  ],
  // The benchmark numbers are read from the repository root.
  server: { fs: { allow: [".."] } },
  build: { chunkSizeWarningLimit: 1200 },
});
