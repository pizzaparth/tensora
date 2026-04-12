import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // Relative paths work at any address, including pizzaparth.github.io/tensora.
  base: "./",
  plugins: [react()],
  // The benchmark numbers are read from the repository root.
  server: { fs: { allow: [".."] } },
  build: { chunkSizeWarningLimit: 1200 },
});
