// Dev server: `npm run dev` proxies /api (incl. WebSockets) to API_URL (default http://localhost:8000).
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const api = process.env.API_URL || "http://localhost:8000";
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": { target: api, ws: true, changeOrigin: true } } },
  build: { chunkSizeWarningLimit: 1500, sourcemap: false },
});
