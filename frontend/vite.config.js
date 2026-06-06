import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies /estimate to the FastAPI app (uvicorn on :8000) so the
// frontend can call a same-origin relative URL with no CORS setup.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      "/estimate": "http://localhost:8000",
    },
  },
});
