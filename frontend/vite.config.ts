import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendTarget = process.env.VITE_BACKEND_URL || "http://127.0.0.1:8000";
const wsTarget = backendTarget.replace(/^http/, "ws");
const lanEnabled = process.env.ENABLE_LAN_ACCESS === "true";

export default defineConfig({
  plugins: [react()],
  server: {
    host: lanEnabled ? "0.0.0.0" : "localhost",
    port: 5173,
    strictPort: true,
    headers: {
      // Required for multi-threaded WASM if SharedArrayBuffer is available, while remaining compatible with local assets
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "credentialless",
    },
    proxy: {
      "/api": {
        target: backendTarget,
        changeOrigin: true,
      },
      "/ws": {
        target: wsTarget,
        ws: true,
      },
      "/models": {
        target: backendTarget,
        changeOrigin: true,
      },
    },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "@huggingface/transformers"],
  },
  build: {
    target: "es2022",
    outDir: "dist",
  },
});
