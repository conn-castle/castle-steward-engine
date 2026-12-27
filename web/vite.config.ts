import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "/",
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8420",
    },
  },
  build: {
    outDir: "../castle_steward_engine/ui",
    emptyOutDir: true,
  },
  test: {
    projects: [
      { test: { name: "node", include: ["src/**/*.test.ts"], unstubGlobals: true } },
      {
        extends: true,
        test: {
          name: "dom",
          include: ["src/**/*.test.tsx"],
          environment: "jsdom",
          css: true,
          isolate: false,
          setupFiles: ["./src/test/setup.ts"],
        },
      },
    ],
  },
});
