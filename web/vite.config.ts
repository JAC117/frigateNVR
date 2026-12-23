import { readFileSync } from "fs";
import path, { resolve } from "path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import monacoEditorPlugin from "vite-plugin-monaco-editor";

const proxyHost = process.env.PROXY_HOST || "localhost:5000";

// a module can only be in one chunk, so importing all of react-icons/lu, even
// lazily, puts every icon in the main chunk next to the ones used by name. serve
// a copy of it as a module of its own, which can be loaded separately
function lucideIcons(): Plugin {
  const id = "virtual:lucide-icons";
  const resolvedId = `\0${id}`;

  return {
    name: "lucide-icons",
    resolveId: (source) => (source === id ? resolvedId : undefined),
    load: (source) =>
      source === resolvedId
        ? readFileSync(
            resolve(
              import.meta.dirname,
              "node_modules/react-icons/lu/index.mjs",
            ),
            "utf8",
          ).replace("../lib/index.mjs", "react-icons/lib")
        : undefined,
  };
}

// https://vitejs.dev/config/
export default defineConfig({
  server: {
    proxy: {
      "/api": {
        target: `http://${proxyHost}`,
        ws: true,
      },
      "/vod": {
        target: `http://${proxyHost}`,
      },
      "/clips": {
        target: `http://${proxyHost}`,
      },
      "/exports": {
        target: `http://${proxyHost}`,
      },
      "/ws": {
        target: `ws://${proxyHost}`,
        ws: true,
      },
      "/live": {
        target: `ws://${proxyHost}`,
        ws: true,
      },
    },
  },
  build: {
    rolldownOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        login: resolve(import.meta.dirname, "login.html"),
      },
      output: {
        keepNames: true,
      },
    },
  },
  plugins: [
    react(),
    lucideIcons(),
    monacoEditorPlugin.default({
      customWorkers: [{ label: "yaml", entry: "monaco-yaml/yaml.worker" }],
      languageWorkers: ["editorWorkerService"], // we don't use any of the default languages
    }),
  ],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
});
