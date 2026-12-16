import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

/** Fonts for an Edge app window: ship only the .woff2 files (the .woff fallbacks @fontsource
 *  lists are never requested by a browser that reads woff2), and preload them from index.html
 *  so the first layout already uses Be Vietnam Pro instead of laying text out twice. */
function offlineFonts(): Plugin {
  return {
    name: "medivoice-offline-fonts",
    apply: "build",
    generateBundle(_options, bundle) {
      for (const [name, file] of Object.entries(bundle)) {
        if (name.endsWith(".woff")) {
          delete bundle[name];
        } else if (file.type === "asset" && name.endsWith(".css")) {
          file.source = String(file.source).replace(/,\s*url\([^)]*\.woff\)\s*format\(["']woff["']\)/g, "");
        }
      }
    },
    transformIndexHtml: {
      order: "post",
      handler(_html, ctx) {
        const fonts = Object.keys(ctx.bundle ?? {})
          .filter((name) => name.endsWith(".woff2"))
          .sort();
        return fonts.map((name) => ({
          tag: "link",
          attrs: { rel: "preload", as: "font", type: "font/woff2", crossorigin: true, href: `/${name}` },
          injectTo: "head" as const,
        }));
      },
    },
  };
}

// Built output (web/dist) is served by src/web/server.py; `pnpm dev` proxies the API to it.
export default defineConfig({
  plugins: [react(), offlineFonts()],
  base: "/",
  build: { outDir: "dist", emptyOutDir: true, assetsInlineLimit: 0, chunkSizeWarningLimit: 900 },
  // MEDIVOICE_API points the dev server at another back end (e.g. a --fake one on another port).
  server: { port: 5178, proxy: { "/api": { target: process.env.MEDIVOICE_API ?? "http://127.0.0.1:8765", changeOrigin: false } } },
});
