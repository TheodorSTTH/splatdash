import { defineConfig } from "vite";

// `npm run dev`: /ws goes to ClipGStream's splat server (live/splat_server.py), local or through an SSH tunnel
// (ssh -N -L 8765:127.0.0.1:8765 <gpu server>). `npm run build`: the splat server serves dist/ itself.
export default defineConfig({
  server: {
    proxy: {
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
});
