import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

const GALAXIES_DIR = path.resolve(__dirname, "../data/galaxies");
const WEB_ASSETS = ["positions.bin", "stars.json", "clusters.json"];

const MIME: Record<string, string> = {
  ".bin": "application/octet-stream",
  ".json": "application/json; charset=utf-8",
};

function resolveGalaxyDir(): string {
  const requested = process.env.GALAXY?.trim();
  if (requested) {
    for (const candidate of [requested, `${requested}_galaxy`]) {
      const full = path.join(GALAXIES_DIR, candidate);
      if (fs.existsSync(full) && fs.statSync(full).isDirectory()) return full;
    }
    throw new Error(`Galaxy snapshot "${requested}" not found in ${GALAXIES_DIR}`);
  }

  if (!fs.existsSync(GALAXIES_DIR)) return GALAXIES_DIR;

  const dirs = fs
    .readdirSync(GALAXIES_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory() && fs.existsSync(path.join(GALAXIES_DIR, d.name, "positions.bin")))
    .map((d) => d.name)
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

  if (dirs.length === 0) return GALAXIES_DIR;
  return path.join(GALAXIES_DIR, dirs[dirs.length - 1]);
}

function galaxyDataPlugin(): Plugin {
  const dataDir = resolveGalaxyDir();
  const relDir = path.relative(path.resolve(__dirname, ".."), dataDir);

  const serveMiddleware = (reqUrl: string | undefined, res: any, next: () => void) => {
    const cleanUrl = (reqUrl ?? "").split("?")[0];
    if (!cleanUrl.startsWith("/data/")) return next();
    const name = cleanUrl.slice("/data/".length);
    if (!WEB_ASSETS.includes(name)) return next();

    const filePath = path.join(dataDir, name);
    if (!fs.existsSync(filePath)) return next();

    res.setHeader("Content-Type", MIME[path.extname(name)] ?? "application/octet-stream");
    res.setHeader("Cache-Control", "no-cache");
    fs.createReadStream(filePath).pipe(res);
  };

  return {
    name: "serve-galaxy-data",
    configResolved() {
      console.log(`[galaxy-data] Using ${relDir}`);
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => serveMiddleware(req.url, res, next));
    },
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => serveMiddleware(req.url, res, next));
    },
    closeBundle() {
      const outData = path.resolve(__dirname, "dist/data");
      fs.mkdirSync(outData, { recursive: true });
      for (const name of WEB_ASSETS) {
        const src = path.join(dataDir, name);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, path.join(outData, name));
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [galaxyDataPlugin()],
  server: {
    port: 5173,
  },
});
