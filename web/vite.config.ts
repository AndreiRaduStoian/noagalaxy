import fs from "node:fs";
import type { ServerResponse } from "node:http";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

const GALAXIES_DIR = path.resolve(__dirname, "../data/galaxies");
const CHUNK_SIZE = 25_000;
const AUTO_SPLIT_BYTES = 20 * 1024 * 1024;
const STATIC_FILES = new Set(["positions.bin", "star_meta.bin", "clusters.json", "manifest.json", "stars.json"]);
const STAR_CHUNK_RE = /^stars_\d+\.json$/;

const MIME: Record<string, string> = {
  ".bin": "application/octet-stream",
  ".json": "application/json; charset=utf-8",
};

function isWebDataAsset(name: string): boolean {
  return STATIC_FILES.has(name) || STAR_CHUNK_RE.test(name);
}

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

function writeSplitStars(starsPath: string, outData: string): number {
  const stars: unknown[] = JSON.parse(fs.readFileSync(starsPath, "utf-8"));
  const chunks: string[] = [];
  for (let i = 0, idx = 0; i < Math.max(1, stars.length); i += CHUNK_SIZE, idx++) {
    const name = `stars_${idx}.json`;
    fs.writeFileSync(path.join(outData, name), JSON.stringify(stars.slice(i, i + CHUNK_SIZE)));
    chunks.push(name);
  }
  fs.writeFileSync(
    path.join(outData, "manifest.json"),
    JSON.stringify({ starCount: stars.length, chunkSize: CHUNK_SIZE, chunks }, null, 2),
  );
  return chunks.length;
}

function galaxyDataPlugin(): Plugin {
  const dataDir = resolveGalaxyDir();
  const relDir = path.relative(path.resolve(__dirname, ".."), dataDir);

  const serveMiddleware = (reqUrl: string | undefined, res: ServerResponse, next: () => void) => {
    const cleanUrl = (reqUrl ?? "").split("?")[0];
    if (!cleanUrl.startsWith("/data/")) return next();
    const name = cleanUrl.slice("/data/".length);
    if (!isWebDataAsset(name)) return next();

    const filePath = path.join(dataDir, name);
    if (!fs.existsSync(filePath)) {
      res.statusCode = 404;
      res.end("Not found");
      return;
    }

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
      fs.rmSync(outData, { recursive: true, force: true });
      fs.mkdirSync(outData, { recursive: true });

      for (const name of ["positions.bin", "star_meta.bin", "clusters.json"]) {
        const src = path.join(dataDir, name);
        if (fs.existsSync(src)) fs.copyFileSync(src, path.join(outData, name));
      }

      const manifestSrc = path.join(dataDir, "manifest.json");
      if (fs.existsSync(manifestSrc)) {
        fs.copyFileSync(manifestSrc, path.join(outData, "manifest.json"));
        for (const entry of fs.readdirSync(dataDir)) {
          if (STAR_CHUNK_RE.test(entry)) {
            fs.copyFileSync(path.join(dataDir, entry), path.join(outData, entry));
          }
        }
        return;
      }

      // Legacy snapshot fallback: auto-chunk large stars.json so Wrangler/Cloudflare 25 MiB limit never triggers
      const legacyStars = path.join(dataDir, "stars.json");
      if (fs.existsSync(legacyStars)) {
        if (fs.statSync(legacyStars).size > AUTO_SPLIT_BYTES) {
          const n = writeSplitStars(legacyStars, outData);
          console.log(`[galaxy-data] Auto-split legacy stars.json into ${n} chunks in dist/data`);
        } else {
          fs.copyFileSync(legacyStars, path.join(outData, "stars.json"));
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
