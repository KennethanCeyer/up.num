import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import katex from "katex";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const distDir = path.join(rootDir, "dist");
const ssrDir = path.join(rootDir, ".ssr");
const cacheDir = path.join(rootDir, ".cache");
const SITE_URL = "https://num.uplang.dev";

function uptransAssetName() {
  if (process.platform === "win32") return "uptrans-windows-x86_64.exe";
  if (process.platform === "darwin") return process.arch === "arm64" ? "uptrans-darwin-aarch64" : "uptrans-darwin-x86_64";
  return process.arch === "arm64" ? "uptrans-linux-aarch64" : "uptrans-linux-x86_64";
}

function isExecutable(p) {
  try {
    fs.accessSync(p, process.platform === "win32" ? fs.constants.F_OK : fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

async function resolveBundler() {
  const isWin = process.platform === "win32";
  const binName = isWin ? "uptrans.exe" : "uptrans";
  const candidates = [
    process.env.UPTRANS_BIN,
    path.join(os.homedir(), ".local", "bin", binName),
    isWin && process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "up", "bin", binName) : null,
    path.join(cacheDir, binName),
    isWin ? null : "/usr/local/bin/uptrans"
  ].filter(Boolean);
  for (const c of candidates) {
    if (isExecutable(c)) return c;
  }
  try {
    const found = execFileSync(isWin ? "where" : "which", [binName], { encoding: "utf8" }).split(/\r?\n/)[0].trim();
    if (found && isExecutable(found)) return found;
  } catch {}
  fs.mkdirSync(cacheDir, { recursive: true });
  const target = path.join(cacheDir, binName);
  const resp = await fetch(`https://github.com/KennethanCeyer/uptrans/releases/download/v0.3.18/${uptransAssetName()}`, {
    redirect: "follow"
  });
  if (!resp.ok) throw new Error("Failed to download uptrans: " + resp.status);
  fs.writeFileSync(target, Buffer.from(await resp.arrayBuffer()), { mode: 0o755 });
  fs.chmodSync(target, 0o755);
  return target;
}

function escapeAttr(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function injectSeo(templateHtml, route, ssrHtml, meta) {
  const canonical = `${SITE_URL}${route === "/" ? "/" : route}`;
  const jsonLd = JSON.stringify({
    "@context": "https://schema.org",
    "@type": route === "/" ? "SoftwareApplication" : "TechArticle",
    name: meta.title,
    headline: meta.title,
    description: meta.description,
    url: canonical,
    image: `${SITE_URL}/og-image.png`,
    applicationCategory: "DeveloperApplication",
    operatingSystem: "Linux, macOS, Windows",
    license: "https://www.apache.org/licenses/LICENSE-2.0",
    codeRepository: "https://github.com/KennethanCeyer/up.num"
  });

  let html = templateHtml;
  html = html.replace(/<title>[^<]*<\/title>/, `<title>${escapeAttr(meta.title)}</title>`);
  html = html.replace(
    /<meta name="description" content="[^"]*"\s*\/>/,
    `<meta name="description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    /<link rel="canonical" href="[^"]*"\s*\/>/,
    `<link rel="canonical" href="${escapeAttr(canonical)}" />`
  );
  html = html.replace(
    /<meta property="og:title" content="[^"]*"\s*\/>/,
    `<meta property="og:title" content="${escapeAttr(meta.title)}" />`
  );
  html = html.replace(
    /<meta property="og:description" content="[^"]*"\s*\/>/,
    `<meta property="og:description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    /<meta property="og:url" content="[^"]*"\s*\/>/,
    `<meta property="og:url" content="${escapeAttr(canonical)}" />`
  );
  html = html.replace(
    /<meta name="twitter:title" content="[^"]*"\s*\/>/,
    `<meta name="twitter:title" content="${escapeAttr(meta.title)}" />`
  );
  html = html.replace(
    /<meta name="twitter:description" content="[^"]*"\s*\/>/,
    `<meta name="twitter:description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    "<!--SEO_EXTRA-->",
    `<script type="application/ld+json">${jsonLd}</script>`
  );
  html = html.replace("<!--SSR_OUTLET-->", ssrHtml);
  return html;
}

function unescapeHtmlEntities(s) {
  return String(s)
    .replaceAll("&#x27;", "'")
    .replaceAll("&#39;", "'")
    .replaceAll("&apos;", "'")
    .replaceAll("&quot;", "\"")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&amp;", "&");
}

function renderMathInSsrHtml(html) {
  // Render $...$ and $...$ inside text segments outside <pre>, <code>, <script>, <style>, and existing katex tags.
  const tokenRe = /(<(?:pre|code|script|style)\b[^>]*>[\s\S]*?<\/(?:pre|code|script|style)>|<[^>]+>)/gi;
  const parts = html.split(tokenRe);
  for (let i = 0; i < parts.length; i += 2) {
    let text = parts[i];
    if (!text || !text.includes("$")) continue;
    text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => {
      try {
        return `<span class="num-display-math">${katex.renderToString(unescapeHtmlEntities(tex.trim()), { displayMode: true, throwOnError: false, strict: "ignore" })}</span>`;
      } catch {
        return _;
      }
    });
    text = text.replace(/\$([^\s$](?:[^$]*?[^\s$])?)\$/g, (full, tex) => {
      try {
        return `<span class="num-inline-math">${katex.renderToString(unescapeHtmlEntities(tex.trim()), { displayMode: false, throwOnError: false, strict: "ignore" })}</span>`;
      } catch {
        return full;
      }
    });
    parts[i] = text;
  }
  return parts.join("");
}

function copyKatexAssets() {
  const katexSrc = path.join(rootDir, "node_modules", "katex", "dist");
  const katexDest = path.join(distDir, "katex");
  const fontsDest = path.join(katexDest, "fonts");
  fs.mkdirSync(fontsDest, { recursive: true });
  fs.copyFileSync(path.join(katexSrc, "katex.min.css"), path.join(katexDest, "katex.min.css"));
  for (const f of fs.readdirSync(path.join(katexSrc, "fonts"))) {
    fs.copyFileSync(path.join(katexSrc, "fonts", f), path.join(fontsDest, f));
  }
}

function walkFiles(dir, exts, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(full, exts, out);
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      out.push(full);
    }
  }
  return out;
}

function verifyBuiltNoLiteralEntities() {
  const doubleEscRe = /&amp;(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|middot|times|minus|plusmn|le|ge|ne|rarr|larr|copy|trade|#[0-9]+|#x[0-9a-fA-F]+);/g;
  const rawEntityRe = /&(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|middot|times|minus|plusmn|le|ge|ne|rarr|larr|copy|trade|#[0-9]+|#x[0-9a-fA-F]+);/g;
  const allowedEscaperCtx = /\.replace(?:All)?\s*\(\s*(?:\/[&<>'"]\/g|["'][&<>'"]+["'])\s*,\s*["']&(?:amp|lt|gt|quot|apos|#39|#x27);["']\s*\)/g;
  const violations = [];

  // 1. Audit all authored .upx files and their emitted .ssr JS modules for literal HTML entities
  for (const dir of [path.join(rootDir, "src"), ssrDir]) {
    if (!fs.existsSync(dir)) continue;
    for (const file of walkFiles(dir, [".upx", ".js"])) {
      const rel = path.relative(rootDir, file);
      const scrubbed = fs.readFileSync(file, "utf8").replace(allowedEscaperCtx, "");
      const hits = scrubbed.match(rawEntityRe);
      if (hits) {
        violations.push(`${rel}: literal HTML entity in source/emitted JS: ${[...new Set(hits)].join(", ")}`);
      }
    }
  }

  // 2. Audit built HTML files for double-escaped entities anywhere
  for (const htmlFile of walkFiles(distDir, [".html"])) {
    const rel = path.relative(rootDir, htmlFile);
    const content = fs.readFileSync(htmlFile, "utf8");
    const m = content.match(doubleEscRe);
    if (m) {
      violations.push(`${rel}: found double-escaped HTML entities: ${[...new Set(m)].join(", ")}`);
    }
  }

  // 3. Audit built JS bundles for double-escaped entities and single-line UI strings containing raw entities
  for (const jsFile of walkFiles(distDir, [".js"])) {
    const rel = path.relative(rootDir, jsFile);
    const scrubbed = fs.readFileSync(jsFile, "utf8").replace(allowedEscaperCtx, "");
    const dbl = scrubbed.match(doubleEscRe);
    if (dbl) {
      violations.push(`${rel}: found double-escaped HTML entities in JS bundle: ${[...new Set(dbl)].join(", ")}`);
    }
    const strLitRe = /"(?:[^"\\\n\r]|\\.)*"|'(?:[^'\\\n\r]|\\.)*'/g;
    let sm;
    while ((sm = strLitRe.exec(scrubbed)) !== null) {
      const lit = sm[0];
      if (/^["']&(?:amp|lt|gt|quot|apos|nbsp|#39|#x27);["']$/.test(lit)) continue;
      if (rawEntityRe.test(lit)) {
        rawEntityRe.lastIndex = 0;
        const hits = lit.match(rawEntityRe);
        violations.push(`${rel}: literal HTML entity in JS string ${lit.slice(0, 80)} (${hits.join(", ")})`);
      }
      rawEntityRe.lastIndex = 0;
    }
  }

  if (violations.length > 0) {
    throw new Error(`HTML entity verification failed:\n  - ${violations.join("\n  - ")}`);
  }
  console.log("[build] HTML entity verification passed (0 literal/double-escaped entities in .upx, .ssr, HTML, and JS bundles)");
}

async function main() {
  const bin = await resolveBundler();
  fs.rmSync(distDir, { recursive: true, force: true });
  fs.rmSync(ssrDir, { recursive: true, force: true });

  console.log(`[build] bundling client app with ${bin}`);
  execFileSync(
    bin,
    [
      "web",
      "bundle",
      "src/main.upx",
      "-o",
      "dist",
      "--minify",
      "--sourcemap",
      "--html",
      "index.html",
      "--public-dir",
      "public"
    ],
    { cwd: rootDir, stdio: "inherit" }
  );
  copyKatexAssets();

  console.log("[build] emitting SSR modules via emit-js");
  execFileSync(bin, ["emit-js", "src", "-o", ".ssr"], {
    cwd: rootDir,
    stdio: "inherit"
  });

  const ssrMod = await import(pathToFileURL(path.join(ssrDir, "ssr.js")).href);
  const routes = ssrMod.getPrerenderRoutes();
  const baseHtml = fs.readFileSync(path.join(distDir, "index.html"), "utf8");

  for (const r of routes) {
    const rendered = r.path.startsWith("/docs") ? renderMathInSsrHtml(ssrMod.renderRoute(r.path)) : ssrMod.renderRoute(r.path);
    const fullHtml = injectSeo(baseHtml, r.path, rendered, r);
    const outFile =
      r.path === "/"
        ? path.join(distDir, "index.html")
        : path.join(distDir, r.path.replace(/^\/+/, ""), "index.html");
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, fullHtml, "utf8");
  }

  fs.copyFileSync(path.join(distDir, "index.html"), path.join(distDir, "404.html"));

  const today = new Date().toISOString().slice(0, 10);
  const sitemapUrls = routes
    .map((r) => {
      const loc = `${SITE_URL}${r.path === "/" ? "/" : r.path}`;
      const prio = r.path === "/" ? "1.0" : r.path.startsWith("/docs") ? "0.8" : "0.9";
      return `  <url>\n    <loc>${loc}</loc>\n    <lastmod>${today}</lastmod>\n    <priority>${prio}</priority>\n  </url>`;
    })
    .join("\n");
  fs.writeFileSync(
    path.join(distDir, "sitemap.xml"),
    `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${sitemapUrls}\n</urlset>\n`,
    "utf8"
  );

  verifyBuiltNoLiteralEntities();
  console.log(`[build] pre-rendered ${routes.length} SSR routes + sitemap.xml into dist/`);
}

main().catch((e) => {
  console.error("[build] fatal:", e);
  process.exit(1);
});
