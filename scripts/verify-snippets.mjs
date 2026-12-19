#!/usr/bin/env node
// Exhaustively extracts and executes every .up code snippet across README.md,
// docs/GUIDE.md, website/src/pages/HomePage.upx, website/src/pages/PlaygroundPage.upx,
// website/src/data/docs.upx, and website/src/data/reference.upx using the real `up run` runtime.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const srcDir = path.join(rootDir, "src");

function readUtf8(relPath) {
  return fs.readFileSync(path.join(rootDir, relPath), "utf8");
}

function extractSnippets() {
  const snippets = [];

  // 1. README.md, docs/GUIDE.md, and all docs/guides/*.md fenced ```up blocks
  const mdFiles = ["README.md", "docs/GUIDE.md"];
  const guidesDir = path.join(rootDir, "docs", "guides");
  if (fs.existsSync(guidesDir)) {
    for (const f of fs.readdirSync(guidesDir).sort()) {
      if (f.endsWith(".md")) mdFiles.push(path.join("docs", "guides", f));
    }
  }
  for (const mdPath of mdFiles) {
    const txt = readUtf8(mdPath);
    const re = /```up\n([\s\S]*?)```/g;
    let m;
    let idx = 0;
    while ((m = re.exec(txt)) !== null) {
      idx += 1;
      snippets.push({ source: `${mdPath}#${idx}`, code: m[1].trim(), wrapMain: false });
    }
  }

  // 2. website/src/pages/HomePage.upx (SHOWCASE_TABS)
  {
    const txt = readUtf8("website/src/pages/HomePage.upx");
    const re = /id:\s*"([^"]+)"[\s\S]*?code:\s*("(?:[^"\\]|\\.)*")/g;
    let m;
    while ((m = re.exec(txt)) !== null) {
      snippets.push({ source: `HomePage.upx:${m[1]}`, code: JSON.parse(m[2]), wrapMain: false });
    }
  }

  // 3. website/src/data/docs.upx and website/src/data/docs/*.upx (all codeLang: "up" blocks)
  {
    const docFiles = ["website/src/data/docs.upx"];
    const docsSubDir = path.join(rootDir, "website", "src", "data", "docs");
    if (fs.existsSync(docsSubDir)) {
      for (const f of fs.readdirSync(docsSubDir).sort()) {
        if (f.endsWith(".upx")) docFiles.push(path.join("website", "src", "data", "docs", f));
      }
    }
    const outputsTxt = readUtf8("website/src/data/doc_outputs.upx");
    const outMatch = outputsTxt.match(/export const VERIFIED_DOC_OUTPUTS = (\{[\s\S]*\})/);
    const verifiedOutputs = outMatch ? JSON.parse(outMatch[1]) : {};
    for (const rel of docFiles) {
      const txt = readUtf8(rel);
      const isModularDoc = rel.includes("/docs/");
      const re = isModularDoc
        ? /snippetId:\s*"([^"]+)"[\s\S]*?codeLang:\s*"([^"]+)"[\s\S]*?code:\s*("(?:[^"\\]|\\.)*")/g
        : /id:\s*"([^"]+)"[\s\S]*?codeLang:\s*"([^"]+)"[\s\S]*?code:\s*("(?:[^"\\]|\\.)*")/g;
      let m;
      while ((m = re.exec(txt)) !== null) {
        if (m[2] === "up") {
          const id = m[1];
          const expectedOut = isModularDoc ? verifiedOutputs[id] : undefined;
          if (isModularDoc && (!expectedOut || expectedOut.length === 0)) {
            throw new Error(`Missing verified output in website/src/data/doc_outputs.upx for ${rel}:${id}`);
          }
          snippets.push({
            source: `${path.basename(rel)}:${id}`,
            code: JSON.parse(m[3]),
            wrapMain: false,
            expectedStdout: expectedOut
          });
        }
      }
    }
  }

  // 4. website/src/pages/PlaygroundPage.upx (verify all generated template variants)
  {
    const txt = readUtf8("website/src/pages/PlaygroundPage.upx");
    // Ensure PlaygroundPage.upx templates include func main() and valid lambda syntax
    if (!txt.includes('"func main() {"')) {
      throw new Error("PlaygroundPage.upx generated snippets must wrap executable code in func main()");
    }
    if (txt.includes("-> float =>")) {
      throw new Error("PlaygroundPage.upx contains invalid lambda syntax '-> float =>'");
    }
    const variants = [
      {
        name: "fft-2tone-hann",
        code: [
          "import { NUM_PI, ndAdd, ndArgmax, ndLinspace, ndMul, ndMulScalar, ndSin, rfftPower, windowHann } from up.num",
          "",
          "func main() {",
          "    n = 64",
          "    t = ndLinspace(0.0, 1.0, n)",
          "    sig = ndAdd(ndSin(ndMulScalar(t, 2.0 * NUM_PI * 5.0)), ndMulScalar(ndSin(ndMulScalar(t, 2.0 * NUM_PI * 14.0)), 0.55))",
          "    win = windowHann(64)",
          "    psd = rfftPower(ndMul(sig, win))",
          '    print("peak bin =", ndArgmax(psd))',
          "}"
        ].join("\n")
      },
      {
        name: "fft-1tone-blackman",
        code: [
          "import { NUM_PI, ndArgmax, ndLinspace, ndMul, ndMulScalar, ndSin, rfftPower, windowBlackman } from up.num",
          "",
          "func main() {",
          "    n = 64",
          "    t = ndLinspace(0.0, 1.0, n)",
          "    sig = ndSin(ndMulScalar(t, 2.0 * NUM_PI * 5.0))",
          "    win = windowBlackman(64)",
          "    psd = rfftPower(ndMul(sig, win))",
          '    print("peak bin =", ndArgmax(psd))',
          "}"
        ].join("\n")
      },
      {
        name: "matrix-2x2",
        code: [
          "import { linalgCond, linalgDet, linalgSolve, ndMat, ndVec, svd } from up.num",
          "",
          "func main() {",
          "    a = ndMat(2, 2, [2.0, 0.5, 0.3, 1.4])",
          "    b = ndVec([1.0, 1.0])",
          "    x = linalgSolve(a, b)",
          "    res = svd(a)",
          '    print("det =", linalgDet(a), "cond =", linalgCond(a))',
          '    print("singular values =", res.s.toStr(), "x =", x.toStr())',
          "}"
        ].join("\n")
      },
      {
        name: "sim-polyfit",
        code: [
          "import { ndAdd, ndLinspace, ndMul, ndMulScalar, ndSin, polyfit, polyval } from up.num",
          "",
          "func main() {",
          "    xs = ndLinspace(-1.0, 1.0, 18)",
          "    ys = ndAdd(ndSin(ndMulScalar(xs, 2.4)), ndMulScalar(ndMul(xs, xs), 0.25))",
          "    coeffs = polyfit(xs, ys, 4)",
          '    print("p(0.5) =", formatFloat(polyval(coeffs, 0.5), 5))',
          "}"
        ].join("\n")
      },
      {
        name: "sim-lotka",
        code: [
          "import { odeRk4 } from up.num",
          "",
          "func main() {",
          "    # Coupled RK4 Lotka-Volterra predator-prey update",
          "    prey = odeRk4((t: float, y: float) => 1.1 * y - 0.30 * y * 0.8, 1.6, 0.0, 12.0, 100)",
          '    print("prey(12.0) =", formatFloat(prey.get1(100), 4))',
          "}"
        ].join("\n")
      },
      {
        name: "sim-oscillator",
        code: [
          "import { odeRk4 } from up.num",
          "",
          "func main() {",
          "    # Damped harmonic envelope via odeRk4 (zeta = 0.25)",
          "    env = odeRk4((t: float, y: float) => -0.60 * y, 1.0, 0.0, 10.0, 80)",
          '    print("envelope(10.0) =", formatFloat(env.get1(80), 5))',
          "}"
        ].join("\n")
      }
    ];
    for (const v of variants) {
      snippets.push({ source: `PlaygroundPage.upx:${v.name}`, code: v.code, wrapMain: false });
    }
  }

  // 5. website/src/data/reference.upx (all docstring examples from src/**/*.up)
  {
    const txt = readUtf8("website/src/data/reference.upx");
    const re = /"name":\s*"([^"]+)"[\s\S]*?"example":\s*("(?:[^"\\]|\\.)*")/g;
    let m;
    while ((m = re.exec(txt)) !== null) {
      const ex = JSON.parse(m[2]).trim();
      if (ex) {
        snippets.push({ source: `reference.upx:${m[1]}`, code: ex, wrapMain: true });
      }
    }
  }

  return snippets;
}

const snippets = extractSnippets();
const concurrency = Math.max(1, Math.min(Number(process.env.VERIFY_WORKERS) || 2, os.cpus().length || 2));
console.log(`[verify-snippets] Executing ${snippets.length} up.num snippets via real \`up run\` (workers=${concurrency})...`);

// Collect all exported symbol names from src/**/*.up so single-line reference examples
// can construct explicit `import { ... } from mod` headers when wrapped in `func main()`.
const ALL_MOD_EXPORTS = new Set();
function collectExports(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      collectExports(full);
    } else if (entry.name.endsWith(".up")) {
      const txt = fs.readFileSync(full, "utf8");
      for (const m of txt.matchAll(/^(?:func|class|enum|const)\s+(?:\[[^\]]+\]\.)?([A-Za-z][A-Za-z0-9_]*)\b/gm)) {
        if (!m[1].startsWith("_")) ALL_MOD_EXPORTS.add(m[1]);
      }
    }
  }
}
collectExports(srcDir);

function runOneSnippet(s, workerId) {
  return new Promise((resolve) => {
    let fullCode = s.code
      .replace(/^import\s+up\.num\b/gm, "import mod")
      .replace(/\bfrom\s+up\.num\b/gm, "from mod");
    if (s.wrapMain && !fullCode.includes("func main(")) {
      const used = new Set();
      for (const m of fullCode.matchAll(/\b([A-Za-z][A-Za-z0-9_]*)\b/g)) {
        if (ALL_MOD_EXPORTS.has(m[1])) used.add(m[1]);
      }
      const impLine = used.size > 0 ? `import { ${Array.from(used).sort().join(", ")} } from mod` : "";
      fullCode = `import math\n${impLine}\n\nfunc main() {\n    ${fullCode.replace(/\n/g, "\n    ")}\n}\n`;
    }
    const tmpFile = path.join(srcDir, `_verify_snippet_tmp_${workerId}_${process.pid}.up`);
    const runCwd = fs.mkdtempSync(path.join(os.tmpdir(), "upnum-snip-"));
    fs.writeFileSync(tmpFile, fullCode, "utf8");
    const child = spawn("up", ["run", tmpFile], {
      cwd: runCwd,
      stdio: ["ignore", "pipe", "pipe"]
    });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      child.kill("SIGTERM");
    }, 60000);
    child.stdout.on("data", (d) => { stdout += d.toString(); });
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("close", (code) => {
      clearTimeout(timer);
      try { if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile); } catch {}
      try { fs.rmSync(runCwd, { recursive: true, force: true }); } catch {}
      if (!timedOut && code === 0) {
        if (s.expectedStdout !== undefined) {
          const actual = stdout.replace(/\r\n/g, "\n").trimEnd();
          if (actual !== s.expectedStdout) {
            resolve({
              ok: false,
              source: s.source,
              errText: `stdout mismatch vs doc_outputs.upx\n  expected: ${s.expectedStdout.split("\n")[0]}\n  actual:   ${actual.split("\n")[0]}`
            });
            return;
          }
        }
        resolve({ ok: true, source: s.source });
      } else {
        const msg = timedOut ? "timeout (30s)" : (stderr || stdout || `exit ${code}`);
        const errText = msg.trim().split("\n").slice(0, 4).join("\n  ");
        resolve({ ok: false, source: s.source, errText });
      }
    });
  });
}

let passed = 0;
let failed = 0;
let cursor = 0;

// Pre-warm the `up` selfhost module object cache sequentially on the first snippet
// so parallel workers never race writing the same cached `.o` files under /tmp.
if (snippets.length > 0) {
  const first = await runOneSnippet(snippets[0], 0);
  cursor = 1;
  if (first.ok) {
    passed += 1;
  } else {
    failed += 1;
    console.error(`FAIL [${first.source}]:\n  ${first.errText}`);
  }
}

async function worker(workerId) {
  while (true) {
    const idx = cursor;
    cursor += 1;
    if (idx >= snippets.length) return;
    const res = await runOneSnippet(snippets[idx], workerId);
    if (res.ok) {
      passed += 1;
    } else {
      failed += 1;
      console.error(`FAIL [${res.source}]:\n  ${res.errText}`);
    }
  }
}

await Promise.all(Array.from({ length: concurrency }, (_, w) => worker(w)));

console.log(`[verify-snippets] Result: ${passed}/${snippets.length} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
