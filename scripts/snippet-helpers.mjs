// Shared snippet extraction and wrapping utilities for sync-doc-outputs.mjs and verify-snippets.mjs.
// Guarantees zero skipped .up snippets across README.md, docs/**/*.md, website docs/examples/playground/reference.

import fs from "node:fs";
import path from "node:path";

export function collectModExports(srcDir) {
  const exportsSet = new Set();
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.name.endsWith(".up")) {
        const txt = fs.readFileSync(full, "utf8");
        for (const m of txt.matchAll(/^(?:func|class|enum|const)\s+(?:\[[^\]]+\]\.)?([A-Za-z][A-Za-z0-9_]*)\b/gm)) {
          if (!m[1].startsWith("_")) exportsSet.add(m[1]);
        }
      }
    }
  }
  walk(srcDir);
  return exportsSet;
}

export function extractDocSnippets(rootDir) {
  const docsDataDir = path.join(rootDir, "website", "src", "data", "docs");
  const files = fs.readdirSync(docsDataDir).filter((f) => f.endsWith(".upx")).sort();
  const snippets = [];
  const seen = new Set();
  for (const f of files) {
    const txt = fs.readFileSync(path.join(docsDataDir, f), "utf8");
    const re = /snippetId:\s*"([^"]+)"[\s\S]*?codeLang:\s*"([^"]+)"[\s\S]*?code:\s*("(?:[^"\\]|\\.)*")/g;
    let m;
    while ((m = re.exec(txt)) !== null) {
      if (m[2] !== "up") continue;
      const id = m[1];
      if (seen.has(id)) {
        throw new Error(`Duplicate snippetId "${id}" in ${f}`);
      }
      seen.add(id);
      snippets.push({ id, file: f, code: JSON.parse(m[3]) });
    }
  }
  return snippets;
}

export function extractReferenceExamples(rootDir) {
  const txt = fs.readFileSync(path.join(rootDir, "website", "src", "data", "reference.upx"), "utf8");
  const m = txt.match(/export const REFERENCE_ITEMS = (\[[\s\S]*\])/);
  if (!m) throw new Error("Failed to parse REFERENCE_ITEMS in website/src/data/reference.upx");
  const items = JSON.parse(m[1]);
  const out = [];
  for (const it of items) {
    const ex = (it.example || "").trim();
    if (!ex) continue;
    out.push({
      name: it.name,
      signature: it.signature || "",
      code: ex
    });
  }
  return out;
}

export function extractShowcaseExamples(rootDir) {
  const txt = fs.readFileSync(path.join(rootDir, "website", "src", "data", "examples.upx"), "utf8");
  const m = txt.match(/export const SHOWCASE_EXAMPLES = (\[[\s\S]*\])/);
  if (!m) throw new Error("Failed to parse SHOWCASE_EXAMPLES in website/src/data/examples.upx");
  return JSON.parse(m[1]);
}

export function buildReferenceSnippetCode(refItem, allModExports) {
  let body = refItem.code
    .replace(/^import\s+up\.num\b/gm, "import mod")
    .replace(/\bfrom\s+up\.num\b/gm, "from mod");

  if (body.includes("func main(")) {
    return body;
  }

  const lines = body.split("\n");
  const lastLine = lines[lines.length - 1].trim();
  let printLine = "";
  const extraImports = new Set();

  if (refItem.name === "npySave" || refItem.name === "csvSave") {
    lines[lines.length - 1] = "written = " + lastLine;
    printLine = 'print("written bytes =", written)';
  } else if (refItem.name === "watchValue") {
    extraImports.add("toNdArray");
    printLine = 'print("alerts =", alerts.values.toNdArray().toString())';
  } else {
    const assignM = lastLine.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$/);
    if (assignM) {
      const v = assignM[1];
      const rhs = assignM[2];
      const name = refItem.name;
      if (name === "upNumVersion") {
        printLine = `print("${v} =", ${v})`;
      } else if (name === "ndArgsort") {
        extraImports.add("ndShapeStr");
        printLine = `print("${v} =", ndShapeStr(${v}))`;
      } else if (name === "powerIteration") {
        printLine = `print("eigenvalue =", formatFloat(${v}.eigenvalue, 6), "iters =", ${v}.iterations)`;
      } else if (name === "fft") {
        printLine = `print("len =", len(${v}.re), "dc =", formatFloat(${v}.re[0], 4))`;
      } else if (name === "fft2") {
        printLine = `print("shape =", ${v}.rows, "x", ${v}.cols, "dc =", formatFloat(${v}.re.get2(0, 0), 4))`;
      } else if (name === "welchPsd") {
        printLine = `print("bins =", ${v}.freqs.size, "df =", formatFloat(${v}.freqs.get1(1), 2), "Hz")`;
      } else if (
        name === "ttest1Samp" ||
        name === "ttestInd" ||
        name === "chi2GoodnessOfFit" ||
        name === "spearmanr"
      ) {
        printLine = `print("statistic =", formatFloat(${v}.statistic, 4), "pvalue =", formatFloat(${v}.pvalue, 6))`;
      } else if (
        name === "minimizeNelderMead"
      ) {
        extraImports.add("toNdArray");
        printLine = `print("${v} =", ${v}.toNdArray().toString())`;
      } else if (
        name === "minimizeBfgs" ||
        name === "minimizeCg" ||
        name === "optimize"
      ) {
        extraImports.add("toNdArray");
        printLine = `print("x =", ${v}.x.toNdArray().toString(), "fun =", formatFloat(${v}.fun, 8), "nit =", ${v}.nit)`;
      } else if (name === "odeRk45" || name === "ode") {
        printLine = `print("steps =", ${v}.steps, "y_end =", formatFloat(${v}.y.get2(${v}.t.size - 1, 0), 6))`;
      } else if (name === "csrFromDense") {
        printLine = `print("CSR", ${v}.rows, "x", ${v}.cols, "nnz =", ${v}.nnz())`;
      } else if (name === "cooFromTriplets") {
        printLine = `print("COO", ${v}.rows, "x", ${v}.cols, "nnz =", len(${v}.values))`;
      } else if (name === "npyEncode" || name === "npzArchive") {
        printLine = `print("${v} bytes =", len(${v}))`;
      } else if (
        name === "linalgTrace" ||
        name === "linalgNorm" ||
        name === "lgamma" ||
        name === "gammainc" ||
        name === "betainc" ||
        name === "normPdf" ||
        name === "normCdf" ||
        name === "normPpf" ||
        name === "tCdf" ||
        name === "chi2Cdf" ||
        name === "polyval" ||
        name === "quadAdaptive" ||
        name === "cubicSplineFit" ||
        name === "rootBrentq" ||
        name === "minimizeBrent" ||
        name === "poly" ||
        name === "scalarFn"
      ) {
        printLine = `print("${v} =", formatFloat(${v}, 6))`;
      } else {
        // Default: NdArray result
        printLine = `print("${v} =", ${v}.toString())`;
      }
    }
  }

  const finalBody = printLine ? lines.concat([printLine]).join("\n") : lines.join("\n");
  const used = new Set(extraImports);
  for (const m of finalBody.matchAll(/\b([A-Za-z][A-Za-z0-9_]*)\b/g)) {
    if (allModExports.has(m[1])) used.add(m[1]);
  }
  const impLine = used.size > 0 ? `import { ${Array.from(used).sort().join(", ")} } from mod` : "";
  return `import math\n${impLine}\n\nfunc main() {\n    ${finalBody.replace(/\n/g, "\n    ")}\n}\n`;
}

export function getPlaygroundSnippets() {
  return [
    {
      name: "fft-default",
      code: [
        "import { NUM_PI, ndLinspace, windowHann } from up.num",
        "",
        "func main() {",
        "    n = 64",
        "    t = ndLinspace(0.0, 1.0, n)",
        "    sig = t.scale(2.0 * NUM_PI * 6.0).sin().add(t.scale(2.0 * NUM_PI * 16.0).sin().scale(0.55))",
        "    psd = sig.mul(windowHann(64)).rfftPower()",
        '    print("peak bin =", psd.argmax())',
        "}"
      ].join("\n")
    },
    {
      name: "fft-1tone-blackman",
      code: [
        "import { NUM_PI, ndLinspace, windowBlackman } from up.num",
        "",
        "func main() {",
        "    n = 64",
        "    t = ndLinspace(0.0, 1.0, n)",
        "    sig = t.scale(2.0 * NUM_PI * 14.0).sin()",
        "    psd = sig.mul(windowBlackman(64)).rfftPower()",
        '    print("peak bin =", psd.argmax())',
        "}"
      ].join("\n")
    },
    {
      name: "fft-2tone-hamming",
      code: [
        "import { NUM_PI, ndLinspace, windowHamming } from up.num",
        "",
        "func main() {",
        "    n = 64",
        "    t = ndLinspace(0.0, 1.0, n)",
        "    sig = t.scale(2.0 * NUM_PI * 20.0).sin().add(t.scale(2.0 * NUM_PI * 9.0).sin().scale(0.55))",
        "    psd = sig.mul(windowHamming(64)).rfftPower()",
        '    print("peak bin =", psd.argmax())',
        "}"
      ].join("\n")
    },
    {
      name: "matrix-default",
      code: [
        "import { ndMat, ndVec } from up.num",
        "",
        "func main() {",
        "    a = ndMat(2, 2, [3.5, 1.0, 0.5, 2.0])",
        "    b = ndVec([1.0, 1.0])",
        "    x = a.solve(b)",
        "    res = a.svd()",
        '    print("det =", a.det(), "cond =", a.cond())',
        '    print("singular values =", res.s.toStr(), "x =", x.toStr())',
        "}"
      ].join("\n")
    },
    {
      name: "sim-oscillator-default",
      code: [
        "import { odeScalar } from up.num",
        "",
        "func main() {",
        "    # Damped harmonic envelope via fluent odeScalar (zeta = 0.25)",
        "    env = odeScalar((t: float, y: float) => -0.60 * y, 1.0).span(0.0, 10.0).steps(80).solveRk4()",
        '    print("envelope(10.0) =", formatFloat(env.get1(80), 5))',
        "}"
      ].join("\n")
    },
    {
      name: "sim-lotka-default",
      code: [
        "import { odeScalar } from up.num",
        "",
        "func main() {",
        "    # Fluent RK4 Lotka-Volterra predator-prey update",
        "    prey = odeScalar((t: float, y: float) => 1.1 * y - 0.25 * y * 0.8, 1.6).span(0.0, 12.0).steps(100).solveRk4()",
        '    print("prey(12.0) =", formatFloat(prey.get1(100), 4))',
        "}"
      ].join("\n")
    },
    {
      name: "sim-polyfit-default",
      code: [
        "import { ndLinspace } from up.num",
        "",
        "func main() {",
        "    xs = ndLinspace(-1.0, 1.0, 18)",
        "    ys = xs.scale(2.4).sin().add(xs.mul(xs).scale(0.25))",
        "    p = xs.fitPoly(ys, 3)",
        '    print("p(0.5) =", formatFloat(p.eval(0.5), 5))',
        "}"
      ].join("\n")
    }
  ];
}
