#!/usr/bin/env node
/**
 * Automated docstring extractor and 100% coverage checker for up.num.
 *
 * Parses all `src/*.up` modules and generates:
 *   - docs/REFERENCE.md
 *   - website/src/data/reference.upx
 *
 * Usage:
 *   node scripts/gen-docs.mjs          # regenerate docs and verify 100% coverage
 *   node scripts/gen-docs.mjs --check  # fail if any symbol lacks a docstring or outputs drift
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.join(repoRoot, "src");
const refMdPath = path.join(repoRoot, "docs", "REFERENCE.md");
const refUpxPath = path.join(repoRoot, "website", "src", "data", "reference.upx");
const checkMode = process.argv.includes("--check");

const MODULE_META = [
  {
    id: "mod",
    files: ["mod.up"],
    file: "mod.up",
    title: "Package Entry Point",
    summary: "Unified module re-exporting every up.num subsystem and package version metadata."
  },
  {
    id: "ndarray",
    files: ["ndarray.up", "ndarray/create.up", "ndarray/shape.up", "ndarray/fluent.up"],
    file: "ndarray.up",
    title: "NdArray, Zero-Copy Views, and Shape Ops",
    summary: "Strided row-major float64 arrays, zero-copy views, Ellipsis/negative-step sliceSpec, fancy/boolean indexing, N-D broadcasting, and fluent shape chaining."
  },
  {
    id: "ops",
    files: ["ops/arith.up", "ops/reduce.up", "ops/sort_stats.up", "ops/einsum.up", "ops.up"],
    file: "ops.up",
    title: "Elementwise Ops, Reductions, and Einsum",
    summary: "General N-D strided broadcasting arithmetic, transcendental ufuncs, comparisons, axis reductions, sorting/sets/histograms, and N-D einsum contraction engine with greedy path planning."
  },
  {
    id: "blas",
    files: ["blas.up"],
    file: "blas.up",
    title: "Runtime BLAS/LAPACK Acceleration",
    summary: "Optional zero-dependency runtime probe and CBLAS/LAPACK bridge (Accelerate, OpenBLAS, MKL, BLIS) with automatic pure-up fallback."
  },
  {
    id: "linalg",
    files: ["linalg/blas_kernels.up", "linalg/decompositions.up", "linalg/svd.up", "linalg/eig.up", "linalg/solve.up", "linalg.up"],
    file: "linalg.up",
    title: "Linear Algebra",
    summary: "BLIS 4x8 SIMD GEMM, LU, Cholesky, Householder QR, symmetric Eigh, Gram/One-Sided Jacobi SVD, Real Schur & Complex Eig, pinv, lstsq, and Pade [13/13] matrix exponential."
  },
  {
    id: "fft",
    files: ["fft/core.up", "fft/nd.up", "fft/backend.up", "fft.up"],
    file: "fft.up",
    title: "FFT, Bluestein, DCT/DST, and Spectral Analysis",
    summary: "Radix-2/4 Cooley-Tukey FFT, Bluestein O(n log n) arbitrary/prime-length FFT, 2D/N-D FFT, DCT/DST Type-II/III, FFTW3 plans, Welch PSD, and 1D convolution."
  },
  {
    id: "random",
    files: ["random.up"],
    file: "random.up",
    title: "Random Number Generation",
    summary: "Deterministic Xoshiro256** and multi-stream PCG64 generators with uniform, normal, exponential, Bernoulli, Poisson, Gamma, and Beta samplers."
  },
  {
    id: "stats",
    files: ["stats.up", "stats/fluent.up"],
    file: "stats.up",
    title: "Probability Distributions and Statistical Tests",
    summary: "Special functions, Normal/Exponential/Student-t/Chi-squared/F/Multivariate Normal distributions, t-tests, ANOVA, Mann-Whitney U, Kolmogorov-Smirnov, Pearson/Spearman/Kendall correlations, and fluent statistical chaining."
  },
  {
    id: "calculus",
    files: ["calculus.up", "calculus/opt_ode.up", "calculus/fluent.up"],
    file: "calculus.up",
    title: "Calculus, Optimization, and ODE Solvers",
    summary: "Fluent Polynomial, ScalarProblem, Optimizer, LeastSquaresProblem, and OdeProblem builders alongside gradients, Jacobian, splines, L-BFGS, Levenberg-Marquardt, RK45, and stiff Implicit Euler/BDF ODE solvers."
  },
  {
    id: "sparse",
    files: ["sparse.up", "sparse/solvers.up"],
    file: "sparse.up",
    title: "Sparse Matrices and Krylov Solvers",
    summary: "CSR, CSC, and COO formats with lossless conversions, Gustavson SpGEMM, CG/Jacobi-PCG/IC(0)-PCG, and non-symmetric BiCGSTAB/GMRES with ILU(0) preconditioning."
  },
  {
    id: "io",
    files: ["io.up"],
    file: "io.up",
    title: "NumPy and CSV I/O",
    summary: "Binary NumPy .npy (v1.0/v2.0, <f8 and <f4), multi-array .npz ZIP archives, and CSV/TSV loadtxt/savetxt helpers."
  },
  {
    id: "lazy",
    files: ["lazy.up", "lazy/parallel.up"],
    file: "lazy.up",
    title: "Lazy Kernel Fusion and upflow Parallelism",
    summary: "Zero-allocation deferred LazyArray pipelines with algebraic affine fusion and upflow multi-threaded ParallelArray execution controls."
  },
  {
    id: "stream",
    files: ["stream.up"],
    file: "stream.up",
    title: "Reactive Numeric Streams",
    summary: "Watch-style reactive numeric signals (WatchValue, WatchArray) and composable NumStream pipelines with rolling mean/std, EMA, z-score, and threshold alerts."
  },
  {
    id: "device",
    files: ["device.up"],
    file: "device.up",
    title: "Hardware Device Acceleration and @device Annotations",
    summary: "Zero-error @device(\"...\") annotation dispatch (MPS, GPU/CUDA, ROCm, TPU, NPU, Accelerate AMX/vDSP, BLAS, SIMD, CPU) with runtime capability probing and fluent DeviceArray execution."
  }
];

function parseDocLines(rawLines) {
  const lines = rawLines.map((l) => l.replace(/^\s*## ?/, ""));
  const summaryParts = [];
  const params = [];
  let returns = "";
  const exampleLines = [];
  let inExample = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (inExample) {
      exampleLines.push(line.replace(/^  /, ""));
      continue;
    }
    if (trimmed === "Example:" || trimmed === "Examples:") {
      inExample = true;
      continue;
    }
    if (trimmed.startsWith("@param ")) {
      const rest = trimmed.slice(7).trim();
      const sp = rest.indexOf(" ");
      if (sp > 0) {
        params.push({ name: rest.slice(0, sp), desc: rest.slice(sp + 1).trim() });
      } else {
        params.push({ name: rest, desc: "" });
      }
      continue;
    }
    if (trimmed.startsWith("@return ")) {
      returns = trimmed.slice(8).trim();
      continue;
    }
    if (trimmed.length > 0) {
      summaryParts.push(trimmed);
    }
  }

  return {
    summary: summaryParts.join(" "),
    params,
    returns,
    example: exampleLines.join("\n").trim()
  };
}

function parseFuncHeader(raw, isMethod) {
  const prefix = isMethod ? /^\s+(?:pub\s+)?func\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/ : /^(?:pub\s+)?func\s+((?:\[*[A-Za-z_][A-Za-z0-9_]*\]*\.)?[A-Za-z_][A-Za-z0-9_.]*)\s*\(/;
  const m = raw.match(prefix);
  if (!m) return null;
  const name = m[1];
  const openIdx = raw.indexOf("(", m.index + m[0].length - 1);
  let depth = 0;
  let closeIdx = -1;
  for (let k = openIdx; k < raw.length; k++) {
    if (raw[k] === "(") depth += 1;
    else if (raw[k] === ")") {
      depth -= 1;
      if (depth === 0) {
        closeIdx = k;
        break;
      }
    }
  }
  if (closeIdx < 0) return null;
  const paramStr = raw.slice(openIdx + 1, closeIdx).trim();
  const rest = raw.slice(closeIdx + 1);
  const retMatch = rest.match(/^\s*->\s*([^\s{=]+)/);
  const retType = retMatch ? retMatch[1].trim() : null;
  return { name, paramStr, retType };
}

function parseModule(meta) {
  const symbols = [];
  const missing = [];
  const fileList = meta.files || [meta.file];

  for (const relFile of fileList) {
  const filePath = path.join(srcDir, relFile);
  const text = fs.readFileSync(filePath, "utf8");
  const lines = text.split(/\r?\n/);

  let docBuffer = [];
  let currentClass = null;
  let braceDepth = 0;

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trimmed = raw.trim();
    const lineNum = i + 1;

    if (trimmed.startsWith("##")) {
      docBuffer.push(raw);
      continue;
    }

    if (trimmed.startsWith("@")) {
      continue;
    }

    if (trimmed === "" || trimmed.startsWith("#")) {
      if (trimmed === "") {
        docBuffer = [];
      }
      continue;
    }

    // Top-level declarations (braceDepth === 0)
    if (braceDepth === 0) {
      const classMatch = raw.match(/^(?:pub\s+)?(class|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b/);
      if (classMatch) {
        const kind = classMatch[1];
        const name = classMatch[2];
        const hasDoc = docBuffer.length > 0;
        const parsed = parseDocLines(docBuffer);
        if (!hasDoc || !parsed.summary) {
          missing.push(`${relFile}:${lineNum} ${kind} ${name}`);
        }
        const sym = {
          id: `${meta.id}-${name.toLowerCase()}`,
          module: meta.id,
          moduleTitle: meta.title,
          file: `src/${relFile}`,
          line: lineNum,
          kind,
          name,
          signature: `${kind} ${name}`,
          summary: parsed.summary,
          params: parsed.params,
          returns: parsed.returns,
          example: parsed.example,
          fields: [],
          methods: []
        };
        symbols.push(sym);
        currentClass = sym;
        docBuffer = [];
      } else {
        const constMatch = raw.match(/^(?:pub\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^=]+)=\s*(.+)$/);
        if (constMatch) {
          const name = constMatch[1];
          const typeName = constMatch[2].trim();
          const val = constMatch[3].trim();
          const hasDoc = docBuffer.length > 0;
          const parsed = parseDocLines(docBuffer);
          if (!hasDoc || !parsed.summary) {
            missing.push(`${relFile}:${lineNum} const ${name}`);
          }
          symbols.push({
            id: `${meta.id}-${name.toLowerCase()}`,
            module: meta.id,
            moduleTitle: meta.title,
            file: `src/${relFile}`,
            line: lineNum,
            kind: "const",
            name,
            signature: `const ${name}: ${typeName} = ${val}`,
            summary: parsed.summary,
            params: parsed.params,
            returns: parsed.returns,
            example: parsed.example
          });
          docBuffer = [];
        } else {
          const funcMatch = parseFuncHeader(raw, false);
          if (funcMatch) {
            const name = funcMatch.name;
            const paramStr = funcMatch.paramStr;
            const retType = funcMatch.retType ? funcMatch.retType : "nil";
            const isReceiver = name.includes(".");
            const hasDoc = docBuffer.length > 0;
            const parsed = parseDocLines(docBuffer);
            if (!hasDoc || !parsed.summary) {
              missing.push(`${relFile}:${lineNum} func ${name}`);
            }
            symbols.push({
              id: `${meta.id}-${name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}`,
              module: meta.id,
              moduleTitle: meta.title,
              file: `src/${relFile}`,
              line: lineNum,
              kind: isReceiver ? "method" : "func",
              name,
              signature: `func ${name}(${paramStr}) -> ${retType}`,
              summary: parsed.summary,
              params: parsed.params,
              returns: parsed.returns,
              example: parsed.example
            });
            docBuffer = [];
          } else {
            docBuffer = [];
          }
        }
      }
    } else if (braceDepth === 1 && currentClass) {
      // Inside a class body: capture fields and methods
      const methodMatch = parseFuncHeader(raw, true);
      if (methodMatch) {
        const mName = methodMatch.name;
        const paramStr = methodMatch.paramStr;
        const retType = methodMatch.retType ? methodMatch.retType : (mName === "init" ? currentClass.name : "nil");
        const fullName = `${currentClass.name}.${mName}`;
        const hasDoc = docBuffer.length > 0;
        const parsed = parseDocLines(docBuffer);
        if (!hasDoc || !parsed.summary) {
          missing.push(`${relFile}:${lineNum} method ${fullName}`);
        }
        const mSym = {
          id: `${meta.id}-${fullName.toLowerCase().replaceAll(".", "-")}`,
          module: meta.id,
          moduleTitle: meta.title,
          file: `src/${relFile}`,
          line: lineNum,
          kind: "method",
          owner: currentClass.name,
          name: fullName,
          shortName: mName,
          signature: `func ${fullName}(${paramStr}) -> ${retType}`,
          summary: parsed.summary,
          params: parsed.params,
          returns: parsed.returns,
          example: parsed.example
        };
        currentClass.methods.push(mSym);
        symbols.push(mSym);
        docBuffer = [];
      } else {
        const fieldMatch = raw.match(/^\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<>, ]+)$/);
        if (fieldMatch && !trimmed.startsWith("func ")) {
          currentClass.fields.push({ name: fieldMatch[1], type: fieldMatch[2].trim() });
        }
        docBuffer = [];
      }
    } else {
      docBuffer = [];
    }

    // Track brace depth (strip strings and comments first)
    const stripped = raw.replace(/"(?:\\.|[^"\\])*"/g, "").replace(/#.*$/, "");
    for (const ch of stripped) {
      if (ch === "{") braceDepth += 1;
      else if (ch === "}") {
        braceDepth -= 1;
        if (braceDepth <= 0) {
          braceDepth = 0;
          currentClass = null;
        }
      }
    }
  }
  }

  return {
    ...meta,
    symbols,
    missing
  };
}

function generateMarkdown(modules, stats) {
  const out = [];
  out.push("# up.num API Reference");
  out.push("");
  out.push(
    `Complete API reference for \`up.num\` covering ${stats.totalSymbols} exported symbols across ${stats.moduleCount} modules.`
  );
  out.push("");
  out.push("## Modules");
  out.push("");
  out.push("| Module | Source | Symbols | Description |");
  out.push("| --- | --- | ---: | --- |");
  for (const m of modules) {
    out.push(`| [${m.title}](#${m.id}) | \`src/${m.file}\` | ${m.symbols.length} | ${m.summary} |`);
  }
  out.push("");

  for (const m of modules) {
    out.push(`<a id="${m.id}"></a>`);
    out.push(`## ${m.title}`);
    out.push("");
    out.push(m.summary);
    out.push("");
    for (const sym of m.symbols) {
      out.push(`### \`${sym.name}\``);
      out.push("");
      out.push("```up");
      out.push(sym.signature);
      out.push("```");
      out.push("");
      out.push(sym.summary);
      out.push("");
      if (sym.fields && sym.fields.length > 0) {
        out.push("Fields:");
        for (const f of sym.fields) {
          out.push(`- \`${f.name}: ${f.type}\``);
        }
        out.push("");
      }
      if (sym.params.length > 0) {
        out.push("Parameters:");
        for (const p of sym.params) {
          out.push(`- \`${p.name}\`: ${p.desc}`);
        }
        out.push("");
      }
      if (sym.returns) {
        out.push(`Returns: ${sym.returns}`);
        out.push("");
      }
      if (sym.example) {
        out.push("```up");
        out.push(sym.example);
        out.push("```");
        out.push("");
      }
    }
  }

  return out.join("\n").trimEnd() + "\n";
}

function generateUpxData(modules, stats) {
  const modSummary = modules.map((m) => ({
    id: m.id,
    file: `src/${m.file}`,
    title: m.title,
    summary: m.summary,
    count: m.symbols.length
  }));

  const items = [];
  for (const m of modules) {
    for (const s of m.symbols) {
      items.push({
        id: s.id,
        module: s.module,
        moduleTitle: s.moduleTitle,
        file: s.file,
        line: s.line,
        kind: s.kind,
        name: s.name,
        signature: s.signature,
        summary: s.summary,
        params: s.params,
        returns: s.returns,
        example: s.example,
        fields: s.fields || []
      });
    }
  }

  return [
    "// AUTO-GENERATED by scripts/gen-docs.mjs from src/**/*.up docstrings. Do not edit by hand.",
    "",
    `export const REFERENCE_STATS = ${JSON.stringify(stats, null, 4)}`,
    "",
    `export const REFERENCE_MODULES = ${JSON.stringify(modSummary, null, 4)}`,
    "",
    `export const REFERENCE_ITEMS = ${JSON.stringify(items, null, 4)}`,
    ""
  ].join("\n");
}

function collectUpFiles(dir, prefix = "") {
  const res = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) {
      res.push(...collectUpFiles(path.join(dir, entry.name), rel));
    } else if (entry.name.endsWith(".up")) {
      res.push(rel);
    }
  }
  return res.sort();
}

function main() {
  // Verify every .up file in src/** is accounted for
  const actualFiles = collectUpFiles(srcDir);
  const knownFiles = MODULE_META.flatMap((m) => m.files || [m.file]).sort();
  for (const f of actualFiles) {
    if (!knownFiles.includes(f)) {
      console.error(`[gen-docs] error: src/${f} is not registered in MODULE_META`);
      process.exit(1);
    }
  }

  const modules = MODULE_META.map(parseModule);
  const allMissing = modules.flatMap((m) => m.missing);
  const totalSymbols = modules.reduce((acc, m) => acc + m.symbols.length, 0);
  const documentedSymbols = totalSymbols - allMissing.length;
  const coveragePct = totalSymbols === 0 ? 100 : Math.round((documentedSymbols / totalSymbols) * 1000) / 10;

  const stats = {
    moduleCount: modules.length,
    totalSymbols,
    documentedSymbols,
    coveragePct
  };

  if (allMissing.length > 0) {
    console.error(`[gen-docs] FAILED: ${allMissing.length} symbol(s) missing docstrings (${coveragePct}% coverage):`);
    for (const item of allMissing) {
      console.error(`  - ${item}`);
    }
    process.exit(1);
  }

  const mdContent = generateMarkdown(modules, stats);
  const upxContent = generateUpxData(modules, stats);

  if (checkMode) {
    let drift = false;
    if (!fs.existsSync(refMdPath) || fs.readFileSync(refMdPath, "utf8") !== mdContent) {
      console.error("[gen-docs] FAILED: docs/REFERENCE.md is out of sync with src/**/*.up");
      drift = true;
    }
    if (!fs.existsSync(refUpxPath) || fs.readFileSync(refUpxPath, "utf8") !== upxContent) {
      console.error("[gen-docs] FAILED: website/src/data/reference.upx is out of sync with src/**/*.up");
      drift = true;
    }
    if (drift) {
      console.error("[gen-docs] Run `node scripts/gen-docs.mjs` to regenerate reference files.");
      process.exit(1);
    }
    console.log(
      `[gen-docs] PASS: ${totalSymbols}/${totalSymbols} symbols documented (100% coverage) across ${modules.length} modules; REFERENCE.md and reference.upx are in sync.`
    );
    return;
  }

  fs.mkdirSync(path.dirname(refMdPath), { recursive: true });
  fs.mkdirSync(path.dirname(refUpxPath), { recursive: true });
  fs.writeFileSync(refMdPath, mdContent, "utf8");
  fs.writeFileSync(refUpxPath, upxContent, "utf8");
  console.log(
    `[gen-docs] Generated docs/REFERENCE.md and website/src/data/reference.upx (${totalSymbols} symbols, 100% docstring coverage).`
  );
}

main();
