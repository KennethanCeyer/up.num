#!/usr/bin/env node
// Syncs runnable up.num + up.plot examples into website/public/examples/ and website/src/data/examples.upx.
// Modes:
//   node scripts/sync-examples.mjs          # sync SVGs and examples.upx from current examples/
//   node scripts/sync-examples.mjs --run    # install up.plot dep, run all 6 examples with -O3, then sync
//   node scripts/sync-examples.mjs --check  # verify zero raw <svg> in examples/*.up and sync parity

import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const examplesDir = path.join(rootDir, "examples");
const webPublicExamplesDir = path.join(rootDir, "website", "public", "examples");
const webDataPath = path.join(rootDir, "website", "src", "data", "examples.upx");

const EXAMPLES = [
  {
    id: "01_linear_algebra",
    category: "Linear Algebra",
    name: "LU, Cholesky, QR, and Thin SVD",
    summary: "Solve a 6x6 SPD stiffness system and plot its singular value spectrum with up.plot.",
    platforms: ["LU", "SVD", "QR", "up.plot"],
    thumbBase: "svd_spectrum"
  },
  {
    id: "02_spectral_fft",
    category: "Spectral FFT",
    name: "Windowed 1024 Sample RFFT",
    summary: "Recover 3 sinusoidal tones from noisy samples using Hann windowing, RFFT, and up.plot.",
    platforms: ["FFT", "Hann", "PSD", "up.plot"],
    thumbBase: "fft_spectrum"
  },
  {
    id: "03_ode_dynamics",
    category: "ODE Dynamics",
    name: "RK4 Damped Oscillator",
    summary: "Integrate damped oscillation and logistic growth with 4th order Runge-Kutta and plot curves via up.plot.",
    platforms: ["RK4", "ODE", "Quad", "up.plot"],
    thumbBase: "ode_trajectory"
  },
  {
    id: "04_splines_and_opt",
    category: "Splines & Opt",
    name: "Cubic Spline and Nelder-Mead",
    summary: "Fit a natural cubic spline, solve cos(x)=x with Brentq, minimize Rosenbrock, and plot knots via up.plot.",
    platforms: ["Spline", "Brentq", "Opt", "up.plot"],
    thumbBase: "spline_opt"
  },
  {
    id: "05_sparse_pde",
    category: "Sparse PDE",
    name: "1D Poisson CSR Solver",
    summary: "Assemble a tridiagonal CSR stiffness operator, solve via Conjugate Gradient, and compare against sin(pi x) in up.plot.",
    platforms: ["CSR", "CG", "PDE", "up.plot"],
    thumbBase: "poisson_solution"
  },
  {
    id: "06_numpy_interop",
    category: "NumPy Interop",
    name: ".npy, .npz, and CSV Roundtrip",
    summary: "Write and read lossless IEEE 754 float64 .npy, .npz ZIP archives, and 2D CSV tables, charted with up.plot.",
    platforms: [".npy", ".npz", "CSV", "up.plot"],
    thumbBase: "interop"
  }
];

const args = new Set(process.argv.slice(2));
const doRun = args.has("--run");
const doCheck = args.has("--check");
const upBin = process.env.UP_BIN || "up";

// 1. Guard: zero manual <svg> string building inside examples/*.up
for (const ex of EXAMPLES) {
  const srcPath = path.join(examplesDir, ex.id, "main.up");
  const code = fs.readFileSync(srcPath, "utf8");
  if (code.includes("<svg")) {
    console.error(`[sync-examples] FAIL: ${ex.id}/main.up contains manual <svg> markup; use up.plot instead.`);
    process.exit(1);
  }
  if (!/\b(?:import|from)\s+up\.plot\b/.test(code)) {
    console.error(`[sync-examples] FAIL: ${ex.id}/main.up must import up.plot for chart rendering.`);
    process.exit(1);
  }
}

// 2. Optional execution of all 6 examples at -O3
if (doRun) {
  console.log(`[sync-examples] Installing examples/ dependencies via \`${upBin} pkg install\`...`);
  const pkgRes = spawnSync(upBin, ["pkg", "install"], {
    cwd: examplesDir,
    stdio: "inherit"
  });
  if (pkgRes.status !== 0) {
    process.exit(pkgRes.status || 1);
  }

  for (const ex of EXAMPLES) {
    const relMain = `examples/${ex.id}/main.up`;
    console.log(`[sync-examples] Running ${upBin} run -O3 ${relMain}...`);
    const res = spawnSync(upBin, ["run", "-O3", relMain], {
      cwd: rootDir,
      encoding: "utf8",
      timeout: 180000
    });
    if (res.status !== 0) {
      console.error(`[sync-examples] FAIL running ${relMain}:\n${res.stderr || res.stdout}`);
      process.exit(res.status || 1);
    }
    if (!doCheck) {
      fs.writeFileSync(path.join(examplesDir, ex.id, "output.txt"), res.stdout, "utf8");
    }
    for (const variant of ["dark", "light"]) {
      const svgFile = path.join(examplesDir, ex.id, `${ex.thumbBase}_${variant}.svg`);
      const svg = fs.readFileSync(svgFile, "utf8");
      if (!svg.startsWith("<svg ") || !svg.includes("</svg>")) {
        console.error(`[sync-examples] FAIL invalid SVG generated: ${svgFile}`);
        process.exit(1);
      }
    }
  }
}

// 3. Build expected website/src/data/examples.upx content
const entries = EXAMPLES.map((ex) => {
  const code = fs.readFileSync(path.join(examplesDir, ex.id, "main.up"), "utf8").trimEnd();
  const output = fs.readFileSync(path.join(examplesDir, ex.id, "output.txt"), "utf8").trimEnd();
  return {
    id: ex.id,
    category: ex.category,
    name: ex.name,
    summary: ex.summary,
    platforms: ex.platforms,
    thumbDark: `/examples/${ex.id}/${ex.thumbBase}_dark.svg`,
    thumbLight: `/examples/${ex.id}/${ex.thumbBase}_light.svg`,
    audioSrc: null,
    runCmd: `up run -O3 examples/${ex.id}/main.up`,
    repoPath: `examples/${ex.id}/main.up`,
    href: `/examples#${ex.id}`,
    githubUrl: `https://github.com/KennethanCeyer/up.num/tree/main/examples/${ex.id}`,
    code,
    output
  };
});

const expectedUpx =
  "// Auto-generated from runnable examples/*/main.up (rendered with up.plot) and verified stdout outputs.\n\n" +
  "export const SHOWCASE_EXAMPLES = " +
  JSON.stringify(entries, null, 4) +
  "\n";

if (doCheck) {
  const currentUpx = fs.readFileSync(webDataPath, "utf8");
  if (currentUpx !== expectedUpx) {
    console.error("[sync-examples] FAIL: website/src/data/examples.upx is out of sync. Run `node scripts/sync-examples.mjs`.");
    process.exit(1);
  }
  for (const ex of EXAMPLES) {
    for (const variant of ["dark", "light"]) {
      const srcSvg = path.join(examplesDir, ex.id, `${ex.thumbBase}_${variant}.svg`);
      const dstSvg = path.join(webPublicExamplesDir, ex.id, `${ex.thumbBase}_${variant}.svg`);
      if (!fs.existsSync(dstSvg) || fs.readFileSync(srcSvg, "utf8") !== fs.readFileSync(dstSvg, "utf8")) {
        console.error(`[sync-examples] FAIL: ${dstSvg} is out of sync with ${srcSvg}.`);
        process.exit(1);
      }
    }
  }
  console.log(`[sync-examples] OK: all ${EXAMPLES.length} examples use up.plot (0 raw <svg>) and website assets are in sync.`);
} else {
  for (const ex of EXAMPLES) {
    const dstDir = path.join(webPublicExamplesDir, ex.id);
    fs.mkdirSync(dstDir, { recursive: true });
    for (const variant of ["dark", "light"]) {
      const srcSvg = path.join(examplesDir, ex.id, `${ex.thumbBase}_${variant}.svg`);
      const dstSvg = path.join(dstDir, `${ex.thumbBase}_${variant}.svg`);
      fs.copyFileSync(srcSvg, dstSvg);
    }
  }
  fs.writeFileSync(webDataPath, expectedUpx, "utf8");
  console.log(`[sync-examples] Synced ${EXAMPLES.length} examples (12 SVGs + website/src/data/examples.upx).`);
}
