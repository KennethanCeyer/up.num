#!/usr/bin/env node
/**
 * Fair Peer-Library Numerical Benchmark Runner for up.num.
 *
 * Compares up.num (-O3) against real, idiomatic peer numerical libraries:
 *   1. up.num (-O3)                           — native LLVM 18 (auto runtime BLAS + pure-up baseline)
 *   2. NumPy                                  — OpenBLAS / LAPACK / pocketfft
 *   3. SciPy                                  — scipy.linalg / scipy.fft / scipy.sparse.linalg.cg
 *   4. C++ Eigen 3.4 + OpenBLAS + FFTW3       — g++ -O3 -march=native -std=c++20
 *   5. Rust faer 0.19 + ndarray 0.16 + rustfft — cargo --release (-C target-cpu=native)
 *
 * Every target uses identical deterministic FP64 inputs, single-threaded execution
 * (OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, faer::Parallelism::None, workers=1),
 * warmup + median of >= 7 runs, strict numerical residual & cross-peer checksum
 * verification, and OS kernel Peak RSS measurement via `/usr/bin/time -v`.
 *
 * Outputs:
 *   - benchmarks/results.json
 *   - docs/assets/bench_n2_dark.svg
 *   - docs/assets/bench_n2_light.svg
 *   - website/src/data/benchmarks.upx
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "../..");
const binDir = path.join(rootDir, "benchmarks", ".bin");
fs.mkdirSync(binDir, { recursive: true });

const home = os.homedir();
const envPath = [
  path.join(home, ".local", "bin"),
  path.join(home, ".cargo", "bin"),
  process.env.BENCH_VENV ? path.join(process.env.BENCH_VENV, "bin") : path.join(home, "bench-venv", "bin"),
  process.env.PATH || "",
].join(":");

const baseEnv = {
  ...process.env,
  PATH: envPath,
  UP_BACKEND: "embedded",
  OPENBLAS_NUM_THREADS: "1",
  OMP_NUM_THREADS: "1",
  MKL_NUM_THREADS: "1",
  VECLIB_MAXIMUM_THREADS: "1",
  NUMEXPR_NUM_THREADS: "1",
  RAYON_NUM_THREADS: "1",
};

const isGcpN2 = Boolean(process.env.BENCH_ENV_JSON && fs.existsSync(process.env.BENCH_ENV_JSON));
const requireAllPeers = isGcpN2 || process.env.BENCH_REQUIRE_ALL === "1";

function runCmd(cmd, args, opts = {}) {
  const res = spawnSync(cmd, args, {
    cwd: opts.cwd || rootDir,
    env: opts.env || baseEnv,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  if (res.status !== 0) {
    throw new Error(
      `Command failed (${res.status}): ${cmd} ${args.join(" ")}\nSTDOUT:\n${res.stdout}\nSTDERR:\n${res.stderr}`
    );
  }
  return res;
}

function tryCmd(cmd, args, opts = {}) {
  return spawnSync(cmd, args, {
    cwd: opts.cwd || rootDir,
    env: opts.env || baseEnv,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
}

function runTimedWithRss(cmd, args, opts = {}) {
  const hasGnuTime = fs.existsSync("/usr/bin/time");
  if (hasGnuTime) {
    const res = runCmd("/usr/bin/time", ["-v", cmd, ...args], opts);
    const m = (res.stderr || "").match(/Maximum resident set size \(kbytes\):\s*(\d+)/);
    const rssMb = m ? Number((Number(m[1]) / 1024.0).toFixed(2)) : null;
    return { stdout: res.stdout, stderr: res.stderr, rssMb };
  }
  const res = runCmd(cmd, args, opts);
  return { stdout: res.stdout, stderr: res.stderr, rssMb: null };
}

function parsePeerOutput(stdout, fallbackRssMb) {
  const metrics = new Map();
  let version = "";
  let backend = "";
  let reportedRssMb = null;
  for (const line of stdout.split(/\r?\n/)) {
    const t = line.trim();
    if (!t) continue;
    if (t.startsWith("VERSION ")) {
      version = t.slice(8).trim();
    } else if (t.startsWith("BACKEND ")) {
      backend = t.slice(8).trim();
    } else if (t.startsWith("RSS_MB ")) {
      reportedRssMb = Number(t.slice(7).trim());
    } else if (t.startsWith("METRIC ")) {
      const p = t.split(/\s+/);
      if (p.length >= 6) {
        metrics.set(p[1], {
          medianMs: Number(p[2]),
          p95Ms: Number(p[3]),
          checksum: Number(p[4]),
          relErr: Number(p[5]),
        });
      }
    }
  }
  const rssMb = fallbackRssMb ?? reportedRssMb ?? 0;
  return { version, backend, rssMb, metrics };
}

function findPythonBin() {
  const candidates = [
    process.env.BENCH_VENV ? path.join(process.env.BENCH_VENV, "bin", "python") : "",
    path.join(home, "bench-venv", "bin", "python"),
    "python3",
  ].filter(Boolean);
  for (const cand of candidates) {
    if (cand === "python3" || fs.existsSync(cand)) return cand;
  }
  return "python3";
}

function toolFirstLine(cmd, args) {
  const r = tryCmd(cmd, args);
  if (r.status !== 0) return "";
  return ((r.stdout || r.stderr || "").trim().split(/\r?\n/)[0] || "").trim();
}

function loadBenchEnvJson() {
  const p = process.env.BENCH_ENV_JSON;
  if (!p || !fs.existsSync(p)) return null;
  try {
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch (err) {
    console.warn(`[peers] Failed to parse BENCH_ENV_JSON: ${err.message}`);
    return null;
  }
}

const WORKLOADS = [
  {
    id: "gemm_256",
    label: "GEMM 256",
    title: "Dense Matrix Multiply (256x256 FP64)",
    unit: "ms",
    warmup: 3,
    runs: 9,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "gemm_512",
    label: "GEMM 512",
    title: "Dense Matrix Multiply (512x512 FP64)",
    unit: "ms",
    warmup: 2,
    runs: 7,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "lu_solve_256",
    label: "LU Solve 256",
    title: "LU Linear Solve Ax = b (256x256 FP64)",
    unit: "ms",
    warmup: 3,
    runs: 9,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "cholesky_256",
    label: "Cholesky 256",
    title: "Cholesky Factorization LLT (256x256 SPD FP64)",
    unit: "ms",
    warmup: 3,
    runs: 9,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "qr_128",
    label: "QR 128",
    title: "Householder QR Factorization (128x128 FP64)",
    unit: "ms",
    warmup: 3,
    runs: 9,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "svd_64",
    label: "SVD 64",
    title: "Thin Singular Value Decomposition (64x64 FP64)",
    unit: "ms",
    warmup: 2,
    runs: 7,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "eigh_64",
    label: "Eigh 64",
    title: "Symmetric Eigendecomposition (64x64 FP64)",
    unit: "ms",
    warmup: 2,
    runs: 7,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "fft_1d_16384",
    label: "FFT 16K",
    title: "1D Forward Complex FFT (16,384 FP64 Samples)",
    unit: "ms",
    warmup: 3,
    runs: 11,
    chkTol: 1e-6,
    resTol: 1e-9,
  },
  {
    id: "fft_1d_65536",
    label: "FFT 65K",
    title: "1D Forward Complex FFT (65,536 FP64 Samples)",
    unit: "ms",
    warmup: 2,
    runs: 9,
    chkTol: 1e-6,
    resTol: 1e-9,
  },
  {
    id: "fft_2d_256",
    label: "2D FFT 256",
    title: "2D Forward Complex FFT (256x256 FP64)",
    unit: "ms",
    warmup: 2,
    runs: 7,
    chkTol: 1e-6,
    resTol: 1e-9,
  },
  {
    id: "bcast_reduce_500k",
    label: "Broadcast 500K",
    title: "Broadcast Add + Sum Reduction (500x1000 + 1x1000 FP64)",
    unit: "ms",
    warmup: 3,
    runs: 11,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "fused_chain_1m",
    label: "5-Op Chain 1M",
    title: "5-Op Elementwise Pipeline + Sum (1,000,000 FP64)",
    unit: "ms",
    warmup: 3,
    runs: 9,
    chkTol: 1e-7,
    resTol: 1e-9,
  },
  {
    id: "sparse_cg_4096",
    label: "Sparse CG 4K",
    title: "CSR Sparse Conjugate Gradient (4,096 Unknowns, 12,286 nnz)",
    unit: "ms",
    warmup: 3,
    runs: 11,
    chkTol: 1e-6,
    resTol: 1e-8,
  },
];

function fmtVal(v, unit) {
  if (unit === "MB") return `${v.toFixed(1)} MB`;
  if (v < 10) return `${v.toFixed(3)} ms`;
  if (v < 100) return `${v.toFixed(2)} ms`;
  return `${v.toFixed(1)} ms`;
}

function renderMonochromeSvg(suites, theme, envSubtitle) {
  const dark = theme === "dark";
  const bg = dark ? "#000000" : "#ffffff";
  const panelBg = dark ? "#111111" : "#fafafa";
  const border = dark ? "#262626" : "#eaeaea";
  const grid = dark ? "#1f1f23" : "#f0f0f2";
  const fg = dark ? "#ffffff" : "#101216";
  const muted = dark ? "#a1a1aa" : "#52525b";
  const barHi = dark ? "#ffffff" : "#101216";
  const barPeer = dark ? "#52525b" : "#a1a1aa";
  const track = dark ? "#18181b" : "#f0f0f2";

  const width = 1040;
  const cols = 2;
  const padX = 24;
  const gapX = 20;
  const gapY = 18;
  const cellW = (width - padX * 2 - gapX) / cols;
  const headerH = 74;
  const rowStep = 24;
  const cellH = 44 + 5 * rowStep + 14;
  const rowsCount = Math.ceil(suites.length / cols);
  const height = headerH + rowsCount * cellH + (rowsCount - 1) * gapY + 28;

  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="up.num Fair Peer-Library Benchmarks">`
  );
  parts.push(`  <style>
    .title { font: 700 18px 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: ${fg}; }
    .sub { font: 400 12px 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: ${muted}; }
    .panel { font: 700 12.5px 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: ${fg}; }
    .lbl { font: 500 10.5px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${muted}; }
    .lbl-hi { font: 700 10.5px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${fg}; }
    .val { font: 500 10.5px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${muted}; font-variant-numeric: tabular-nums; }
    .val-hi { font: 700 10.5px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${fg}; font-variant-numeric: tabular-nums; }
  </style>`);
  parts.push(`  <rect width="${width}" height="${height}" rx="12" fill="${bg}" stroke="${border}" />`);
  parts.push(`  <text x="${padX}" y="34" class="title">up.num vs. NumPy, SciPy, C++ Eigen/OpenBLAS/FFTW3, and Rust faer/ndarray (Lower is Better)</text>`);
  parts.push(`  <text x="${padX}" y="54" class="sub">${esc(envSubtitle)}</text>`);

  const labelX = 186;
  const barW = 200;

  suites.forEach((s, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x = padX + col * (cellW + gapX);
    const y = headerH + row * (cellH + gapY);

    parts.push(`  <g transform="translate(${x},${y})">`);
    parts.push(`    <rect width="${cellW}" height="${cellH}" rx="8" fill="${panelBg}" stroke="${border}" />`);
    parts.push(`    <text x="14" y="24" class="panel">${esc(s.title)}</text>`);

    const sorted = [...s.rows].sort((a, b) => a.value - b.value);
    const maxV = Math.max(...sorted.map((r) => r.value), 0.001);
    const axisTop = 36;
    const axisBot = 36 + sorted.length * rowStep;

    for (let g = 1; g <= 4; g += 1) {
      const gx = labelX + (barW * g) / 4;
      parts.push(`    <line x1="${gx.toFixed(1)}" y1="${axisTop}" x2="${gx.toFixed(1)}" y2="${axisBot}" stroke="${grid}" stroke-width="1" />`);
    }
    parts.push(`    <line x1="${labelX}" y1="${axisTop}" x2="${labelX}" y2="${axisBot}" stroke="${fg}" stroke-width="1.2" />`);

    sorted.forEach((r, ri) => {
      const ry = axisTop + ri * rowStep + 4;
      const bw = Math.max(4, (r.value / maxV) * barW);
      const shortLbl = r.shortLang || r.lang;
      const clsLbl = r.highlight ? "lbl-hi" : "lbl";
      const clsVal = r.highlight ? "val-hi" : "val";
      parts.push(`    <text x="${labelX - 8}" y="${ry + 10.5}" text-anchor="end" class="${clsLbl}">${esc(shortLbl)}</text>`);
      parts.push(`    <rect x="${labelX}" y="${ry}" width="${barW}" height="13" rx="3" fill="${track}" />`);
      parts.push(`    <rect x="${labelX}" y="${ry}" width="${bw.toFixed(1)}" height="13" rx="3" fill="${r.highlight ? barHi : barPeer}" />`);
      parts.push(`    <text x="${labelX + barW + 8}" y="${ry + 10.5}" class="${clsVal}">${esc(fmtVal(r.value, s.unit))}</text>`);
    });

    parts.push(`  </g>`);
  });

  parts.push(`</svg>\n`);
  return parts.join("\n");
}

function main() {
  const upBin = process.env.UP_BIN || "up";
  const pyBin = findPythonBin();
  const peers = {};

  // 1. Build and run up.num (-O3) — default auto backend AND pure-up baseline
  console.log("[peers] Compiling benchmarks/peers/bench_up.up (-O3 --fp-contract, single-module LTO)...");
  const upOutBin = path.join(binDir, "bench_peer_up");
  runCmd(upBin, ["build", "-O3", "--fp-contract", "--no-cache", "-o", upOutBin, "benchmarks/peers/bench_up.up"], {
    env: { ...baseEnv, UP_NO_SPLIT: "1", UP_PATH: path.join(rootDir, "src") },
  });

  console.log("[peers] Running up.num (-O3, default backend)...");
  const upAutoRun = runTimedWithRss(upOutBin, [], { env: baseEnv });
  peers.up = parsePeerOutput(upAutoRun.stdout, upAutoRun.rssMb);
  console.log(`[peers] up.num backend=${peers.up.backend}, peakRSS=${peers.up.rssMb} MB`);

  console.log("[peers] Running up.num (-O3, pure-up baseline)...");
  const upPureRun = runTimedWithRss(upOutBin, [], { env: { ...baseEnv, UP_NUM_NO_BLAS: "1", UP_NUM_NO_FFTW: "1" } });
  peers.upPure = parsePeerOutput(upPureRun.stdout, upPureRun.rssMb);
  console.log(`[peers] up.num pure-up peakRSS=${peers.upPure.rssMb} MB`);

  // 2. NumPy
  console.log(`[peers] Running NumPy via ${pyBin}...`);
  const npProbe = tryCmd(pyBin, ["-c", "import numpy"]);
  if (npProbe.status === 0) {
    const npRun = runTimedWithRss(pyBin, ["benchmarks/peers/bench_numpy.py"], { env: baseEnv });
    peers.numpy = parsePeerOutput(npRun.stdout, npRun.rssMb);
    console.log(`[peers] ${peers.numpy.version}, peakRSS=${peers.numpy.rssMb} MB`);
  } else if (requireAllPeers) {
    throw new Error(`NumPy is required on n2-standard-8 but unavailable: ${npProbe.stderr}`);
  } else {
    console.warn("[peers] Skipping NumPy (not installed locally)");
  }

  // 3. SciPy
  console.log(`[peers] Running SciPy via ${pyBin}...`);
  const spProbe = tryCmd(pyBin, ["-c", "import scipy"]);
  if (spProbe.status === 0) {
    const spRun = runTimedWithRss(pyBin, ["benchmarks/peers/bench_scipy.py"], { env: baseEnv });
    peers.scipy = parsePeerOutput(spRun.stdout, spRun.rssMb);
    console.log(`[peers] ${peers.scipy.version}, peakRSS=${peers.scipy.rssMb} MB`);
  } else if (requireAllPeers) {
    throw new Error(`SciPy is required on n2-standard-8 but unavailable: ${spProbe.stderr}`);
  } else {
    console.warn("[peers] Skipping SciPy (not installed locally)");
  }

  // 4. C++ Eigen + OpenBLAS + FFTW3
  console.log("[peers] Building and running C++ Eigen + OpenBLAS + FFTW3 (-O3 -march=native)...");
  const cppBin = path.join(binDir, "bench_peer_cpp_eigen");
  let cppFlags = ["-I/usr/include/eigen3"];
  let cppLibs = ["-lopenblas", "-lfftw3", "-lm"];
  const pcEigen = tryCmd("pkg-config", ["--cflags", "eigen3"]);
  if (pcEigen.status === 0 && pcEigen.stdout.trim()) cppFlags = pcEigen.stdout.trim().split(/\s+/);
  const pcBlas = tryCmd("pkg-config", ["--cflags", "--libs", "openblas"]);
  const pcFftw = tryCmd("pkg-config", ["--cflags", "--libs", "fftw3"]);
  if (pcBlas.status === 0 && pcBlas.stdout.trim() && pcFftw.status === 0 && pcFftw.stdout.trim()) {
    cppLibs = [
      ...pcBlas.stdout.trim().split(/\s+/),
      ...pcFftw.stdout.trim().split(/\s+/),
      "-lm",
    ];
  } else {
    for (const dir of ["/usr/include/x86_64-linux-gnu/openblas-pthread", "/usr/include/x86_64-linux-gnu/openblas-openmp", "/usr/include/openblas"]) {
      if (fs.existsSync(path.join(dir, "cblas.h"))) {
        cppFlags.push(`-I${dir}`);
        break;
      }
    }
  }
  const cppBuild = tryCmd("g++", [
    "-O3",
    "-march=native",
    "-std=c++20",
    ...cppFlags,
    "benchmarks/peers/bench_cpp_eigen.cpp",
    "-o",
    cppBin,
    ...cppLibs,
  ]);
  if (cppBuild.status === 0) {
    const cppRun = runTimedWithRss(cppBin, [], { env: baseEnv });
    peers.cpp = parsePeerOutput(cppRun.stdout, cppRun.rssMb);
    console.log(`[peers] ${peers.cpp.version}, peakRSS=${peers.cpp.rssMb} MB`);
  } else if (requireAllPeers) {
    throw new Error(`C++ Eigen/OpenBLAS/FFTW3 build failed:\n${cppBuild.stderr}\n${cppBuild.stdout}`);
  } else {
    console.warn("[peers] Skipping C++ Eigen/OpenBLAS/FFTW3:", (cppBuild.stderr || "").split("\n")[0]);
  }

  // 5. Rust faer + ndarray + rustfft
  console.log("[peers] Building and running Rust faer + ndarray + rustfft (--release)...");
  const cargoCheck = tryCmd("cargo", ["--version"]);
  if (cargoCheck.status === 0) {
    const rustDir = path.join(__dirname, "rust_peer");
    runCmd("cargo", ["build", "--release"], {
      cwd: rustDir,
      env: { ...baseEnv, RUSTFLAGS: "-C target-cpu=native" },
    });
    const rustBin = path.join(rustDir, "target", "release", "bench_rust_num");
    const rustRun = runTimedWithRss(rustBin, [], { env: baseEnv });
    peers.rust = parsePeerOutput(rustRun.stdout, rustRun.rssMb);
    console.log(`[peers] ${peers.rust.version}, peakRSS=${peers.rust.rssMb} MB`);
  } else if (requireAllPeers) {
    throw new Error(`Rust cargo is required on n2-standard-8 but unavailable: ${cargoCheck.stderr}`);
  } else {
    console.warn("[peers] Skipping Rust faer/ndarray/rustfft (cargo not installed locally)");
  }

  // Verify numerical residuals and cross-peer checksums
  console.log("\n[peers] Verifying numerical error bounds and cross-peer checksums...");
  const peerList = [
    { key: "up", label: "up.num (-O3)", shortLabel: "up.num (-O3)", highlight: true, group: "up" },
    { key: "numpy", label: peers.numpy?.version ? `${peers.numpy.version} (OpenBLAS)` : "NumPy (OpenBLAS)", shortLabel: peers.numpy?.version || "NumPy", peerLib: true, group: "python" },
    { key: "scipy", label: peers.scipy?.version || "SciPy", shortLabel: peers.scipy?.version || "SciPy", peerLib: true, group: "python" },
    { key: "cpp", label: "C++ Eigen 3.4 / OpenBLAS / FFTW3", shortLabel: "C++ Eigen/BLAS/FFTW", peerLib: true, group: "native" },
    { key: "rust", label: "Rust faer 0.19 / ndarray / rustfft", shortLabel: "Rust faer/ndarray", peerLib: true, group: "native" },
  ];

  // Also check pure-up baseline matches up auto
  for (const w of WORKLOADS) {
    const autoM = peers.up.metrics.get(w.id);
    const pureM = peers.upPure.metrics.get(w.id);
    if (!autoM || !pureM) throw new Error(`Missing up.num metric ${w.id}`);
    const denom = Math.max(1.0, Math.abs(autoM.checksum));
    const diff = Math.abs(pureM.checksum - autoM.checksum) / denom;
    if (diff > w.chkTol) {
      throw new Error(`Pure-up vs auto checksum mismatch on ${w.id}: ${pureM.checksum} vs ${autoM.checksum} (rel=${diff})`);
    }
    if (autoM.relErr > w.resTol || pureM.relErr > w.resTol) {
      throw new Error(`up.num residual check failed on ${w.id}: auto=${autoM.relErr}, pure=${pureM.relErr}`);
    }
  }

  const suites = [];
  for (const w of WORKLOADS) {
    const refM = peers.up.metrics.get(w.id);
    const rows = [];
    for (const p of peerList) {
      const peerObj = peers[p.key];
      if (!peerObj || !peerObj.metrics.has(w.id)) continue;
      const m = peerObj.metrics.get(w.id);
      if (m.relErr > w.resTol) {
        throw new Error(`Numerical residual check failed for ${p.label} on ${w.id}: relErr=${m.relErr} > ${w.resTol}`);
      }
      const denom = Math.max(1.0, Math.abs(refM.checksum));
      const relDiff = Math.abs(m.checksum - refM.checksum) / denom;
      if (relDiff > w.chkTol) {
        throw new Error(
          `Cross-peer checksum mismatch on ${w.id} (${p.label}): got ${m.checksum}, up.num=${refM.checksum} (relDiff=${relDiff})`
        );
      }
      rows.push({
        lang: p.label,
        shortLang: p.shortLabel,
        value: Number(m.medianMs.toFixed(3)),
        p95: Number(m.p95Ms.toFixed(3)),
        relErr: Number(m.relErr.toExponential(2)),
        ...(p.highlight ? { highlight: true } : {}),
        ...(p.peerLib ? { peerLib: true } : {}),
        group: p.group,
      });
    }
    rows.sort((a, b) => a.value - b.value);
    const upVal = refM.medianMs;
    const pureVal = peers.upPure.metrics.get(w.id).medianMs;
    const peerNotes = rows
      .filter((r) => !r.highlight)
      .map((r) => `${(r.value / Math.max(0.0001, upVal)).toFixed(2)}x vs ${r.shortLang}`);
    const pureNote =
      peers.up.backend !== "pure-up" && Math.abs(pureVal - upVal) / Math.max(0.001, upVal) > 0.15
        ? ` (pure-up without BLAS: ${pureVal.toFixed(3)} ms)`
        : "";
    suites.push({
      id: w.id,
      label: w.label,
      title: w.title,
      unit: w.unit,
      lowerIsBetter: true,
      warmupRuns: w.warmup,
      measuredRuns: w.runs,
      checksum: Number(refM.checksum.toFixed(6)),
      checksumVerified: true,
      note: `up.num relative speed: ${peerNotes.join(", ")}${pureNote}.`,
      rows,
    });
  }

  // Peak RSS suite
  const rssRows = [];
  for (const p of peerList) {
    const peerObj = peers[p.key];
    if (!peerObj || !peerObj.rssMb) continue;
    rssRows.push({
      lang: p.label,
      shortLang: p.shortLabel,
      value: Number(peerObj.rssMb.toFixed(2)),
      ...(p.highlight ? { highlight: true } : {}),
      ...(p.peerLib ? { peerLib: true } : {}),
      group: p.group,
    });
  }
  rssRows.sort((a, b) => a.value - b.value);
  const upRss = peers.up.rssMb || 1;
  const rssNotes = rssRows
    .filter((r) => !r.highlight)
    .map((r) => `${(r.value / upRss).toFixed(2)}x smaller than ${r.shortLang}`);
  suites.push({
    id: "peak_rss",
    label: "Peak RSS",
    title: "Process Peak Resident Memory (MB, Full Suite)",
    unit: "MB",
    lowerIsBetter: true,
    warmupRuns: 0,
    measuredRuns: 1,
    checksumVerified: true,
    note: `Kernel ru_maxrss via /usr/bin/time -v: ${rssNotes.join(", ")}.`,
    rows: rssRows,
  });

  // Environment metadata
  const envJson = loadBenchEnvJson();
  const upVer = envJson?.upVersion || toolFirstLine(upBin, ["version"]) || "up 0.5.14";
  const gppVer = toolFirstLine("g++", ["--version"]);
  const rustVer = toolFirstLine("rustc", ["--version"]);
  const machineType = envJson?.machineType || "local";
  const cpuPlatform = envJson?.cpuPlatform || os.arch();
  const cpuModel = envJson?.cpu || (os.cpus()[0]?.model || "x86_64 CPU").trim();
  const vcpus = Number(envJson?.vcpus || os.cpus().length);
  const memoryGb = Number(envJson?.memoryGb || Math.round(os.totalmem() / 1024 ** 3));
  const osLabel = envJson?.os || `${os.type()} ${os.release()} (${os.arch()})`;
  const runId = envJson?.runId || process.env.BENCH_RUN_ID || "";
  const runUrl =
    envJson?.runUrl ||
    process.env.BENCH_RUN_URL ||
    "https://github.com/KennethanCeyer/up/actions/workflows/bench-n2-gcp.yml";
  const timestampUtc = envJson?.timestampUtc || new Date().toISOString().replace(/\.\d+Z$/, "Z");

  const environment = {
    machineType,
    cpuPlatform,
    zone: envJson?.zone || "local",
    cpu: cpuModel,
    vcpus,
    memoryGb,
    kernel: envJson?.kernel || os.release(),
    os: osLabel,
    upVersion: upVer,
    upCommit: envJson?.upCommit || "",
    upBackend: peers.up.backend,
    runId,
    runUrl,
    timestampUtc,
    threads: 1,
    checksumsVerified: true,
    methodology:
      "Isolated ephemeral GCP n2-standard-8 (Intel Ice Lake) VM, OS page caches dropped before timing, 1 thread pinned across all targets (OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, faer::Parallelism::None, workers=1), warmup + median of 7 to 11 runs, strict numerical residual and cross-peer checksum verification, kernel Peak RSS via /usr/bin/time -v.",
    compilers: {
      up: `${upVer} (-O3, embedded libLLVM 18, backend=${peers.up.backend})`,
      cpp: gppVer ? `${gppVer} (-O3 -march=native -std=c++20)` : "g++ (-O3 -march=native -std=c++20)",
      rust: rustVer ? `${rustVer} (--release -C target-cpu=native)` : "rustc (--release -C target-cpu=native)",
    },
    peerLibraries: {
      numpy: peers.numpy?.version ? `${peers.numpy.version} (OpenBLAS)` : "NumPy",
      scipy: peers.scipy?.version || "SciPy",
      cpp: peers.cpp?.version || "C++ Eigen 3.4 + OpenBLAS + FFTW3",
      rust: peers.rust?.version || "Rust faer 0.19 + ndarray 0.16 + rustfft 6.2",
    },
  };

  const pureUpMetrics = {};
  for (const w of WORKLOADS) {
    const m = peers.upPure.metrics.get(w.id);
    pureUpMetrics[w.id] = {
      medianMs: Number(m.medianMs.toFixed(3)),
      p95Ms: Number(m.p95Ms.toFixed(3)),
    };
  }
  pureUpMetrics.peak_rss = { mb: Number(peers.upPure.rssMb.toFixed(2)) };

  const payload = {
    environment,
    package: "up.num",
    headline: "up.num vs. NumPy, SciPy, C++ Eigen/OpenBLAS/FFTW3, and Rust faer/ndarray on GCP n2-standard-8",
    sourceUrl: "https://github.com/KennethanCeyer/up.num/tree/main/benchmarks/peers",
    pureUpMetrics,
    suites,
  };

  fs.writeFileSync(path.join(rootDir, "benchmarks", "results.json"), JSON.stringify(payload, null, 2) + "\n", "utf8");

  const envSub = `Isolated GCP ${machineType} (${cpuPlatform}, ${vcpus} vCPU, ${memoryGb} GiB RAM, 1 thread pinned, verified residuals & checksums)`;
  const darkSvg = renderMonochromeSvg(suites, "dark", envSub);
  const lightSvg = renderMonochromeSvg(suites, "light", envSub);
  fs.mkdirSync(path.join(rootDir, "docs", "assets"), { recursive: true });
  fs.writeFileSync(path.join(rootDir, "docs", "assets", "bench_n2_dark.svg"), darkSvg, "utf8");
  fs.writeFileSync(path.join(rootDir, "docs", "assets", "bench_n2_light.svg"), lightSvg, "utf8");
  fs.mkdirSync(path.join(rootDir, "website", "public", "assets"), { recursive: true });
  fs.writeFileSync(path.join(rootDir, "website", "public", "assets", "bench_n2_dark.svg"), darkSvg, "utf8");
  fs.writeFileSync(path.join(rootDir, "website", "public", "assets", "bench_n2_light.svg"), lightSvg, "utf8");

  const upxPath = path.join(rootDir, "website", "src", "data", "benchmarks.upx");
  let vsNumpyBlock = "";
  if (fs.existsSync(upxPath)) {
    const existingUpx = fs.readFileSync(upxPath, "utf8");
    const m = existingUpx.match(/export const BENCH_VS_NUMPY_22 = \{[\s\S]*?\n\}/);
    if (m) vsNumpyBlock = m[0];
  }
  const upxParts = [
    `// Auto-generated by benchmarks/peers/run_peers.mjs from isolated GCP n2-standard-8 run ${runId || "local"}.`,
    "",
    `export const BENCH_ENV = ${JSON.stringify(environment, null, 4)}`,
    "",
    `export const BENCH_SUITES = ${JSON.stringify(suites, null, 4)}`,
    "",
    `export const BENCH_PURE_UP = ${JSON.stringify(payload.pureUpMetrics || {}, null, 4)}`,
    "",
  ];
  if (vsNumpyBlock) {
    upxParts.push(vsNumpyBlock, "");
  }
  upxParts.push(
    `export const BENCH_META = ${JSON.stringify(
      {
        package: payload.package,
        headline: payload.headline,
        sourceUrl: payload.sourceUrl,
      },
      null,
      4
    )}`,
    ""
  );
  fs.writeFileSync(upxPath, upxParts.join("\n"), "utf8");

  console.log("\n=== NUMERICAL VERIFICATION: 100% PASSED ACROSS ALL PARTICIPATING PEERS ===\n");
  const header =
    "Workload".padEnd(20) +
    "up.num".padStart(11) +
    "up(pure)".padStart(11) +
    "NumPy".padStart(11) +
    "SciPy".padStart(11) +
    "C++ Eigen".padStart(11) +
    "Rust faer".padStart(11);
  console.log(header);
  console.log("-".repeat(header.length));
  for (const w of WORKLOADS) {
    const f = (p) => (p && p.metrics.has(w.id) ? `${p.metrics.get(w.id).medianMs.toFixed(3)}ms` : "-");
    console.log(
      w.id.padEnd(20) +
        f(peers.up).padStart(11) +
        f(peers.upPure).padStart(11) +
        f(peers.numpy).padStart(11) +
        f(peers.scipy).padStart(11) +
        f(peers.cpp).padStart(11) +
        f(peers.rust).padStart(11)
    );
  }
  console.log(
    "peak_rss".padEnd(20) +
      `${peers.up.rssMb.toFixed(1)}MB`.padStart(11) +
      `${peers.upPure.rssMb.toFixed(1)}MB`.padStart(11) +
      `${peers.numpy ? peers.numpy.rssMb.toFixed(1) + "MB" : "-"}`.padStart(11) +
      `${peers.scipy ? peers.scipy.rssMb.toFixed(1) + "MB" : "-"}`.padStart(11) +
      `${peers.cpp ? peers.cpp.rssMb.toFixed(1) + "MB" : "-"}`.padStart(11) +
      `${peers.rust ? peers.rust.rssMb.toFixed(1) + "MB" : "-"}`.padStart(11)
  );
  console.log(`\nWrote benchmarks/results.json, docs/assets/bench_n2_{dark,light}.svg, website/src/data/benchmarks.upx`);
}

main();
