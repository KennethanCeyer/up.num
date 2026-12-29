#!/usr/bin/env node
/**
 * Reproducible benchmark runner for up.num.
 * Compiles benchmarks/bench_num.up with `up build -O3` and benchmarks/bench_c.c
 * with `cc -O3 -lm`, executes both on the current host, captures CPU/OS metadata,
 * and writes:
 *   - benchmarks/results.json
 *   - website/src/data/benchmarks.upx
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const benchDir = path.join(repoRoot, "benchmarks");
const binDir = path.join(benchDir, ".bin");
const resultsJsonPath = path.join(benchDir, "results.json");
const resultsUpxPath = path.join(repoRoot, "website", "src", "data", "benchmarks.upx");

const WORKLOADS = [
  { id: "gemm_128", group: "gemm", label: "GEMM 128x128", size: "128x128", flops: 2 * 128 * 128 * 128, unit: "GFLOP/s" },
  { id: "gemm_256", group: "gemm", label: "GEMM 256x256", size: "256x256", flops: 2 * 256 * 256 * 256, unit: "GFLOP/s" },
  { id: "gemm_512", group: "gemm", label: "GEMM 512x512", size: "512x512", flops: 2 * 512 * 512 * 512, unit: "GFLOP/s" },
  { id: "lu_solve_128", group: "linalg", label: "LU Solve 128x128", size: "128x128", flops: (2 / 3) * 128 * 128 * 128, unit: "GFLOP/s" },
  { id: "lu_solve_256", group: "linalg", label: "LU Solve 256x256", size: "256x256", flops: (2 / 3) * 256 * 256 * 256, unit: "GFLOP/s" },
  { id: "svd_64", group: "linalg", label: "Thin SVD 64x64", size: "64x64", flops: 4 * 64 * 64 * 64, unit: "GFLOP/s" },
  { id: "fft_1d_4096", group: "fft", label: "1D FFT 4096", size: "4096 pts", flops: 5 * 4096 * 12, unit: "Mpts/s", elems: 4096 },
  { id: "fft_1d_16384", group: "fft", label: "1D FFT 16384", size: "16384 pts", flops: 5 * 16384 * 14, unit: "Mpts/s", elems: 16384 },
  { id: "fft_1d_65536", group: "fft", label: "1D FFT 65536", size: "65536 pts", flops: 5 * 65536 * 16, unit: "Mpts/s", elems: 65536 },
  { id: "fft_2d_64x64", group: "fft", label: "2D FFT 64x64", size: "64x64", flops: 5 * 4096 * 12, unit: "Mpts/s", elems: 4096 },
  { id: "sparse_cg_1024", group: "sparse", label: "CSR CG 1024", size: "1024x1024 (3070 nnz)", flops: 0, unit: "Melem/s", elems: 1024 },
  { id: "sparse_cg_4096", group: "sparse", label: "CSR CG 4096", size: "4096x4096 (12286 nnz)", flops: 0, unit: "Melem/s", elems: 4096 },
  { id: "bcast_reduce_100k", group: "broadcast", label: "Broadcast + Sum 100k", size: "200x500 + 1x500", flops: 0, unit: "Melem/s", elems: 100000 },
  { id: "bcast_reduce_500k", group: "broadcast", label: "Broadcast + Sum 500k", size: "500x1000 + 1x1000", flops: 0, unit: "Melem/s", elems: 500000 }
];

function findUpBin() {
  const candidates = [
    process.env.UP_BIN,
    path.join(os.homedir(), ".local/bin/up"),
    "/usr/local/bin/up"
  ].filter(Boolean);
  for (const c of candidates) {
    try {
      fs.accessSync(c, fs.constants.X_OK);
      const v = execFileSync(c, ["--version"], { encoding: "utf8" }).trim();
      return { bin: c, version: v };
    } catch {}
  }
  throw new Error("Could not locate an executable `up` compiler. Set UP_BIN or install up.");
}

function findCC() {
  const candidates = [
    process.env.CC,
    path.join(os.homedir(), ".local/bin/cc"),
    "/usr/bin/cc",
    "/usr/bin/gcc",
    "/usr/bin/clang"
  ].filter(Boolean);
  for (const c of candidates) {
    try {
      fs.accessSync(c, fs.constants.X_OK);
      return c;
    } catch {}
  }
  throw new Error("Could not locate a C compiler for the C -O3 baseline.");
}

function parseBenchOutput(stdout) {
  const map = new Map();
  let rssMb = null;
  for (const line of stdout.split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === "BENCH" && parts.length >= 6) {
      const id = parts[1];
      const warmup = Number(parts[2]);
      const iters = Number(parts[3]);
      const elapsedUs = Number(parts[4]);
      const perIterMs = elapsedUs / 1000.0 / iters;
      map.set(id, { warmup, iters, elapsedUs, perIterMs });
    } else if (parts[0] === "RSS_MB" && parts.length >= 2) {
      rssMb = Number(parts[1]);
    }
  }
  return { map, rssMb };
}

function round(val, digits = 3) {
  const p = 10 ** digits;
  return Math.round(val * p) / p;
}

function main() {
  fs.mkdirSync(binDir, { recursive: true });
  const { bin: upBin, version: upVersion } = findUpBin();
  const ccBin = findCC();
  const upOut = path.join(binDir, "bench_num");
  const cOut = path.join(binDir, "bench_c");

  console.log(`[bench] compiling bench_num.up with ${upBin} (${upVersion}) -O3`);
  execFileSync(upBin, ["build", "-O3", "--no-cache", "-o", upOut, "benchmarks/bench_num.up"], {
    cwd: repoRoot,
    env: { ...process.env, UP_BACKEND: "embedded" },
    stdio: "inherit"
  });

  console.log(`[bench] compiling bench_c.c with ${ccBin} -O3 -lm`);
  execFileSync(ccBin, ["-O3", "-o", cOut, "benchmarks/bench_c.c", "-lm"], {
    cwd: repoRoot,
    stdio: "inherit"
  });

  console.log("[bench] running up.num (-O3) benchmark suite...");
  const upStdout = execFileSync(upOut, [], { cwd: repoRoot, encoding: "utf8" });
  const upParsed = parseBenchOutput(upStdout);

  console.log("[bench] running C (-O3) reference baseline...");
  const cStdout = execFileSync(cOut, [], { cwd: repoRoot, encoding: "utf8" });
  const cParsed = parseBenchOutput(cStdout);

  const cpus = os.cpus();
  const cpuModel = cpus[0]?.model?.trim() || "Unknown CPU";
  const envMeta = {
    recordedAt: new Date().toISOString(),
    os: `${os.type()} ${os.release()} (${os.arch()})`,
    cpu: cpuModel,
    logicalCores: cpus.length,
    memoryGb: round(os.totalmem() / (1024 ** 3), 1),
    upCompiler: `${upVersion} (LLVM 18 embedded, -O3)`,
    baselineCompiler: `C (-O3 -lm, ${path.basename(ccBin)})`,
    rssMb: upParsed.rssMb
  };

  const rows = WORKLOADS.map((w) => {
    const u = upParsed.map.get(w.id);
    const c = cParsed.map.get(w.id);
    if (!u || !c) {
      throw new Error(`Missing benchmark measurement for ${w.id}`);
    }
    const upMs = round(u.perIterMs, 3);
    const cMs = round(c.perIterMs, 3);
    let upThroughput = 0;
    let cThroughput = 0;
    if (w.unit === "GFLOP/s") {
      upThroughput = round(w.flops / (u.perIterMs * 1e6), 3);
      cThroughput = round(w.flops / (c.perIterMs * 1e6), 3);
    } else {
      upThroughput = round(w.elems / (u.perIterMs * 1e3), 3);
      cThroughput = round(w.elems / (c.perIterMs * 1e3), 3);
    }
    const relativeToC = round(c.perIterMs / u.perIterMs, 2);
    return {
      id: w.id,
      group: w.group,
      label: w.label,
      size: w.size,
      warmup: u.warmup,
      iterations: u.iters,
      upMs,
      cMs,
      unit: w.unit,
      upThroughput,
      cThroughput,
      relativeToC
    };
  });

  const payload = {
    environment: envMeta,
    groups: [
      { id: "gemm", label: "Dense GEMM", description: "32x32 cache-blocked i-p-j float64 matrix multiplication." },
      { id: "linalg", label: "LU and SVD", description: "Partial-pivoting LU linear solves and cyclic Jacobi thin SVD." },
      { id: "fft", label: "Cooley-Tukey FFT", description: "Radix-2 1D FFT from 4096 to 65536 points and 2D 64x64 FFT." },
      { id: "sparse", label: "CSR Sparse CG", description: "Conjugate Gradient solver on symmetric positive definite tridiagonal CSR matrices." },
      { id: "broadcast", label: "Broadcast Reductions", description: "2D matrix plus row-bias broadcasting followed by full sum reduction." }
    ],
    results: rows
  };

  fs.writeFileSync(resultsJsonPath, JSON.stringify(payload, null, 2) + "\n", "utf8");
  const upxContent = [
    "// AUTO-GENERATED by benchmarks/run.mjs from real measured runs. Do not fabricate numbers.",
    "",
    `export const BENCHMARK_DATA = ${JSON.stringify(payload, null, 4)}`,
    ""
  ].join("\n");
  fs.mkdirSync(path.dirname(resultsUpxPath), { recursive: true });
  fs.writeFileSync(resultsUpxPath, upxContent, "utf8");

  console.log(`[bench] wrote ${resultsJsonPath} and ${resultsUpxPath}`);
  for (const r of rows) {
    console.log(
      `  ${r.label.padEnd(22)} up=${String(r.upMs).padStart(8)} ms  C=${String(r.cMs).padStart(8)} ms  (${r.upThroughput} ${r.unit})`
    );
  }
}

main();
