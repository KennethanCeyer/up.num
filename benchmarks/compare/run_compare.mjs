#!/usr/bin/env node
// Cross-language benchmark runner for up.num vs C++20, Rust, Go, and Java 21.
// Compiles every target with production optimizations, verifies deterministic
// numerical checksums across all 5 languages, and writes benchmarks/results.json.

import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");
const binDir = path.join(repoRoot, "benchmarks", ".bin");
fs.mkdirSync(binDir, { recursive: true });

const home = os.homedir();
const envPath = [
  path.join(home, ".local", "bin"),
  path.join(home, ".cargo", "bin"),
  path.join(home, ".local", "bench-tools", "go", "bin"),
  path.join(home, ".local", "bench-tools", "jdk", "bin"),
  process.env.PATH || "",
].join(":");

const runEnv = { ...process.env, PATH: envPath, UP_BACKEND: "embedded" };

function runCmd(cmd, args, opts = {}) {
  const res = spawnSync(cmd, args, {
    cwd: opts.cwd || repoRoot,
    env: runEnv,
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  if (res.status !== 0) {
    throw new Error(
      `Command failed: ${cmd} ${args.join(" ")}\nSTDOUT:\n${res.stdout}\nSTDERR:\n${res.stderr}`
    );
  }
  return res.stdout;
}

function toolVersion(cmd, args) {
  try {
    const res = spawnSync(cmd, args, { env: runEnv, encoding: "utf8" });
    const text = (res.stdout || res.stderr || "").trim();
    return text.split("\n")[0] || "unknown";
  } catch {
    return "unknown";
  }
}

function parseSamples(stdout) {
  const map = new Map();
  let rssMb = null;
  for (const line of stdout.split("\n")) {
    const t = line.trim();
    if (t.startsWith("SAMPLE ")) {
      const parts = t.split(/\s+/);
      const id = parts[1];
      const dtUs = Number(parts[2]);
      const chk = Number(parts[3]);
      if (!map.has(id)) map.set(id, { samplesUs: [], checksum: chk });
      map.get(id).samplesUs.push(dtUs);
      map.get(id).checksum = chk;
    } else if (t.startsWith("RSS_MB ")) {
      rssMb = Number(t.split(/\s+/)[1]);
    }
  }
  return { map, rssMb };
}

function statsMs(samplesUs) {
  const sorted = [...samplesUs].sort((a, b) => a - b);
  const n = sorted.length;
  const medianUs = n % 2 === 1 ? sorted[(n - 1) >> 1] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const p95Idx = Math.min(n - 1, Math.floor(0.95 * (n - 1)));
  const p95Us = sorted[p95Idx];
  return {
    medianMs: Number((medianUs / 1000).toFixed(3)),
    p95Ms: Number((p95Us / 1000).toFixed(3)),
    minMs: Number((sorted[0] / 1000).toFixed(3)),
    samples: n,
  };
}

const WORKLOADS = [
  {
    id: "gemm_256",
    group: "gemm",
    label: "Dense GEMM 256x256",
    size: "256x256",
    unit: "GFLOP/s",
    ops: 2 * 256 * 256 * 256,
    scale: 1e9,
  },
  {
    id: "gemm_512",
    group: "gemm",
    label: "Dense GEMM 512x512",
    size: "512x512",
    unit: "GFLOP/s",
    ops: 2 * 512 * 512 * 512,
    scale: 1e9,
  },
  {
    id: "lu_solve_256",
    group: "linalg",
    label: "LU Linear Solve 256x256",
    size: "256x256",
    unit: "GFLOP/s",
    ops: (2 / 3) * 256 * 256 * 256,
    scale: 1e9,
  },
  {
    id: "fft_1d_16384",
    group: "fft",
    label: "1D Cooley-Tukey FFT 16384",
    size: "16384 pts",
    unit: "Mpts/s",
    ops: 16384,
    scale: 1e6,
  },
  {
    id: "fft_1d_65536",
    group: "fft",
    label: "1D Cooley-Tukey FFT 65536",
    size: "65536 pts",
    unit: "Mpts/s",
    ops: 65536,
    scale: 1e6,
  },
  {
    id: "sparse_cg_4096",
    group: "sparse",
    label: "CSR Sparse CG 4096",
    size: "4096x4096 (12286 nnz)",
    unit: "Melem/s",
    ops: 4096,
    scale: 1e6,
  },
  {
    id: "bcast_reduce_500k",
    group: "broadcast",
    label: "Broadcast Add + Sum 500k",
    size: "500x1000 + 1x1000",
    unit: "Melem/s",
    ops: 500000,
    scale: 1e6,
  },
];

const GROUPS = [
  {
    id: "gemm",
    label: "Dense GEMM",
    description: "Cache-tiled float64 matrix multiplication at 256x256 and 512x512.",
  },
  {
    id: "linalg",
    label: "LU Linear Solve",
    description: "Partial-pivoting LU factorization and triangular solve on 256x256 systems.",
  },
  {
    id: "fft",
    label: "Cooley-Tukey FFT",
    description: "Radix-2 1D forward FFT on 16384 and 65536 float64 samples.",
  },
  {
    id: "sparse",
    label: "CSR Sparse CG",
    description: "Conjugate Gradient solver on 4096x4096 symmetric positive definite CSR matrices.",
  },
  {
    id: "broadcast",
    label: "Broadcast Reduction",
    description: "500x1000 matrix plus 1x1000 row bias broadcast followed by full sum reduction.",
  },
];

console.log("[bench] Compiling all 5 language targets...");
const upBin = path.join(binDir, "bench_up");
const cppBin = path.join(binDir, "bench_cpp");
const rustBin = path.join(binDir, "bench_rust");
const goBin = path.join(binDir, "bench_go");
const javaDir = path.join(binDir, "java");
fs.mkdirSync(javaDir, { recursive: true });

const tmpUpSrc = path.join(repoRoot, "benchmarks", ".bench_up_tmp.up");
fs.copyFileSync(path.join(repoRoot, "benchmarks", "compare", "bench_up.up"), tmpUpSrc);
try {
  runCmd("up", ["build", "-O3", "--no-cache", "-o", upBin, tmpUpSrc]);
} finally {
  fs.rmSync(tmpUpSrc, { force: true });
}
runCmd("c++", ["-O3", "-march=native", "-std=c++20", "-o", cppBin, "benchmarks/compare/bench_cpp.cpp", "-lm"]);
runCmd("rustc", ["-C", "opt-level=3", "-C", "target-cpu=native", "-o", rustBin, "benchmarks/compare/bench_rust.rs"]);
runCmd("go", ["build", "-o", goBin, "benchmarks/compare/bench_go.go"]);
runCmd("javac", ["-d", javaDir, "benchmarks/compare/BenchJava.java"]);

console.log("[bench] Executing targets...");
const outputs = {
  up: parseSamples(runCmd(upBin, [])),
  cpp: parseSamples(runCmd(cppBin, [])),
  rust: parseSamples(runCmd(rustBin, [])),
  go: parseSamples(runCmd(goBin, [])),
  java: parseSamples(runCmd("java", ["-cp", javaDir, "BenchJava"])),
};

console.log("[bench] Verifying deterministic checksums across all 5 languages...");
const results = [];
for (const w of WORKLOADS) {
  const refChk = outputs.cpp.map.get(w.id).checksum;
  for (const lang of ["up", "cpp", "rust", "go", "java"]) {
    const entry = outputs[lang].map.get(w.id);
    if (!entry) throw new Error(`Missing workload ${w.id} for ${lang}`);
    const denom = Math.max(1.0, Math.abs(refChk));
    const relErr = Math.abs(entry.checksum - refChk) / denom;
    if (relErr > 1e-4) {
      throw new Error(
        `Checksum mismatch for ${w.id} (${lang}): got ${entry.checksum}, expected ${refChk} (relErr=${relErr})`
      );
    }
  }

  const langStats = {};
  for (const lang of ["up", "cpp", "rust", "go", "java"]) {
    const st = statsMs(outputs[lang].map.get(w.id).samplesUs);
    const throughput = st.medianMs > 0 ? Number(((w.ops / (st.medianMs / 1000)) / w.scale).toFixed(3)) : 0;
    langStats[lang] = { ...st, throughput };
  }

  const upMs = Math.max(0.001, langStats.up.medianMs);
  const row = {
    id: w.id,
    group: w.group,
    label: w.label,
    size: w.size,
    unit: w.unit,
    checksum: Number(refChk.toFixed(6)),
    upMs: langStats.up.medianMs,
    upP95Ms: langStats.up.p95Ms,
    cppMs: langStats.cpp.medianMs,
    cppP95Ms: langStats.cpp.p95Ms,
    rustMs: langStats.rust.medianMs,
    rustP95Ms: langStats.rust.p95Ms,
    goMs: langStats.go.medianMs,
    goP95Ms: langStats.go.p95Ms,
    javaMs: langStats.java.medianMs,
    javaP95Ms: langStats.java.p95Ms,
    upThroughput: langStats.up.throughput,
    cppThroughput: langStats.cpp.throughput,
    rustThroughput: langStats.rust.throughput,
    goThroughput: langStats.go.throughput,
    javaThroughput: langStats.java.throughput,
    speedupVsCpp: Number((langStats.cpp.medianMs / upMs).toFixed(2)),
    speedupVsRust: Number((langStats.rust.medianMs / upMs).toFixed(2)),
    speedupVsGo: Number((langStats.go.medianMs / upMs).toFixed(2)),
    speedupVsJava: Number((langStats.java.medianMs / upMs).toFixed(2)),
  };
  results.push(row);
}

const cpus = os.cpus();
const payload = {
  environment: {
    recordedAt: new Date().toISOString(),
    os: `${os.type()} ${os.release()} (${os.arch()})`,
    cpu: cpus[0]?.model || "unknown",
    logicalCores: cpus.length,
    memoryGb: Number((os.totalmem() / (1024 ** 3)).toFixed(1)),
    rssMb: outputs.up.rssMb || 0,
    compilers: {
      up: `${toolVersion("up", ["version"])} (-O3, LLVM 18 embedded)`,
      cpp: `${toolVersion("c++", ["--version"])} (-O3 -march=native -std=c++20)`,
      rust: `${toolVersion("rustc", ["--version"])} (-C opt-level=3 -C target-cpu=native)`,
      go: `${toolVersion("go", ["version"])} (go build)`,
      java: `${toolVersion("java", ["-version"])} (HotSpot C2 JIT warmed)`,
    },
  },
  groups: GROUPS,
  results,
};

const outPath = path.join(repoRoot, "benchmarks", "results.json");
fs.writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf8");

const upxPath = path.join(repoRoot, "website", "src", "data", "benchmarks.upx");
const upxContent = [
  "// AUTO-GENERATED by benchmarks/compare/run_compare.mjs from real measured runs. Do not fabricate numbers.",
  "",
  `export const BENCHMARK_DATA = ${JSON.stringify(payload, null, 4)}`,
  "",
].join("\n");
fs.mkdirSync(path.dirname(upxPath), { recursive: true });
fs.writeFileSync(upxPath, upxContent, "utf8");

console.log("\nChecksum verification: 100% PASSED across all 5 languages.\n");
console.log(
  "Workload".padEnd(28) +
    "up.num".padStart(10) +
    "C++20".padStart(10) +
    "Rust".padStart(10) +
    "Go".padStart(10) +
    "Java 21".padStart(10) +
    "  vs C++  vs Rust  vs Go  vs Java"
);
console.log("-".repeat(108));
for (const r of results) {
  console.log(
    r.label.padEnd(28) +
      `${r.upMs.toFixed(3)}ms`.padStart(10) +
      `${r.cppMs.toFixed(3)}ms`.padStart(10) +
      `${r.rustMs.toFixed(3)}ms`.padStart(10) +
      `${r.goMs.toFixed(3)}ms`.padStart(10) +
      `${r.javaMs.toFixed(3)}ms`.padStart(10) +
      `${r.speedupVsCpp.toFixed(2)}x`.padStart(8) +
      `${r.speedupVsRust.toFixed(2)}x`.padStart(9) +
      `${r.speedupVsGo.toFixed(2)}x`.padStart(7) +
      `${r.speedupVsJava.toFixed(2)}x`.padStart(9)
  );
}
console.log(`\nSaved: ${outPath}`);
