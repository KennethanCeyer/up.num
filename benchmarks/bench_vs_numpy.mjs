#!/usr/bin/env node
/**
 * Reproducible head-to-head benchmark comparing up.num (-O3, pure-up and optional native BLAS)
 * directly against NumPy on the current machine across 22 numerical kernels.
 *
 * Usage:
 *   node benchmarks/bench_vs_numpy.mjs
 *   OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/pylib UP_NUM_BLAS_LIB=/path/to/libopenblas.so node benchmarks/bench_vs_numpy.mjs
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const binDir = path.join(repoRoot, "benchmarks", ".bin");
fs.mkdirSync(binDir, { recursive: true });
const upBinOut = path.join(binDir, "bench_vs_numpy");

const upBin = process.env.UP_BIN || "up";
execFileSync(upBin, ["build", "-O3", "--fp-contract", "--no-cache", "-o", upBinOut, "benchmarks/bench_vs_numpy.up"], {
  cwd: repoRoot,
  env: { ...process.env, UP_BACKEND: "embedded" },
  stdio: "inherit"
});

function parseMetrics(stdout) {
  const map = new Map();
  let backend = "pure-up";
  for (const line of stdout.split(/\r?\n/)) {
    const p = line.trim().split(/\s+/);
    if (p[0] === "BACKEND" && p.length >= 2) backend = p[1];
    else if (p[0] === "METRIC" && p.length >= 3) map.set(p[1], Number(p[2]));
  }
  return { backend, map };
}

const pureOut = execFileSync(upBinOut, [], {
  cwd: repoRoot,
  env: { ...process.env, UP_NUM_NO_BLAS: "1" },
  encoding: "utf8"
});
const pure = parseMetrics(pureOut);

const autoOut = execFileSync(upBinOut, [], {
  cwd: repoRoot,
  env: { ...process.env },
  encoding: "utf8"
});
const auto = parseMetrics(autoOut);

const pyScript = `
import statistics, time, numpy as np
print("NUMPY_VERSION", np.__version__)
def bench(fn, w=3, it=9):
    for _ in range(w): fn()
    ts = []
    for _ in range(it):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter()-t0)*1000.0)
    return statistics.median(ts)
rng = np.random.default_rng(42)
a128=rng.standard_normal((128,128)); b128=rng.standard_normal((128,128))
a256=rng.standard_normal((256,256)); b256=rng.standard_normal((256,256))
a512=rng.standard_normal((512,512)); b512=rng.standard_normal((512,512))
lu256=a256+np.eye(256)*20.0; rhs256=rng.standard_normal(256)
spd256=a256.T@a256+np.eye(256)*10.0; qr128=rng.standard_normal((128,128))
svd64=rng.standard_normal((64,64)); sym64=svd64+svd64.T
sig16k=rng.standard_normal(16384); sig65k=rng.standard_normal(65536)
img64=rng.standard_normal((64,64)); img256=rng.standard_normal((256,256))
v1m_a=rng.standard_normal(1000000); v1m_b=rng.standard_normal(1000000)
m500k=rng.standard_normal((500,1000)); bias500k=rng.standard_normal((1,1000))
s100k=rng.standard_normal(100000); mat1024=rng.standard_normal((1024,1024)); vec1024=rng.standard_normal(1024)
for name, fn, w, it in [
    ("gemm_128", lambda: a128@b128, 3, 11),
    ("gemm_256", lambda: a256@b256, 3, 9),
    ("gemm_512", lambda: a512@b512, 2, 5),
    ("lu_solve_256", lambda: np.linalg.solve(lu256, rhs256), 3, 9),
    ("inv_256", lambda: np.linalg.inv(lu256), 2, 7),
    ("det_256", lambda: np.linalg.det(lu256), 3, 9),
    ("cholesky_256", lambda: np.linalg.cholesky(spd256), 3, 9),
    ("qr_128", lambda: np.linalg.qr(qr128), 3, 9),
    ("svd_64", lambda: np.linalg.svd(svd64, full_matrices=False), 2, 7),
    ("eigh_64", lambda: np.linalg.eigh(sym64), 2, 7),
    ("matvec_1024", lambda: mat1024@vec1024, 3, 11),
    ("dot_1m", lambda: float(np.dot(v1m_a, v1m_b)), 3, 11),
    ("sum_1m", lambda: float(np.sum(v1m_a)), 3, 11),
    ("bcast_add_sum_500k", lambda: float(np.sum(m500k+bias500k)), 3, 11),
    ("chain_5op_1m", lambda: float(np.sum(np.maximum(np.clip((v1m_a-0.1)*1.25+v1m_b,-2.0,2.0),0.0))), 3, 9),
    ("fft_16k", lambda: np.fft.fft(sig16k), 3, 11),
    ("fft_65k", lambda: np.fft.fft(sig65k), 2, 9),
    ("rfft_65k", lambda: np.fft.rfft(sig65k), 2, 9),
    ("fft2_64", lambda: np.fft.fft2(img64), 3, 11),
    ("fft2_256", lambda: np.fft.fft2(img256), 2, 7),
    ("sort_100k", lambda: np.sort(s100k), 2, 7),
    ("rng_normal_1m", lambda: rng.standard_normal(1000000), 2, 7),
]:
    print(f"METRIC {name} {bench(fn, w, it):.4f}")
`;

let npMetrics = null;
let npVersion = "unavailable";
try {
  const pyOut = execFileSync("python3", ["-c", pyScript], {
    cwd: repoRoot,
    env: process.env,
    encoding: "utf8"
  });
  for (const line of pyOut.split(/\r?\n/)) {
    const p = line.trim().split(/\s+/);
    if (p[0] === "NUMPY_VERSION") npVersion = p[1];
  }
  npMetrics = parseMetrics(pyOut).map;
} catch {
  console.log("[bench] python3/numpy not installed; printing up.num results only.");
}

console.log(`\nCPU: ${os.cpus()[0]?.model || "unknown"} (${os.cpus().length} vCPUs)`);
console.log(`up.num auto backend: ${auto.backend} | NumPy: ${npVersion}\n`);
console.log(
  "Workload".padEnd(22) +
    "up(pure)".padStart(11) +
    `up(${auto.backend})`.padStart(13) +
    (npMetrics ? "NumPy".padStart(11) + "Speedup".padStart(10) : "")
);
console.log("-".repeat(npMetrics ? 67 : 46));
let wins = 0;
let total = 0;
for (const [id, pv] of pure.map.entries()) {
  const av = auto.map.get(id) ?? pv;
  const best = Math.min(pv, av);
  let row = id.padEnd(22) + `${pv.toFixed(3)}ms`.padStart(11) + `${av.toFixed(3)}ms`.padStart(13);
  if (npMetrics && npMetrics.has(id)) {
    const nv = npMetrics.get(id);
    const sp = nv / best;
    total += 1;
    if (sp >= 1.0) wins += 1;
    row += `${nv.toFixed(3)}ms`.padStart(11) + `${sp.toFixed(2)}x${sp >= 1.0 ? "*" : " "}`.padStart(10);
  }
  console.log(row);
}
if (total > 0) {
  console.log(`\nWins vs NumPy: ${wins}/${total}`);
}
