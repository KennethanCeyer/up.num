#!/usr/bin/env node
// Executes every runnable `up` snippet across:
//   - website/src/data/docs/*.upx (25 doc snippets -> VERIFIED_DOC_OUTPUTS)
//   - website/src/data/reference.upx (76 API reference examples -> VERIFIED_REF_OUTPUTS)
//   - website/src/pages/PlaygroundPage.upx (7 playground variants -> VERIFIED_PLAYGROUND_OUTPUTS)
// via real `up run` and writes exact verified stdout into website/src/data/doc_outputs.upx.
//
// Usage:
//   node scripts/sync-doc-outputs.mjs          # run all snippets & write doc_outputs.upx
//   node scripts/sync-doc-outputs.mjs --check  # verify doc_outputs.upx matches real stdout

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  buildReferenceSnippetCode,
  collectModExports,
  extractDocSnippets,
  extractReferenceExamples,
  getPlaygroundSnippets
} from "./snippet-helpers.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const srcDir = path.join(rootDir, "src");
const outPath = path.join(rootDir, "website", "src", "data", "doc_outputs.upx");
const doCheck = process.argv.includes("--check");

const allModExports = collectModExports(srcDir);
const docSnippets = extractDocSnippets(rootDir);
const refExamples = extractReferenceExamples(rootDir);
const pgSnippets = getPlaygroundSnippets();

const jobs = [];
for (const s of docSnippets) {
  jobs.push({
    bucket: "doc",
    key: s.id,
    label: `docs/${s.file}:${s.id}`,
    fullCode: s.code
      .replace(/^import\s+up\.num\b/gm, "import mod")
      .replace(/\bfrom\s+up\.num\b/gm, "from mod")
  });
}
for (const r of refExamples) {
  jobs.push({
    bucket: "ref",
    key: r.name,
    label: `reference.upx:${r.name}`,
    fullCode: buildReferenceSnippetCode(r, allModExports)
  });
}
for (const p of pgSnippets) {
  jobs.push({
    bucket: "pg",
    key: p.name,
    label: `PlaygroundPage.upx:${p.name}`,
    fullCode: p.code
      .replace(/^import\s+up\.num\b/gm, "import mod")
      .replace(/\bfrom\s+up\.num\b/gm, "from mod")
  });
}

function runJob(job, workerId) {
  return new Promise((resolve) => {
    const tmpFile = path.join(srcDir, `_doc_out_tmp_${workerId}_${process.pid}.up`);
    const runCwd = fs.mkdtempSync(path.join(os.tmpdir(), "upnum-doc-out-"));
    fs.writeFileSync(tmpFile, job.fullCode, "utf8");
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
        resolve({ ok: true, job, stdout: stdout.replace(/\r\n/g, "\n").trimEnd() });
      } else {
        const msg = timedOut ? "timeout (60s)" : (stderr || stdout || `exit ${code}`);
        resolve({ ok: false, job, err: msg.trim() });
      }
    });
  });
}

console.log(
  `[sync-doc-outputs] Running ${jobs.length} snippets via real \`up run\` ` +
  `(docs=${docSnippets.length}, reference=${refExamples.length}, playground=${pgSnippets.length})...`
);

const buckets = {
  doc: new Map(),
  ref: new Map(),
  pg: new Map()
};
let failed = 0;

if (jobs.length > 0) {
  const first = await runJob(jobs[0], 0);
  if (!first.ok) {
    failed += 1;
    console.error(`FAIL [${first.job.label}]:\n${first.err}`);
  } else {
    buckets[first.job.bucket].set(first.job.key, first.stdout);
  }
}

let cursor = 1;
let doneCount = 1;
const concurrency = Math.max(1, Math.min(Number(process.env.VERIFY_WORKERS) || 4, os.cpus().length || 2));
async function worker(workerId) {
  while (true) {
    const idx = cursor;
    cursor += 1;
    if (idx >= jobs.length) return;
    const r = await runJob(jobs[idx], workerId);
    doneCount += 1;
    if (!r.ok) {
      failed += 1;
      console.error(`FAIL [${r.job.label}]:\n${r.err}`);
    } else {
      buckets[r.job.bucket].set(r.job.key, r.stdout);
      if (doneCount % 15 === 0 || doneCount === jobs.length) {
        console.log(`[sync-doc-outputs] Progress: ${doneCount}/${jobs.length} (${failed} failed)`);
      }
    }
  }
}
await Promise.all(Array.from({ length: concurrency }, (_, w) => worker(w)));

if (failed > 0) {
  console.error(`[sync-doc-outputs] ${failed}/${jobs.length} snippets failed.`);
  process.exit(1);
}

const orderedDocs = {};
for (const s of docSnippets) {
  const out = buckets.doc.get(s.id) || "";
  if (out.length === 0) {
    console.error(`[sync-doc-outputs] FAIL: doc snippet ${s.file}:${s.id} produced empty stdout.`);
    process.exit(1);
  }
  orderedDocs[s.id] = out;
}

const orderedRefs = {};
for (const r of refExamples) {
  const out = buckets.ref.get(r.name) || "";
  if (out.length === 0) {
    console.error(`[sync-doc-outputs] FAIL: reference example ${r.name} produced empty stdout.`);
    process.exit(1);
  }
  orderedRefs[r.name] = out;
}

const orderedPg = {};
for (const p of pgSnippets) {
  const out = buckets.pg.get(p.name) || "";
  if (out.length === 0) {
    console.error(`[sync-doc-outputs] FAIL: playground snippet ${p.name} produced empty stdout.`);
    process.exit(1);
  }
  orderedPg[p.name] = out;
}

const content =
  "// Auto-generated by scripts/sync-doc-outputs.mjs from real `up run` execution.\n" +
  "// Every output string below is verified against the live up.num runtime (zero skips).\n\n" +
  "export const VERIFIED_DOC_OUTPUTS = " +
  JSON.stringify(orderedDocs, null, 4) +
  "\n\n" +
  "export const VERIFIED_REF_OUTPUTS = " +
  JSON.stringify(orderedRefs, null, 4) +
  "\n\n" +
  "export const VERIFIED_PLAYGROUND_OUTPUTS = " +
  JSON.stringify(orderedPg, null, 4) +
  "\n";

if (doCheck) {
  const existing = fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8") : "";
  if (existing !== content) {
    console.error("[sync-doc-outputs] FAIL: website/src/data/doc_outputs.upx is out of sync. Run `node scripts/sync-doc-outputs.mjs`.");
    process.exit(1);
  }
  console.log(
    `[sync-doc-outputs] OK: all ${jobs.length} outputs ` +
    `(docs=${docSnippets.length}, reference=${refExamples.length}, playground=${pgSnippets.length}) match real \`up run\` stdout.`
  );
} else {
  fs.writeFileSync(outPath, content, "utf8");
  console.log(
    `[sync-doc-outputs] Wrote ${jobs.length} verified outputs ` +
    `(docs=${docSnippets.length}, reference=${refExamples.length}, playground=${pgSnippets.length}) to website/src/data/doc_outputs.upx.`
  );
}
