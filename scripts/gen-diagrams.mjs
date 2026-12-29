#!/usr/bin/env node
/**
 * Generates Light and Dark monochrome architecture & memory layout SVG diagrams
 * for README.md and the up.num website (/docs/*).
 * Strict design-style compliance: flat monochrome, zero drop shadows, zero <script>,
 * zero emojis, zero middle dots.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const docsAssets = path.join(repoRoot, "docs", "assets");
const webAssets = path.join(repoRoot, "website", "public", "assets");

fs.mkdirSync(docsAssets, { recursive: true });
fs.mkdirSync(webAssets, { recursive: true });

const THEMES = {
  light: {
    bg: "#ffffff",
    surface: "#fafafa",
    surfaceAlt: "#f4f4f5",
    border: "#eaeaea",
    borderStrong: "#101216",
    ink: "#101216",
    inkMuted: "#52525b",
    inkFaint: "#71717a",
    accentFill: "#101216",
    accentInk: "#ffffff"
  },
  dark: {
    bg: "#000000",
    surface: "#111111",
    surfaceAlt: "#18181b",
    border: "#262626",
    borderStrong: "#ffffff",
    ink: "#ffffff",
    inkMuted: "#a1a1aa",
    inkFaint: "#71717a",
    accentFill: "#ffffff",
    accentInk: "#000000"
  }
};

function renderNdArrayDiagram(themeName) {
  const t = THEMES[themeName];
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 340" width="880" height="340" role="img" aria-label="NdArray row-major memory layout and broadcasting diagram">
  <defs>
    <style>
      .t-title { font-family: 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif; font-size: 14px; font-weight: 700; fill: ${t.ink}; }
      .t-label { font-family: 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif; font-size: 11px; font-weight: 600; fill: ${t.inkMuted}; letter-spacing: 0.04em; text-transform: uppercase; }
      .t-mono { font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; fill: ${t.ink}; }
      .t-mono-sm { font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; fill: ${t.inkMuted}; }
      .t-inv { font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; font-weight: 700; fill: ${t.accentInk}; }
    </style>
  </defs>

  <rect width="880" height="340" fill="${t.bg}" />

  <!-- Top Header -->
  <text x="28" y="34" class="t-title">Row-Major NdArray Storage and Right-Aligned Broadcasting</text>
  <text x="28" y="54" class="t-mono-sm">offset = i * strides[0] + j * strides[1]    dtype: float64 (8 bytes/element, zero GC)</text>

  <!-- Left Panel: Logical 2x3 Matrix -->
  <rect x="28" y="76" width="236" height="128" rx="4" fill="${t.surface}" stroke="${t.border}" stroke-width="1" />
  <text x="44" y="98" class="t-label">Logical View A [2, 3]</text>
  <text x="44" y="116" class="t-mono-sm">shape=[2, 3]  strides=[3, 1]</text>

  <!-- 2x3 Grid -->
  <rect x="44" y="128" width="64" height="28" fill="${t.bg}" stroke="${t.border}" />
  <rect x="108" y="128" width="64" height="28" fill="${t.bg}" stroke="${t.border}" />
  <rect x="172" y="128" width="64" height="28" fill="${t.bg}" stroke="${t.border}" />
  <text x="76" y="146" text-anchor="middle" class="t-mono">a00</text>
  <text x="140" y="146" text-anchor="middle" class="t-mono">a01</text>
  <text x="204" y="146" text-anchor="middle" class="t-mono">a02</text>

  <rect x="44" y="156" width="64" height="28" fill="${t.surfaceAlt}" stroke="${t.border}" />
  <rect x="108" y="156" width="64" height="28" fill="${t.surfaceAlt}" stroke="${t.border}" />
  <rect x="172" y="156" width="64" height="28" fill="${t.surfaceAlt}" stroke="${t.border}" />
  <text x="76" y="174" text-anchor="middle" class="t-mono">a10</text>
  <text x="140" y="174" text-anchor="middle" class="t-mono">a11</text>
  <text x="204" y="174" text-anchor="middle" class="t-mono">a12</text>

  <!-- Arrow to Flat Buffer -->
  <line x1="274" y1="142" x2="314" y2="142" stroke="${t.borderStrong}" stroke-width="1.5" />
  <polygon points="314,137 324,142 314,147" fill="${t.borderStrong}" />

  <!-- Right Panel: Flat Contiguous Float64 Buffer -->
  <rect x="334" y="76" width="518" height="128" rx="4" fill="${t.surface}" stroke="${t.border}" stroke-width="1" />
  <text x="350" y="98" class="t-label">Contiguous Heap Buffer (List&lt;float&gt;)</text>
  <text x="350" y="116" class="t-mono-sm">cache-line aligned 64 bit IEEE 754 lanes for LLVM -O3 vectorization</text>

  <!-- 6 Contiguous Cells -->
  <rect x="350" y="130" width="80" height="32" fill="${t.bg}" stroke="${t.border}" />
  <rect x="430" y="130" width="80" height="32" fill="${t.bg}" stroke="${t.border}" />
  <rect x="510" y="130" width="80" height="32" fill="${t.bg}" stroke="${t.border}" />
  <rect x="590" y="130" width="80" height="32" fill="${t.surfaceAlt}" stroke="${t.border}" />
  <rect x="670" y="130" width="80" height="32" fill="${t.surfaceAlt}" stroke="${t.border}" />
  <rect x="750" y="130" width="80" height="32" fill="${t.surfaceAlt}" stroke="${t.border}" />

  <text x="390" y="150" text-anchor="middle" class="t-mono">a00</text>
  <text x="470" y="150" text-anchor="middle" class="t-mono">a01</text>
  <text x="550" y="150" text-anchor="middle" class="t-mono">a02</text>
  <text x="630" y="150" text-anchor="middle" class="t-mono">a10</text>
  <text x="710" y="150" text-anchor="middle" class="t-mono">a11</text>
  <text x="790" y="150" text-anchor="middle" class="t-mono">a12</text>

  <text x="390" y="180" text-anchor="middle" class="t-mono-sm">[0] +0B</text>
  <text x="470" y="180" text-anchor="middle" class="t-mono-sm">[1] +8B</text>
  <text x="550" y="180" text-anchor="middle" class="t-mono-sm">[2] +16B</text>
  <text x="630" y="180" text-anchor="middle" class="t-mono-sm">[3] +24B</text>
  <text x="710" y="180" text-anchor="middle" class="t-mono-sm">[4] +32B</text>
  <text x="790" y="180" text-anchor="middle" class="t-mono-sm">[5] +40B</text>

  <!-- Bottom Panel: Broadcasting Alignment -->
  <rect x="28" y="222" width="824" height="96" rx="4" fill="${t.surface}" stroke="${t.border}" stroke-width="1" />
  <text x="44" y="244" class="t-label">Zero-Copy Stride-0 Broadcasting (ndAdd, ndMul, ndWhere)</text>

  <!-- Operand A -->
  <rect x="44" y="258" width="190" height="44" rx="3" fill="${t.bg}" stroke="${t.border}" />
  <text x="56" y="276" class="t-mono">Matrix X</text>
  <text x="56" y="292" class="t-mono-sm">shape=[500, 1000]</text>

  <text x="256" y="285" text-anchor="middle" class="t-title">+</text>

  <!-- Operand B -->
  <rect x="278" y="258" width="210" height="44" rx="3" fill="${t.bg}" stroke="${t.border}" />
  <text x="290" y="276" class="t-mono">Row Bias b</text>
  <text x="290" y="292" class="t-mono-sm">shape=[1, 1000] stride[0]=0</text>

  <!-- Arrow -->
  <line x1="500" y1="280" x2="540" y2="280" stroke="${t.borderStrong}" stroke-width="1.5" />
  <polygon points="540,275 550,280 540,285" fill="${t.borderStrong}" />

  <!-- Result -->
  <rect x="562" y="258" width="272" height="44" rx="3" fill="${t.accentFill}" />
  <text x="576" y="276" class="t-inv">Output Y  shape=[500, 1000]</text>
  <text x="576" y="292" class="t-inv">single contiguous pass, no bias copy</text>
</svg>
`;
}

function renderPipelineDiagram(themeName) {
  const t = THEMES[themeName];
  const modules = [
    { name: "ndarray.up", title: "NdArray Core", desc: "strided views, pad, mask" },
    { name: "ops.up", title: "Ufuncs and Stats", desc: "broadcast, argsort, cov" },
    { name: "linalg.up", title: "Linear Algebra", desc: "GEMM, LU, QR, SVD, eig" },
    { name: "fft.up", title: "Spectral and 2D FFT", desc: "fft2, windows, PSD" },
    { name: "calculus.up", title: "Calculus and Opt", desc: "RK4, splines, Brentq, NM" },
    { name: "sparse.up", title: "CSR Sparse", desc: "SpMV, Conjugate Grad" },
    { name: "random.up", title: "PRNG Suite", desc: "SplitMix64, Normal, Gamma" },
    { name: "io.up", title: "NumPy and CSV I/O", desc: "binary .npy v1.0, CSV" }
  ];

  const cards = modules.map((m, idx) => {
    const col = idx % 4;
    const row = Math.floor(idx / 4);
    const x = 28 + col * 210;
    const y = 132 + row * 92;
    return `
  <rect x="${x}" y="${y}" width="194" height="76" rx="4" fill="${t.surface}" stroke="${t.border}" stroke-width="1" />
  <text x="${x + 12}" y="${y + 22}" class="t-mono-bold">${m.title}</text>
  <text x="${x + 12}" y="${y + 40}" class="t-mono-sm">${m.name}</text>
  <text x="${x + 12}" y="${y + 60}" class="t-desc">${m.desc}</text>`;
  }).join("");

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 332" width="880" height="332" role="img" aria-label="up.num module architecture and native LLVM compilation pipeline">
  <defs>
    <style>
      .t-title { font-family: 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif; font-size: 14px; font-weight: 700; fill: ${t.ink}; }
      .t-mono-bold { font-family: 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif; font-size: 12px; font-weight: 700; fill: ${t.ink}; }
      .t-mono { font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; fill: ${t.ink}; }
      .t-mono-sm { font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; fill: ${t.inkMuted}; }
      .t-desc { font-family: 'Gilroy', 'Pretendard Variable', 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif; font-size: 11px; fill: ${t.inkFaint}; }
      .t-inv { font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; font-weight: 700; fill: ${t.accentInk}; }
    </style>
  </defs>

  <rect width="880" height="332" fill="${t.bg}" />

  <!-- Top Pipeline Banner -->
  <text x="28" y="34" class="t-title">up.num Module Map and LLVM 18 Compilation Pipeline</text>

  <!-- 3 Pipeline Boxes -->
  <rect x="28" y="52" width="246" height="52" rx="4" fill="${t.surface}" stroke="${t.border}" />
  <text x="42" y="73" class="t-mono-bold">1. Import up.num</text>
  <text x="42" y="92" class="t-mono-sm">import mod  (NdArray, linalg, FFT)</text>

  <line x1="282" y1="78" x2="314" y2="78" stroke="${t.borderStrong}" stroke-width="1.5" />
  <polygon points="314,73 324,78 314,83" fill="${t.borderStrong}" />

  <rect x="332" y="52" width="246" height="52" rx="4" fill="${t.surface}" stroke="${t.border}" />
  <text x="346" y="73" class="t-mono-bold">2. Compile with LLVM 18</text>
  <text x="346" y="92" class="t-mono-sm">up build -O3  (in-process LLD)</text>

  <line x1="586" y1="78" x2="618" y2="78" stroke="${t.borderStrong}" stroke-width="1.5" />
  <polygon points="618,73 628,78 618,83" fill="${t.borderStrong}" />

  <rect x="636" y="52" width="216" height="52" rx="4" fill="${t.accentFill}" />
  <text x="650" y="73" class="t-inv">3. Compiled Binary</text>
  <text x="650" y="92" class="t-inv">zero GC, no C runtime</text>

  <!-- 8 Module Cards -->
  ${cards}
</svg>
`;
}

for (const theme of ["light", "dark"]) {
  const ndSvg = renderNdArrayDiagram(theme);
  const pipeSvg = renderPipelineDiagram(theme);

  for (const dir of [docsAssets, webAssets]) {
    fs.writeFileSync(path.join(dir, `ndarray_layout_${theme}.svg`), ndSvg, "utf8");
    fs.writeFileSync(path.join(dir, `pipeline_overview_${theme}.svg`), pipeSvg, "utf8");
  }
}

console.log("[gen-diagrams] Wrote ndarray_layout_{light,dark}.svg and pipeline_overview_{light,dark}.svg to docs/assets and website/public/assets.");
