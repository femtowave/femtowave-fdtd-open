// Files written by the web structure editor: the structure, an FDTD run input (sim.json, schema 1) and a zip of
// both. Nothing is computed or uploaded: every file is made in the browser.

import { copies, copyBox, reach } from "./shapes.js";

const UNIT_NM = { nm: 1, um: 1000 };
const MAX_CELLS = 2147483647;

// Match numerical_grid in the Python run wrapper, including its bounds on the unrounded ratios.
function gridLengthProblem(value, name) {
  if (!(value >= 1e-9 && value <= 1e15)) return `${name} must be in [1e-9, 1e15] nm`;
  return null;
}

function pmlCellProblem(depth, dx) {
  return depth / dx > MAX_CELLS ? `PML depth must span at most ${MAX_CELLS} cells` : null;
}

function domainCellProblem(length, dx, axis) {
  const ratio = length / dx;
  if (ratio > MAX_CELLS) return `domain ${axis} must span at most ${MAX_CELLS} cells`;
  if (!(ratio >= 1 && Math.abs(ratio - Math.round(ratio)) <= 1e-8)) {
    return `domain ${axis} must be a positive whole number of ${dx} nm cells`;
  }
  return null;
}

function nice(value) {                       // round down to 1, 2 or 5 times a power of ten
  const e = Math.floor(Math.log10(value));
  for (const step of [5, 2, 1]) if (step * 10 ** e <= value) return step * 10 ** e;
  return 10 ** e;
}

function maxIndex(doc, nDispersive = 1) {
  const used = new Set(doc.objects.map((o) => o.material));
  const eps = Object.entries(doc.materials).filter(([name]) => used.has(name))
    .flatMap(([, m]) => ("eps" in m ? [m.eps] : m.drude ? [m.drude.eps_inf] : []));
  return Math.max(eps.length ? Math.sqrt(Math.max(...eps)) : 1, nDispersive);
}

/** FDTD run input. settings: scene, wavelength_min_nm, wavelength_max_nm, n_freq, cell_nm (0 = auto), and
 * n_dispersive, the largest Re(n) of the dispersive materials in use over the band (from dispersion.js). */
export function fdtdSim(doc, bounds, settings) {
  const s = { scene: "openspace", wavelength_min_nm: 400, wavelength_max_nm: 900, n_freq: 201, cell_nm: 0,
    pml_nm: 0, max_steps: 100000, auto_shutoff: 1e-3, precision: "fp32", gpus: 1, ...settings };
  const notes = [];
  const [lmin, lmax] = [s.wavelength_min_nm, s.wavelength_max_nm];
  if (!(lmin > 0 && lmax > lmin)) throw new Error("the wavelength range must be positive and increasing");
  const toNm = UNIT_NM[doc.units];
  const extent = bounds[1].map((hi, a) => (hi - bounds[0][a]) * toNm);
  const n = maxIndex(doc, s.n_dispersive || 1);
  let dx = s.cell_nm;
  if (!dx) {
    dx = nice(Math.min(lmin / (15 * n), Math.min(...extent.filter((e) => e > 0)) / 8));
    notes.push(`cell ${dx} nm: min(λmin/(15 n_max), smallest extent/8), n_max ${n.toPrecision(3)}` +
      (s.n_dispersive > 1 ? " (includes the largest Re n of the dispersive material in the band)" : "") +
      (s.dispersive ? "; the rule uses Re n only, so a metal's skin depth is not checked" : ""));
  }
  const spacingProblem = gridLengthProblem(dx, "cell spacing");
  if (spacingProblem) throw new Error(spacingProblem);
  const pml = s.pml_nm || dx * Math.max(8, Math.ceil(lmax / 2 / dx));
  const depthProblem = gridLengthProblem(pml, "PML depth") || pmlCellProblem(pml, dx);
  if (depthProblem) throw new Error(depthProblem);
  if (!s.pml_nm) notes.push(`PML ${pml} nm: λmax/2, at least 8 cells`);
  const pmlCells = Math.max(4, Math.ceil(pml / dx - 1e-9));
  const reachNm = reach(doc) * toNm;
  let domain, boundary, outputs;
  if (s.scene === "openspace") {
    // Solver rule: (N+2)/2 - (pml+6) - reach/dx >= 2; plus λmax/4 of free space on each side.
    const cells = 2 * Math.ceil(reachNm / dx + pmlCells + 6 + 2 + Math.ceil(lmax / 4 / dx));
    domain = [cells * dx, cells * dx, cells * dx];
    boundary = { x: "open", y: "open", z: "open" };
    outputs = { cross_sections: true };
  } else {
    const given = (s.period_nm || [0, 0]).map((p) => (p > 0 ? p : 0));
    const period = [0, 1].map((a) => given[a] || extent[a]);
    const cellsXY = period.map((p) => Math.max(1, Math.round(p / dx)));
    if (cellsXY.some((c, a) => Math.abs(c * dx - period[a]) > 1e-9 * period[a])) notes.push("period rounded to whole cells");
    [0, 1].forEach((a) => {
      if (extent[a] > cellsXY[a] * dx * (1 + 1e-9)) {
        notes.push(`WARNING: the structure is ${extent[a].toPrecision(4)} nm wide in ${"xy"[a]}, wider than the ` +
          `${cellsXY[a] * dx} nm period; objects overlap their periodic copies`);
      }
    });
    const height = Math.max(1, Math.ceil(2 * reachNm / dx));
    notes.push(...periodicFoldNotes(doc, cellsXY.map((c) => c * dx / toNm), height * dx / toNm));
    const nz = 2 * pmlCells + 4 + 6 + 8 + 8 + height + 2 * Math.ceil(lmax / 4 / dx);
    domain = [cellsXY[0] * dx, cellsXY[1] * dx, nz * dx];
    boundary = { x: "periodic", y: "periodic", z: "open" };
    outputs = { rta: true };
    notes.push(`period ${domain[0]} × ${domain[1]} nm ` + (given[0] || given[1] ? "(entered; 0 = from the structure's extent)" : "from the structure's x-y extent"));
  }
  const counts = domain.map((l, a) => {
    const problem = domainCellProblem(l, dx, "xyz"[a]);
    if (problem) throw new Error(problem);
    return Math.round(l / dx);
  });
  const total = counts.reduce((a, b) => a * b, 1);
  notes.push(`grid ${counts.join(" × ")} = ${total.toPrecision(3)} cells`);
  if (total > 2e9) notes.push("WARNING: more than 2e9 cells, too large for one GPU");
  const sim = {
    schema_version: 1,
    structure: { path: "structure.json" },
    domain: { cell_nm: domain, boundary },
    source: { type: "plane_wave", direction: "+z", polarization: "x", wavelength_nm: [lmin, lmax], n_freq: s.n_freq },
    grid: { cell_nm: dx, pml_nm: pml },
    outputs,
    execution: { precision: s.precision, gpus: s.gpus, stop: { auto_shutoff: s.auto_shutoff }, max_steps: s.max_steps, outdir: "sim_out" },
  };
  return { sim, notes, dx, layout: planeWaveLayout(s.scene, counts, dx, pmlCells, reachNm, toNm) };
}

// The native sampler tests the original and its immediate x/y neighbours. Report translated bounds
// that intersect the cell; the shape and staggered sample positions determine actual membership.
function periodicFoldNotes(doc, periods, objectHeight) {
  const notes = [];
  const half = periods.map((p) => p / 2);
  // Match the fold eligibility tolerance in pbc_structure_check, in the structure's units.
  const tol = 1e-12 * Math.max(...periods, objectHeight);
  const format = (v) => Number(v.toPrecision(6));
  for (const o of doc.objects) {
    const offsets = copies(o);
    offsets.forEach((offset, i) => {
      const [lo, hi] = copyBox(o, offset);
      if (half.every((h, a) => lo[a] >= -h + tol && hi[a] <= h - tol)) return;
      const images = [];
      for (const x of [-periods[0], 0, periods[0]]) {
        for (const y of [-periods[1], 0, periods[1]]) {
          if (!x && !y) continue;
          const shift = [x, y];
          if (half.every((h, a) => lo[a] + shift[a] <= h && hi[a] + shift[a] >= -h)) {
            images.push(shift.map((d, a) => `${"xy"[a]} [${format(lo[a] + d)}, ${format(hi[a] + d)}]`).join(", "));
          }
        }
      }
      const name = offsets.length > 1 ? `${o.name} (copy ${i + 1})` : o.name;
      const folded = images.length
        ? `candidate folded image bounds in ${doc.units}: ${images.join(" / ")}`
        : "no immediate-neighbour image reaches the cell";
      notes.push(`WARNING: ${name} touches or extends beyond a periodic face (${folded})`);
    });
  }
  return notes;
}

/**
 * Where the solver puts its boundary layers, source and monitors, in the structure's units, from the same cell counts
 * as the run input. Indices follow src/scene_openspace.cu (TF/SF box at PML+3 cells, NTFF/flux box at PML+6, centre
 * (N+2)/2) and src/scene_pbc.cu with the wrapper's gaps 4/3/4 (source P+4, reflection P+7, object region P+12 ...
 * P+11+h, transmission P+15+h, structure z = 0 at the object-region centre). Open-space PML shading uses the nominal depth.
 */
function planeWaveLayout(scene, [nx, ny, nz], dx, P, reachNm, toNm) {
  const u = (nm) => nm / toNm;
  if (scene === "openspace") {
    const half = (cells) => u(cells * dx);
    const c = (nx + 2) / 2;
    const domain = half(nx / 2), inner = half(nx / 2 - P);
    return {
      scene, domain: [[-domain, -domain, -domain], [domain, domain, domain]],
      pml: { faces: ["x", "y", "z"], inner: [[-inner, -inner, -inner], [inner, inner, inner]] },
      periodic: [],
      tfsfBox: half(c - (P + 3)), fluxBox: half(c - (P + 6)), sphere: u(reachNm),
      clearanceCells: c - (P + 6) - reachNm / dx,
      planes: [],
      source: { z: -half(c - (P + 3)) },
    };
  }
  // The wrapper passes a whole-cell height in um; native derive_geometry converts to metres and rounds up again.
  const heightUm = Math.max(1, Math.ceil(2 * reachNm / dx)) * (dx * 1e-3);
  const h = Math.max(1, Math.ceil(heightUm * 1e-6 / (dx * 1e-9)));
  const z0 = 0.5 * ((P + 12) + (P + 11 + h) - 1);
  const zE = (k) => u((k - 0.5 - z0) * dx);
  const px = u(nx * dx) / 2, py = u(ny * dx) / 2;
  return {
    scene, domain: [[-px, -py, zE(1)], [px, py, zE(nz + 1)]],
    pml: { faces: ["z"], inner: [[-px, -py, zE(P)], [px, py, zE(nz - P + 2)]] },
    periodic: ["x", "y"],
    objectRegion: [zE(P + 12) - u(dx) / 2, zE(P + 11 + h) + u(dx) / 2],
    planes: [{ z: zE(P + 4), kind: "source", label: "TF/SF plane" }, { z: zE(P + 7), kind: "monitor", label: "R" },
      { z: zE(P + 15 + h), kind: "monitor", label: "T" }],
    source: { z: zE(P + 4) },
  };
}

/** Waveguide run input (strip in cladding, +z mode source), with settings in nm and problems for invalid input. */
export function waveguideSim(w) {
  const problems = [];
  const dx = w.cell_nm;
  const spacingProblem = gridLengthProblem(dx, "cell spacing");
  const depthProblem = w.pml_nm <= 0 ? "PML depth must be positive" : gridLengthProblem(w.pml_nm, "PML depth");
  if (spacingProblem) problems.push(spacingProblem);
  if (depthProblem) problems.push(depthProblem);
  if (problems.length) return { problems };
  const overflow = pmlCellProblem(w.pml_nm, dx);
  if (overflow) return { problems: [overflow] };
  const pml = Math.max(4, Math.ceil(w.pml_nm / dx - 1e-9));
  const counts = w.domain_nm.map((l) => Math.round(l / dx));
  w.domain_nm.forEach((l, a) => {
    const axis = "xyz"[a];
    const problem = domainCellProblem(l, dx, axis);
    if (problem) problems.push(problem);
    else if (counts[a] <= 2 * pml + 4) problems.push(`domain ${axis}: more than ${2 * pml + 4} cells needed inside the PML`);
  });
  const [nx, ny, nz] = counts, ks = w.source_index, mons = w.monitor_indices;
  if (!(Number.isInteger(ks) && pml + 2 < ks && ks < nz - pml - 2)) problems.push(`source plane must be between ${pml + 3} and ${nz - pml - 3}`);
  if (!mons.length || !mons.every(Number.isInteger)) problems.push("monitor planes: whole numbers, comma-separated");
  else if (!(mons[0] < ks && mons.every((k) => pml + 1 < k && k < nz - pml - 1 && k !== ks)) || new Set(mons).size !== mons.length) {
    problems.push(`monitor planes: distinct, between ${pml + 2} and ${nz - pml - 2}, not on the source, and the first upstream (below ${ks})`);
  }
  if (!(w.n_core > w.n_clad && w.n_clad >= 1)) problems.push("n core must be larger than n cladding (≥ 1)");
  if (!(w.width_nm > 0 && w.width_nm < (nx - 2 * pml) * dx)) problems.push("strip width must fit inside the x PML");
  if (!(w.height_nm > 0 && w.height_nm < (ny - 2 * pml) * dx)) problems.push("strip height must fit inside the y PML");
  if (!(w.wavelength_nm > 0)) problems.push("wavelength must be positive");
  else if (w.n_clad >= 1) {
    // In cells, a guided candidate needs K^2 > (2 n_clad sin(pi S / (wavelength/dx)) / S)^2.
    // Native longitudinal propagation requires K^2 < 4. The wrapper uses Courant number S = 0.5.
    const S = 0.5;
    const wavelengthCells = w.wavelength_nm / dx;
    if (w.n_clad * Math.abs(Math.sin(Math.PI * S / wavelengthCells)) >= S) {
      problems.push(`the centre wavelength spans ${wavelengthCells.toPrecision(4)} cells; the mode may be refused ` +
        "because the cell is too large for longitudinal propagation. Use a smaller cell.");
    }
  }
  if (!(w.bandwidth_fraction > 0 && w.bandwidth_fraction < 1)) problems.push("bandwidth fraction must be between 0 and 1");
  if (!(Number.isInteger(w.max_steps) && w.max_steps > 0)) problems.push("steps must be a positive whole number");
  const geometry = { width_nm: w.width_nm, height_nm: w.height_nm, n_core: w.n_core, n_clad: w.n_clad };
  const sim = {
    schema_version: 1,
    structure: { path: "sim_waveguide.json" },
    domain: { cell_nm: w.domain_nm, boundary: { x: "open", y: "open", z: "open" } },
    grid: { cell_nm: dx, pml_nm: w.pml_nm },
    source: { type: "mode", wavelength_nm: w.wavelength_nm, bandwidth_fraction: w.bandwidth_fraction,
      source_index: ks, monitor_indices: mons },
    outputs: { modal_flux: true },
    execution: { precision: "fp32", gpus: 1, stop: { auto_shutoff: 0 }, max_steps: w.max_steps, outdir: "sim_out" },
  };
  // Drawn in nm with z from the lower domain face (plane k at k * dx, to within one cell); x, y centred.
  const [hx, hy] = [w.domain_nm[0] / 2, w.domain_nm[1] / 2];
  const layout = {
    scene: "waveguide", domain: [[-hx, -hy, 0], [hx, hy, w.domain_nm[2]]],
    pml: { faces: ["x", "y", "z"], inner: [[-hx + pml * dx, -hy + pml * dx, pml * dx], [hx - pml * dx, hy - pml * dx, w.domain_nm[2] - pml * dx]] },
    periodic: [],
    planes: [{ z: ks * dx, kind: "source", label: "mode source" },
      ...mons.map((k, i) => ({ z: k * dx, kind: "monitor", label: "M" + (i + 1) }))],
    source: { z: ks * dx },
  };
  return { sim, geometry, layout, problems, cells: counts, pmlCells: pml };
}

// ---- zip (stored, no compression) ----
const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) { let c = n; for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(bytes) {
  let c = 0xffffffff;
  for (const b of bytes) c = CRC[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** files: [[name, text]] -> Blob of a zip archive. */
export function zip(files) {
  const enc = new TextEncoder();
  const parts = [], central = [];
  let offset = 0;
  for (const [name, text] of files) {
    const nameBytes = enc.encode(name), data = enc.encode(text), crc = crc32(data);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);
    local.setUint32(14, crc, true); local.setUint32(18, data.length, true); local.setUint32(22, data.length, true);
    local.setUint16(26, nameBytes.length, true);
    parts.push(local, nameBytes, data);
    const entry = new DataView(new ArrayBuffer(46));
    entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true);
    entry.setUint16(8, 0x0800, true); entry.setUint32(16, crc, true); entry.setUint32(20, data.length, true);
    entry.setUint32(24, data.length, true); entry.setUint16(28, nameBytes.length, true); entry.setUint32(42, offset, true);
    central.push(entry, nameBytes);
    offset += 30 + nameBytes.length + data.length;
  }
  const size = central.reduce((s, p) => s + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, size, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type: "application/zip" });
}
