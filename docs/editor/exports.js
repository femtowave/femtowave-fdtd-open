// Files written by the web structure editor: the structure, an FDTD run input (sim.json, schema 1) and a zip of
// both. Nothing is computed or uploaded: every file is made in the browser.

import { reach } from "./shapes.js";

const UNIT_NM = { nm: 1, um: 1000 };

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
    pml_nm: 0, max_steps: 100000, auto_shutoff: 1e-3, ...settings };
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
      (s.n_dispersive > 1 ? " (includes the largest Re n of the dispersive material in the band)" : ""));
  }
  const pml = s.pml_nm || dx * Math.max(8, Math.ceil(lmax / 2 / dx));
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
    const cellsXY = [extent[0], extent[1]].map((p) => Math.max(1, Math.round(p / dx)));
    if (cellsXY.some((c, a) => Math.abs(c * dx - extent[a]) > 1e-9 * extent[a])) notes.push("period rounded to whole cells");
    const height = Math.max(1, Math.ceil(2 * reachNm / dx));
    const nz = 2 * pmlCells + 4 + 6 + 8 + 8 + height + 2 * Math.ceil(lmax / 4 / dx);
    domain = [cellsXY[0] * dx, cellsXY[1] * dx, nz * dx];
    boundary = { x: "periodic", y: "periodic", z: "open" };
    outputs = { rta: true };
    notes.push(`period ${domain[0]} × ${domain[1]} nm from the structure's x-y extent`);
  }
  const counts = domain.map((l) => Math.round(l / dx));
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
    execution: { precision: "fp32", gpus: 1, stop: { auto_shutoff: s.auto_shutoff }, max_steps: s.max_steps, outdir: "sim_out" },
  };
  return { sim, notes, dx };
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
