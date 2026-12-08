// Web structure editor: draw a femtowave structure in the browser and download the structure file and an FDTD run
// input. Nothing is uploaded; the draft is kept in this browser's local storage.

import { blankStructure, createEditor } from "./editor.js";
import { createViewport } from "./viewport.js";
import { check, preview } from "./shapes.js";
import { fdtdSim, waveguideSim, zip } from "./exports.js";
import { checkMaterial } from "./dispersion.js";

const $ = (id) => document.getElementById(id);
const DRAFT = "femtowave-editor-draft-v1";

function example() {
  return {
    femtowave_structure: 1, units: "nm",
    materials: { glass: { eps: 2.25 }, TiO2: { eps: 6.25 } },
    objects: [
      { name: "particle", shape: "sphere", material: "glass", center: [0, 0, 0], radius: 150 },
      { name: "core", shape: "sphere", material: "TiO2", center: [0, 0, 0], radius: 60 },
    ],
  };
}

const viewport = createViewport($("viewport"), (_group, name) => { if (name) editor.select(name); });
const editor = createEditor($("editor"), { onChange: refresh, onSelect: () => {}, runSettings: () => fdtdSettings() });

function download(name, blob) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function structureText(doc) {
  // The editor's copy of the material files is not part of the format. Materials no object uses are left out:
  // the wrapper opens every material file named in the structure, also unused ones.
  const { _files, ...structure } = doc;
  const used = new Set(doc.objects.map((o) => o.material));
  structure.materials = Object.fromEntries(Object.entries(doc.materials).filter(([name]) => used.has(name)));
  return JSON.stringify(structure, null, 2) + "\n";
}

/** Material files used by objects: [{ name, path, model }] (model undefined when the file is not loaded). */
function usedFiles(doc) {
  const used = new Set(doc.objects.map((o) => o.material));
  return Object.entries(doc.materials).filter(([name, m]) => used.has(name) && "file" in m)
    .map(([name, m]) => ({ name, path: m.file, model: doc._files?.[m.file] }));
}

/** Smallest dimension of one object (its thinnest direction), in the document's unit. */
function featureSize(o) {
  if (o.shape === "box") return Math.min(...o.size);
  if (o.shape === "sphere") return 2 * o.radius;
  if (o.shape === "cylinder") return Math.min(2 * o.radius, o.height);
  if (o.shape === "ellipsoid") return 2 * Math.min(...o.semi_axes);
  if (o.shape === "polygon" && Array.isArray(o.z)) return o.z[1] - o.z[0];
  return Infinity;
}

function fdtdSettings() {
  const value = (id) => Number($(id).value);
  return { scene: $("scene").value, wavelength_min_nm: value("lmin"), wavelength_max_nm: value("lmax"),
    n_freq: value("nfreq"), cell_nm: value("cell"), pml_nm: value("pml"), period_nm: [value("px"), value("py")], precision: $("precision").value,
    gpus: value("gpus"), max_steps: value("steps"), auto_shutoff: value("shutoff") };
}

function waveguideSettings() {
  const value = (id) => Number($(id).value);
  return { width_nm: value("wg-width"), height_nm: value("wg-height"), n_core: value("wg-ncore"), n_clad: value("wg-nclad"),
    wavelength_nm: value("wg-lambda"), bandwidth_fraction: value("wg-bw"),
    domain_nm: [value("wg-lx"), value("wg-ly"), value("wg-lz")], cell_nm: value("wg-dx"), pml_nm: value("wg-pml"),
    source_index: value("wg-src"), monitor_indices: $("wg-mon").value.trim() ? $("wg-mon").value.split(",").map((t) => Number(t.trim())) : [],
    max_steps: value("wg-steps") };
}

// Device counts with Available evidence in docs/capabilities.json (execution.multi_fp32); fp64 runs on one device.
const GPU_COUNTS = { openspace: [1, 2, 3, 4], pbc: [1, 2, 4] };
function updateRunControls() {
  const scene = $("scene").value, wave = scene === "waveguide";
  for (const el of document.querySelectorAll(".pw-only")) el.hidden = wave;
  for (const el of document.querySelectorAll(".wg-only")) el.hidden = !wave;
  for (const el of document.querySelectorAll(".pbc-only")) el.hidden = scene !== "pbc";
  const gpus = $("gpus"), keep = gpus.value;
  const counts = wave || $("precision").value === "fp64" ? [1] : GPU_COUNTS[scene];
  gpus.replaceChildren(...counts.map((n) => new Option(String(n), String(n), false, String(n) === keep)));
}

/** Problems with the run settings (the wrapper's limits: n_freq a whole number >= 2, band positive). */
function settingProblems(s) {
  const out = [];
  if (!(s.wavelength_min_nm > 0 && s.wavelength_max_nm > s.wavelength_min_nm)) out.push("λ min and λ max must be positive, with λ max > λ min");
  if (!(Number.isInteger(s.n_freq) && s.n_freq >= 2)) out.push("Frequencies must be a whole number, at least 2");
  if (!(Number.isFinite(s.cell_nm) && s.cell_nm >= 0)) out.push("Cell must be 0 (automatic) or a positive size in nm");
  if (!(Number.isFinite(s.pml_nm) && s.pml_nm >= 0)) out.push("PML must be 0 (automatic) or a positive depth in nm");
  if (!(Number.isInteger(s.max_steps) && s.max_steps > 0)) out.push("Max steps must be a positive whole number");
  if (!(Number.isFinite(s.auto_shutoff) && s.auto_shutoff > 0 && s.auto_shutoff < 1)) out.push("Auto-shutoff level must be between 0 and 1");
  return out;
}

function materialNotes(doc, scene) {
  // The FDTD wrapper's rule (python/femtowave/run.py): at most one dispersive material from a file, and three
  // (open space) or two (periodic) distinct constant permittivities among the materials in use.
  const used = new Set(doc.objects.map((o) => o.material));
  used.delete("vacuum");
  const constant = new Set(), notes = [];
  let dispersive = 0;
  for (const name of used) {
    const m = doc.materials[name] || {};
    if ("eps" in m) constant.add(m.eps);
    else if ("file" in m) dispersive += 1;
    else notes.push(`${name}: inline Drude materials are refused by the run wrapper; use a material file with valid_nm`);
  }
  const limit = scene === "openspace" ? 3 : 2;
  if (constant.size > limit) notes.push(`${constant.size} different ε values in use; the ${scene} solver accepts at most ${limit}`);
  if (dispersive > 1) notes.push("more than one dispersive material; the solver accepts one per run");
  return notes;
}

let current = null;      // usable structure: {doc, bounds}
let runReady = false;    // run input can be written as well

function refresh(doc) {
  localStorage.setItem(DRAFT, JSON.stringify(doc));
  document.querySelector(".legend").hidden = !$("show-setup").checked;
  $("undo").disabled = !editor.canUndo();
  const problems = check(doc);
  const list = $("checks");
  list.replaceChildren();
  const item = (text, kind) => list.append(Object.assign(document.createElement("li"), { textContent: text, className: kind }));
  current = null;
  runReady = false;
  waveguide = null;
  if ($("scene").value === "waveguide") { refreshWaveguide(item); return; }
  let shells = { bounds: [[-1, -1, -1], [1, 1, 1]], objects: [] }, layout = null;
  if (doc.objects.length) {
    try {
      shells = preview(doc);
      $("empty").hidden = true;
      if (!problems.length) current = { doc, bounds: shells.bounds };
    } catch (error) {
      problems.push(error.message);
    }
  } else {
    $("empty").hidden = false;
  }
  for (const p of problems) item(p, "bad");
  if (current) {
    const settings = fdtdSettings();
    const files = usedFiles(doc);
    const blocked = settingProblems(settings);
    const used = new Set(doc.objects.map((o) => o.material));
    for (const name of editor.pendingLossy().filter((n) => used.has(n))) {
      blocked.push(`${name}: the lossy value is not applied yet; choose “Create model”, “Use Re ε only” or “Cancel”`);
    }
    let nDispersive = 1;
    for (const f of files) {
      if (!f.model) { blocked.push(`${f.name}: ${f.path} is not loaded; choose “Load file…” on the material`); continue; }
      if (blocked.length) continue;
      const r = checkMaterial(f.model, [settings.wavelength_min_nm, settings.wavelength_max_nm], settings.scene);
      blocked.push(...r.bad.map((t) => `${f.name}: ${t}`));
      for (const t of r.warn) item(`${f.name}: ${t}`, "warn");
      nDispersive = Math.max(nDispersive, r.nMax);
    }
    blocked.push(...materialNotes(doc, settings.scene));   // the wrapper refuses these combinations
    for (const p of blocked) item(p, "bad");
    if (!blocked.length) {
      try {
        const result = fdtdSim(doc, current.bounds, { ...settings, n_dispersive: nDispersive, dispersive: files.length > 0 });
        const { notes, dx } = result;
        layout = result.layout;
        if (layout.clearanceCells !== undefined) item(`Flux box clearance: ${layout.clearanceCells.toFixed(1)} cells between the ` +
          "structure's enclosing sphere and the flux/NTFF box (the wrapper needs at least 2).", layout.clearanceCells < 8 ? "warn" : "");
        for (const n of notes) item(n, n.startsWith("WARNING") ? "warn" : "");
        if (settings.scene === "pbc") item("The run wrapper marks periodic runs from a structure file Experimental.", "warn");
        const toNm = doc.units === "um" ? 1000 : 1;
        const thin = doc.objects.map((o) => [o.name, featureSize(o) * toNm]).filter(([, f]) => f < 4 * dx);
        if (thin.length) item(`Thinner than 4 cells (${dx} nm): ${thin.map(([n, f]) => `${n} ${Number(f.toPrecision(3))} nm`).join(", ")}. ` +
          "Set a smaller cell and check convergence.", "warn");
        if (settings.scene === "openspace") {
          const outside = settings.wavelength_min_nm < 300 || settings.wavelength_max_nm > 900;
          item("Open space: λ min / λ max choose the monitor wavelengths; the solver's incident pulse covers a fixed nominal " +
            "300–900 nm" + (outside ? ", so monitor wavelengths outside it see little incident power." : "."), outside ? "warn" : "");
        }
        nDispersiveUsed = nDispersive; dispersiveUsed = files.length > 0;
        runReady = true;
      } catch (error) {
        item(error.message, "bad");
      }
    }
  }
  viewport.setSetup($("show-setup").checked ? layout : null);
  viewport.setModel(shells);
  $("get-structure").disabled = !current;
  for (const id of ["get-sim", "get-zip"]) $(id).disabled = !runReady;
}

let waveguide = null;    // { sim, geometry } when the waveguide scene is ready
function refreshWaveguide(item) {
  const w = waveguideSettings();
  const r = waveguideSim(w);
  $("empty").hidden = true;
  item("Waveguide scene: a straight strip (n core) in cladding (n clad), centred in x and y and running along z. The objects " +
    "and materials on the left are not used; the solver reads only the strip below.", "");
  for (const p of r.problems) item(p, "bad");
  if (!r.problems.length) {
    item(`grid ${r.cells.join(" × ")} cells, PML ${r.pmlCells} cells on every face`, "");
    item("Source: x-polarised TE0-like mode launched along +z. Output: modal amplitudes and flux at the monitor planes, at " +
      "five fixed frequencies (−5, −2, 0, +2, +5 % of the centre). Fixed step count, no auto-shutoff.", "");
    waveguide = r;
    runReady = true;
  }
  const L = w.domain_nm[2] > 0 ? w.domain_nm[2] : 1;
  const strip = { femtowave_structure: 1, units: "nm", materials: { core: { eps: Math.max(1, w.n_core) ** 2 } },
    objects: [{ name: "strip", shape: "box", material: "core", center: [0, 0, L / 2],
      size: [Math.max(w.width_nm, 1e-3), Math.max(w.height_nm, 1e-3), L] }] };
  let shells = { bounds: [[-1, -1, 0], [1, 1, L]], objects: [] };
  try { shells = preview(strip); } catch { /* invalid sizes are reported above */ }
  viewport.setSetup($("show-setup").checked && !r.problems.length ? r.layout : null);
  viewport.setModel(shells);
  $("get-structure").disabled = true;
  for (const id of ["get-sim", "get-zip"]) $(id).disabled = !runReady;
}

$("new-nm").addEventListener("click", () => { editor.setDocument(blankStructure("nm")); refresh(editor.document()); });
$("new-um").addEventListener("click", () => { editor.setDocument(blankStructure("um")); refresh(editor.document()); });
$("example").addEventListener("click", () => { editor.setDocument(example()); refresh(editor.document()); });
$("undo").addEventListener("click", () => editor.undo());
$("open").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    const doc = JSON.parse(await file.text());
    if (doc.femtowave_structure !== 1 || !doc.materials || !Array.isArray(doc.objects)) throw new Error("not a femtowave structure file (version 1)");
    editor.setDocument(doc);
    refresh(doc);
  } catch (error) {
    $("checks").replaceChildren(Object.assign(document.createElement("li"), { textContent: `${file.name}: ${error.message}`, className: "bad" }));
  }
});
for (const id of ["scene", "lmin", "lmax", "nfreq", "cell", "pml", "px", "py", "precision", "gpus", "steps", "shutoff", "show-setup",
  "wg-width", "wg-height", "wg-ncore", "wg-nclad", "wg-lambda", "wg-bw", "wg-lx", "wg-ly", "wg-lz", "wg-dx", "wg-pml",
  "wg-src", "wg-mon", "wg-steps"]) {
  $(id).addEventListener("change", () => { updateRunControls(); refresh(editor.document()); });
}
updateRunControls();
for (const view of ["iso", "top", "front", "side"]) $("view-" + view).addEventListener("click", () => viewport.setView(view));
$("translucent").addEventListener("change", (e) => viewport.setTranslucent(e.target.checked));

$("get-structure").addEventListener("click", () => {
  download("structure.json", new Blob([structureText(current.doc)], { type: "application/json" }));
});
let nDispersiveUsed = 1, dispersiveUsed = false;
function runSim() {
  return fdtdSim(current.doc, current.bounds, { ...fdtdSettings(), n_dispersive: nDispersiveUsed, dispersive: dispersiveUsed });
}
$("get-sim").addEventListener("click", () => {
  const { sim } = waveguide || runSim();
  download("sim.json", new Blob([JSON.stringify(sim, null, 2) + "\n"], { type: "application/json" }));
});
$("get-zip").addEventListener("click", () => {
  if (waveguide) {
    download("femtowave-waveguide.zip", zip([
      ["sim.json", JSON.stringify(waveguide.sim, null, 2) + "\n"],
      ["sim_waveguide.json", JSON.stringify(waveguide.geometry, null, 2) + "\n"],
      ["README.txt", ["femtowave waveguide input, written by the web structure editor (femtowave.org/editor).", "",
        "sim.json            FDTD run input, schema 1 (mode source, open boundaries)",
        "sim_waveguide.json  the strip: width and height in nm, real core and cladding indices", "",
        "  python -m femtowave.run sim.json validate", "  python -m femtowave.run sim.json run", ""].join("\n")],
    ]));
    return;
  }
  const { sim, notes } = runSim();
  const files = usedFiles(current.doc);
  const readme = [
    "femtowave structure and FDTD input, written by the web structure editor (femtowave.org/editor).",
    "",
    "structure.json  the structure (materials and objects; later objects win where they overlap)",
    "sim.json        FDTD run input, schema 1; it reads structure.json from this folder",
    ...files.map((f) => `${f.path.padEnd(15)} material "${f.name}" (dispersive; valid_nm is its fit interval)`),
    "",
    "Check and run with the femtowave Python wrapper (python/ folder of the femtowave repository):",
    "  python -m femtowave.run sim.json validate",
    "  python -m femtowave.run sim.json run",
    "",
    "Automatic choices:",
    ...notes.map((n) => "  " + n),
    "",
  ].join("\n");
  download("femtowave-input.zip", zip([
    ["structure.json", structureText(current.doc)],
    ["sim.json", JSON.stringify(sim, null, 2) + "\n"],
    ...files.map((f) => [f.path, JSON.stringify(f.model, null, 1) + "\n"]),
    ["README.txt", readme],
  ]));
});

let start;
try { start = JSON.parse(localStorage.getItem(DRAFT)); } catch { start = null; }
editor.setDocument(start && Array.isArray(start.objects) ? start : example());
refresh(editor.document());
