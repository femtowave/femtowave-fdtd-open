// Web structure editor: draw a femtowave structure in the browser and download the structure file and an FDTD run
// input. Nothing is uploaded; the draft is kept in this browser's local storage.

import { blankStructure, createEditor } from "./editor.js";
import { createViewport } from "./viewport.js";
import { check, preview, touchingGroups } from "./shapes.js";
import { fdtdSim, zip } from "./exports.js";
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
  const { _files, ...structure } = doc;      // the editor's copy of the material files is not part of the format
  return JSON.stringify(structure, null, 2) + "\n";
}

/** Material files used by objects: [{ name, path, model }] (model undefined when the file is not loaded). */
function usedFiles(doc) {
  const used = new Set(doc.objects.map((o) => o.material));
  return Object.entries(doc.materials).filter(([name, m]) => used.has(name) && "file" in m)
    .map(([name, m]) => ({ name, path: m.file, model: doc._files?.[m.file] }));
}

function fdtdSettings() {
  const value = (id) => Number($(id).value);
  return { scene: $("scene").value, wavelength_min_nm: value("lmin"), wavelength_max_nm: value("lmax"),
    n_freq: value("nfreq"), cell_nm: value("cell") };
}

/** Problems with the run settings (the wrapper's limits: n_freq a whole number >= 2, band positive). */
function settingProblems(s) {
  const out = [];
  if (!(s.wavelength_min_nm > 0 && s.wavelength_max_nm > s.wavelength_min_nm)) out.push("λ min and λ max must be positive, with λ max > λ min");
  if (!(Number.isInteger(s.n_freq) && s.n_freq >= 2)) out.push("Frequencies must be a whole number, at least 2");
  if (!(Number.isFinite(s.cell_nm) && s.cell_nm >= 0)) out.push("Cell must be 0 (automatic) or a positive size in nm");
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
  $("undo").disabled = !editor.canUndo();
  const problems = check(doc);
  const list = $("checks");
  list.replaceChildren();
  const item = (text, kind) => list.append(Object.assign(document.createElement("li"), { textContent: text, className: kind }));
  current = null;
  runReady = false;
  if (doc.objects.length) {
    try {
      const shells = preview(doc);
      viewport.setModel(shells);
      $("empty").hidden = true;
      if (!problems.length) current = { doc, bounds: shells.bounds };
    } catch (error) {
      problems.push(error.message);
    }
  } else {
    viewport.setModel({ bounds: [[-1, -1, -1], [1, 1, 1]], objects: [] });
    $("empty").hidden = false;
  }
  for (const p of problems) item(p, "bad");
  if (current) {
    const settings = fdtdSettings();
    const files = usedFiles(doc);
    const blocked = settingProblems(settings);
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
        const { notes, dx } = fdtdSim(doc, current.bounds, { ...settings, n_dispersive: nDispersive });
        for (const n of notes) item(n, n.startsWith("WARNING") ? "warn" : "");
        const toNm = doc.units === "um" ? 1000 : 1;
        const smallest = Math.min(...current.bounds[1].map((hi, a) => (hi - current.bounds[0][a]) * toNm));
        if (smallest < 4 * dx) item(`The structure is only ${(smallest / dx).toFixed(1)} cells across in its thinnest direction; ` +
          "small features (and gaps between objects) may need a smaller cell. Check convergence.", "warn");
        if (settings.scene === "openspace") item("Open space: λ min / λ max choose the monitor wavelengths; the solver's incident pulse " +
          "covers a fixed nominal 300–900 nm.", "");
        nDispersiveUsed = nDispersive;
        runReady = true;
      } catch (error) {
        item(error.message, "bad");
      }
    }
    const groups = touchingGroups(doc);
    if (groups.length > 1) {
      item(`The bounding boxes form ${groups.length} separate groups: ${groups.map((g) => g.join(", ")).join(" | ")}. ` +
        "FDTD does not need connected objects. A static mechanical (FEM) model with separate parts needs constraints on each part.", "warn");
    }
  }
  $("get-structure").disabled = !current;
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
for (const id of ["scene", "lmin", "lmax", "nfreq", "cell"]) $(id).addEventListener("change", () => refresh(editor.document()));
for (const view of ["iso", "top", "front", "side"]) $("view-" + view).addEventListener("click", () => viewport.setView(view));
$("translucent").addEventListener("change", (e) => viewport.setTranslucent(e.target.checked));

$("get-structure").addEventListener("click", () => {
  download("structure.json", new Blob([structureText(current.doc)], { type: "application/json" }));
});
let nDispersiveUsed = 1;
function runSim() {
  return fdtdSim(current.doc, current.bounds, { ...fdtdSettings(), n_dispersive: nDispersiveUsed });
}
$("get-sim").addEventListener("click", () => {
  const { sim } = runSim();
  download("sim.json", new Blob([JSON.stringify(sim, null, 2) + "\n"], { type: "application/json" }));
});
$("get-zip").addEventListener("click", () => {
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
