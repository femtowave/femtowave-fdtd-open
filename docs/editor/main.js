// Web structure editor: draw a femtowave structure in the browser and download the structure file and an FDTD run
// input. Nothing is uploaded; the draft is kept in this browser's local storage.

import { blankStructure, createEditor } from "./editor.js";
import { createViewport } from "./viewport.js";
import { check, preview, touchingGroups } from "./shapes.js";
import { fdtdSim, zip } from "./exports.js";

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
const editor = createEditor($("editor"), { onChange: refresh, onSelect: () => {} });

function download(name, blob) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function structureText(doc) {
  return JSON.stringify(doc, null, 2) + "\n";
}

function fdtdSettings() {
  const value = (id) => Number($(id).value);
  return { scene: $("scene").value, wavelength_min_nm: value("lmin"), wavelength_max_nm: value("lmax"),
    n_freq: Math.round(value("nfreq")), cell_nm: value("cell") || 0 };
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
    else if ("file" in m) {
      dispersive += 1;
      notes.push(`${name}: material file "${m.file}" is read relative to structure.json; keep it at that path`);
    }
    else notes.push(`${name}: inline Drude materials are refused by the run wrapper; use a material file with valid_nm`);
  }
  const limit = scene === "openspace" ? 3 : 2;
  if (constant.size > limit) notes.push(`${constant.size} different ε values in use; the ${scene} solver accepts at most ${limit}`);
  if (dispersive > 1) notes.push("more than one dispersive material; the solver accepts one per run");
  return notes;
}

let current = null;

function refresh(doc) {
  localStorage.setItem(DRAFT, JSON.stringify(doc));
  $("undo").disabled = !editor.canUndo();
  const problems = check(doc);
  const list = $("checks");
  list.replaceChildren();
  const item = (text, kind) => list.append(Object.assign(document.createElement("li"), { textContent: text, className: kind }));
  current = null;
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
    $("empty").hidden = false;
  }
  for (const p of problems) item(p, "bad");
  if (current) {
    try {
      const { notes } = fdtdSim(doc, current.bounds, fdtdSettings());
      for (const n of [...materialNotes(doc, $("scene").value)]) item(n, "warn");
      for (const n of notes) item(n, n.startsWith("WARNING") ? "warn" : "");
    } catch (error) {
      item(error.message, "bad");
      current = null;
    }
    const groups = touchingGroups(doc);
    if (groups.length > 1) {
      item(`${groups.length} groups of objects do not touch each other (by bounding box): ${groups.map((g) => g.join(", ")).join(" | ")}. ` +
        "FDTD is fine with this; a FEM model would need every part supported.", "warn");
    }
  }
  for (const id of ["get-structure", "get-sim", "get-zip"]) $(id).disabled = !current;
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
$("get-sim").addEventListener("click", () => {
  const { sim } = fdtdSim(current.doc, current.bounds, fdtdSettings());
  download("sim.json", new Blob([JSON.stringify(sim, null, 2) + "\n"], { type: "application/json" }));
});
$("get-zip").addEventListener("click", () => {
  const { sim, notes } = fdtdSim(current.doc, current.bounds, fdtdSettings());
  const readme = [
    "femtowave structure and FDTD input, written by the web structure editor (femtowave.org/editor).",
    "",
    "structure.json  the structure (materials and objects; later objects win where they overlap)",
    "sim.json        FDTD run input, schema 1; it reads structure.json from this folder",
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
    ["README.txt", readme],
  ]));
});
for (const button of document.querySelectorAll("[data-members]")) {
  button.addEventListener("click", () => { $("members-note").hidden = false; });
}

let start;
try { start = JSON.parse(localStorage.getItem(DRAFT)); } catch { start = null; }
editor.setDocument(start && Array.isArray(start.objects) ? start : example());
refresh(editor.document());
