// Structure editor: materials and objects of a femtowave structure document (the format the FDTD solver reads).
// Shared with the femtowave package workspace; the FEM property fields of that version are not part of this page.
// Later objects win where they overlap, so the list order is the precedence order.
// Material files chosen or loaded here are kept in doc._files (path -> file object); that key is not written to
// structure.json, and the files go into the zip next to it.

import { LIBRARY } from "./library.js";
import { checkMaterial, drudeFor, eps, formatProblems, index, parseComplex } from "./dispersion.js";

const SHAPES = {
  box: { label: "Box", fields: [["center", "Centre x y z", 3], ["size", "Size x y z", 3]] },
  sphere: { label: "Sphere", fields: [["center", "Centre x y z", 3], ["radius", "Radius", 1]] },
  cylinder: { label: "Cylinder", fields: [["center", "Centre x y z", 3], ["radius", "Radius", 1], ["height", "Height", 1]] },
  ellipsoid: { label: "Ellipsoid", fields: [["center", "Centre x y z", 3], ["semi_axes", "Semi-axes x y z", 3]] },
  polygon: { label: "Polygon prism", fields: [["z", "z from / to", 2]] },
};
const AXES = ["x", "y", "z"];

function element(tag, props = {}, children = []) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function numberInput(value, onChange, label) {
  const input = element("input", { type: "number", step: "any", value: String(value) });
  input.setAttribute("aria-label", label);
  input.addEventListener("change", () => {
    if (input.value !== "" && Number.isFinite(input.valueAsNumber)) onChange(input.valueAsNumber);
  });
  return input;
}

export function blankStructure(units = "um") {
  return { femtowave_structure: 1, units, materials: {}, objects: [] };
}

function uniqueName(existing, base) {
  let k = 1;
  while (existing.has(base + k)) k += 1;
  return base + k;
}

function scaleFor(doc) {
  // A typical length for new objects: a quarter of the largest current dimension, else 100 nm.
  let extent = 0;
  for (const o of doc.objects) {
    for (const key of ["size", "semi_axes"]) if (o[key]) extent = Math.max(extent, ...o[key].map(Math.abs));
    for (const key of ["radius", "height"]) if (o[key]) extent = Math.max(extent, o[key]);
  }
  // Empty document: 100 nm, written in the document's unit.
  return extent ? Number((extent / 4).toPrecision(2)) : (doc.units === "um" ? 0.1 : 100);
}

export function newObject(doc, shape, material) {
  const s = scaleFor(doc);
  const names = new Set(doc.objects.map((o) => o.name));
  const base = { name: uniqueName(names, shape), shape, material };
  if (shape === "box") return { ...base, center: [0, 0, 0], size: [2 * s, 2 * s, s] };
  if (shape === "sphere") return { ...base, center: [0, 0, 0], radius: s };
  if (shape === "cylinder") return { ...base, center: [0, 0, 0], radius: s, height: 2 * s, axis: "z" };
  if (shape === "ellipsoid") return { ...base, center: [0, 0, 0], semi_axes: [s, s, s / 2] };
  return { ...base, vertices: [[-s, -s], [s, -s], [0, s]], z: [0, s] };
}

export function createEditor(container, { onChange, onSelect, runSettings }) {
  let doc = blankStructure();
  let open = null;
  const history = [];
  let snapshot = JSON.stringify(doc);

  function changed() {
    // Every edit is undoable: keep the document as it was before this edit.
    history.push(snapshot);
    if (history.length > 200) history.shift();
    snapshot = JSON.stringify(doc);
    render();
    onChange(doc);
  }

  const notices = {};          // material name -> message shown under its row until the next edit of that row
  let materialSelect = "eps";  // model chosen for the next new material
  const pending = {};          // material name -> { z: [re, im] of eps, lam0 } while a lossy value awaits its model
  const entryMode = {};        // material name -> "eps" or "n" (how the value is typed)

  function storeFile(path, model) {
    doc._files ??= {};
    doc._files[path] = model;
  }

  function loadFile(onModel) {
    const input = element("input", { type: "file", accept: ".json,application/json" });
    input.addEventListener("change", async () => {
      const file = input.files[0];
      if (!file) return;
      let model;
      try { model = JSON.parse(await file.text()); } catch (error) { onModel(null, `${file.name}: ${error.message}`); return; }
      // A missing fit interval is accepted here: it is entered in "Edit poles…" and the run check asks for it.
      const problems = formatProblems(model).filter((t) => !t.startsWith("valid_nm"));
      onModel(problems.length ? null : model, problems.length ? `${file.name}: ${problems.join("; ")}` : "", file.name);
    });
    input.click();
  }

  function modelOptions(select, current) {
    select.append(new Option("Constant ε", "eps", false, current === "eps"));
    for (const item of LIBRARY) {
      select.append(new Option(`${item.label} · ${item.poles} poles · ${item.model.valid_nm.join("–")} nm`, "lib:" + item.id,
        false, current === "lib:" + item.id));
    }
    select.append(new Option("Load material file…", "load"));
  }

  function setModel(name, value, select) {
    delete notices[name];
    if (value === "eps") { doc.materials[name] = { eps: 1 }; changed(); return; }
    if (value.startsWith("lib:")) {
      const item = LIBRARY.find((x) => "lib:" + x.id === value);
      storeFile(item.file, structuredClone(item.model));
      doc.materials[name] = { file: item.file };
      changed();
      return;
    }
    loadFile((model, error, fileName) => {
      if (!model) { notices[name] = error; render(); return; }
      // Keep the structure's own path when it stays inside the folder; otherwise (e.g. "../materials/x.json") the
      // file goes to materials/ next to structure.json, so the zip never writes outside its folder.
      const own = doc.materials[name]?.file;
      const safe = typeof own === "string" && !own.startsWith("/") && !own.split(/[\\/]/).includes("..") && !/^[A-Za-z]:/.test(own);
      let path = safe ? own : "materials/" + fileName.replace(/[^A-Za-z0-9._-]/g, "_");
      if (LIBRARY.some((x) => x.file === path)) path = path.replace("materials/", "materials/loaded_");
      storeFile(path, model);
      doc.materials[name] = { file: path };
      changed();
    });
    render();                                  // until a file is read, the row shows its current model
  }

  function materialRow(name) {
    const spec = doc.materials[name];
    const used = doc.objects.some((o) => o.material === name);
    const kind = "eps" in spec ? "eps" : "file" in spec ? "file" : "drude";
    const libItem = kind === "file" && LIBRARY.find((x) => x.file === spec.file);
    const select = element("select", { className: "material-model" });
    select.setAttribute("aria-label", name + " model");
    if (kind === "file" && !libItem) select.append(new Option("File: " + spec.file, "file", false, true));
    if (kind === "drude") select.append(new Option("Inline Drude (edit in the file)", "drude", false, true));
    modelOptions(select, kind === "eps" ? "eps" : libItem ? "lib:" + libItem.id : "");
    select.addEventListener("change", () => setModel(name, select.value, select));
    const remove = element("button", { type: "button", textContent: "✕", title: used ? "Used by an object" : "Remove material",
      disabled: used });
    remove.addEventListener("click", () => { delete doc.materials[name]; changed(); });
    const lines = [element("div", { className: "material-line" }, [
      element("span", { className: "material-name", textContent: name, title: name }), select, remove])];
    if (kind === "eps") {
      const mode = entryMode[name] || "eps";
      const shownValue = mode === "n" ? String(Number(Math.sqrt(spec.eps).toPrecision(8))) : String(spec.eps);
      const input = element("input", { type: "text", value: shownValue, inputMode: "decimal", placeholder: "2.25 or 3+0.1j" });
      input.setAttribute("aria-label", name + " permittivity");
      const how = element("select", { className: "entry-mode" });
      how.setAttribute("aria-label", name + " value type");
      how.append(new Option("ε = ε′ + jε″", "eps", false, mode === "eps"), new Option("n = n + jk", "n", false, mode === "n"));
      how.addEventListener("change", () => { entryMode[name] = how.value; render(); });
      input.addEventListener("change", () => {
        const typed = parseComplex(input.value);
        delete notices[name]; delete pending[name];
        // n + jk -> eps = (n + jk)^2
        const z = typed && mode === "n" ? [typed[0] ** 2 - typed[1] ** 2, 2 * typed[0] * typed[1]] : typed;
        if (!z) notices[name] = `"${input.value}" is not a number; write, for example, 2.25 or 3+0.1j.`;
        else if (z[1] < 0) notices[name] = "A negative imaginary part means gain here (Im ε > 0 is loss); it is not accepted.";
        else if (z[1] > 0) {
          const s = runSettings();
          pending[name] = { z, lam0: Number(((s.wavelength_min_nm + s.wavelength_max_nm) / 2).toPrecision(4)) || 600 };
        } else if (z[0] < 1) {
          notices[name] = "A lossless ε below 1 cannot be a constant; add a small loss (for example 0.5+0.1j) or pick a fitted model.";
        } else { doc.materials[name] = { eps: z[0] }; changed(); return; }
        render();
        onChange(doc);   // the run checks block downloads while a lossy value waits for its model
      });
      lines.push(element("div", { className: "material-line sub" }, [how, input]));
      if (pending[name]) lines.push(lossyPanel(name));
    } else if (kind === "file") {
      const model = doc._files?.[spec.file];
      if (model) {
        const poles = model.model === "drude" ? "Drude" : `${model.poles.length} poles`;
        const band = Array.isArray(model.valid_nm) ? `fit ${model.valid_nm.join("–")} nm` : "no fit interval";
        const edit = element("button", { type: "button", textContent: model.model === "drude" ? "Edit model…" : "Edit poles…" });
        edit.addEventListener("click", () => editPoles(name));
        lines.push(element("div", { className: "material-line sub" }, [
          element("span", { className: "editor-note", textContent: `${model.name || spec.file} · ${poles} · ${band}`,
            title: libItem ? libItem.source : spec.file }), edit]));
      } else {
        const load = element("button", { type: "button", textContent: "Load file…" });
        load.addEventListener("click", () => setModel(name, "load", select));
        lines.push(element("div", { className: "material-line sub" }, [
          element("span", { className: "editor-note", textContent: `${spec.file} is not loaded in this page` }), load]));
      }
    }
    if (notices[name]) lines.push(element("p", { className: "editor-note bad", textContent: notices[name] }));
    return element("div", { className: "material-row" }, lines);
  }

  function lossyPanel(name) {
    const p = pending[name];
    const [re, im] = p.z;
    let model;
    try { model = drudeFor(p.z, p.lam0); } catch (error) { return element("p", { className: "editor-note bad", textContent: error.message }); }
    const lam = element("input", { type: "number", step: "any", value: String(p.lam0) });
    lam.setAttribute("aria-label", name + " wavelength for the lossy value");
    lam.addEventListener("change", () => { if (lam.valueAsNumber > 0) { p.lam0 = lam.valueAsNumber; render(); } });
    const [a, b] = model.valid_nm;
    const rows = [a, p.lam0, b].map((l) => {
      const e = eps(model, l);
      return element("tr", {}, [l.toFixed(0), e[0].toFixed(3), e[1].toFixed(3)].map((t) => element("td", { textContent: t })));
    });
    const create = element("button", { type: "button", textContent: "Create model" });
    create.addEventListener("click", () => {
      const path = "materials/" + name.replace(/[^A-Za-z0-9._-]/g, "_") + "_lossy.json";
      model.name = name + "_lossy";
      model.note = `Drude model made in the femtowave web editor so that eps = ${re}${im >= 0 ? "+" : ""}${im}j at ${p.lam0} nm ` +
        `(exact there). valid_nm is where Re and Im each stay within 5 % of that value: ${a}-${b} nm.`;
      storeFile(path, model);
      doc.materials[name] = { file: path };
      delete pending[name];
      changed();
    });
    const cancel = element("button", { type: "button", textContent: "Cancel" });
    cancel.addEventListener("click", () => { delete pending[name]; render(); onChange(doc); });
    const realOnly = element("button", { type: "button", textContent: `Use Re ε = ${Number(re.toPrecision(6))} only`, disabled: !(re >= 1) });
    realOnly.addEventListener("click", () => { delete pending[name]; doc.materials[name] = { eps: Number(re.toPrecision(12)) }; changed(); });
    return element("div", { className: "lossy-panel" }, [
      element("p", { className: "editor-note" }, [`ε = ${re.toPrecision(4)} + ${im.toPrecision(4)}j has loss. The solver's constant ε is ` +
        "real, so the loss goes into a one-term Drude model that gives exactly this value at the wavelength below. " +
        `Re ε and Im ε each stay within 5 % of it from ${a} to ${b} nm; that interval becomes the model's fit interval ` +
        "(valid_nm), and runs outside it are blocked. A run accepts one dispersive material: with gold, silver or another " +
        "fitted model in use, keep only the real part instead."]),
      element("div", { className: "editor-field" }, [element("span", { textContent: "at λ (nm)" }), lam]),
      element("table", { className: "poles" }, [element("tr", {}, ["λ (nm)", "Re ε", "Im ε"].map((t) => element("th", { textContent: t }))), ...rows]),
      element("div", { className: "material-line" }, [create, realOnly, cancel]),
    ]);
  }

  function editPoles(name) {
    const path = doc.materials[name].file;
    const original = doc._files[path];
    const work = structuredClone(original);
    if (!Array.isArray(work.valid_nm)) work.valid_nm = [0, 0];
    const dialog = element("dialog", { className: "pole-dialog" });
    const body = element("div");
    const close = () => { dialog.close(); dialog.remove(); };
    function num(value, set, label) {
      // Shown to 10 significant digits; the stored value changes only when this field is edited.
      const shown = Math.abs(value) >= 1e6 ? value.toExponential(9) : String(value);
      const input = element("input", { type: "number", step: "any", value: shown });
      input.setAttribute("aria-label", label);
      input.addEventListener("change", () => { if (Number.isFinite(input.valueAsNumber)) { set(input.valueAsNumber); draw(); } });
      return input;
    }
    function draw() {
      const rows = [];
      if (work.model === "pole_residue") {
        work.poles.forEach((p, i) => {
          const del = element("button", { type: "button", textContent: "✕", title: "Remove pole", disabled: work.poles.length === 1 });
          del.addEventListener("click", () => { work.poles.splice(i, 1); draw(); });
          rows.push(element("tr", {}, [element("td", { textContent: String(i + 1) }),
            ...[["a", 0], ["a", 1], ["c", 0], ["c", 1]].map(([k, j]) => element("td", {}, [
              num(p[k][j], (v) => { p[k][j] = v; }, `pole ${i + 1} ${j ? "Im" : "Re"} ${k}`)])),
            element("td", {}, [del])]));
        });
      }
      const addPole = element("button", { type: "button", textContent: "Add pole", disabled: work.model !== "pole_residue" || work.poles.length >= 8 });
      addPole.addEventListener("click", () => { work.poles.push({ a: [-1e14, 1e15], c: [0, 0] }); draw(); });
      const settings = runSettings();
      const result = checkMaterial(work, [settings.wavelength_min_nm, settings.wavelength_max_nm], settings.scene);
      const [v0, v1] = work.valid_nm;
      const samples = v1 > v0 && v0 > 0 ? [0, 0.25, 0.5, 0.75, 1].map((t) => v0 + t * (v1 - v0)) : [];
      const table = samples.map((l) => {
        const e = eps(work, l), [n, k] = index(e);
        return element("tr", {}, [l.toFixed(0), e[0].toFixed(3), e[1].toFixed(3), n.toFixed(3), k.toFixed(3)]
          .map((t) => element("td", { textContent: t })));
      });
      const checks = element("ul", { className: "checks" }, [
        ...result.bad.map((t) => element("li", { className: "bad", textContent: t })),
        ...result.warn.map((t) => element("li", { className: "warn", textContent: t })),
        ...(result.bad.length || result.warn.length ? [] : [element("li", { textContent: "Checks pass for the current run settings." })]),
      ]);
      ok.disabled = formatProblems(work).length > 0;
      body.replaceChildren(
        element("h3", { textContent: `${name}: ${work.name || path}` }),
        element("p", { className: "editor-note", textContent: (work.note || "") +
          (work.model === "drude" ? " Drude: ε(ω) = ε∞ − ωp² / (ω² + iγω), Im ε > 0 for loss."
            : " Poles a and residues c in rad/s, [real, imaginary], convention " + (work.convention || "—") +
              ". Re(a) must be ≤ 0. ε(ω) = ε∞ + Σ [c/(iω − a) + c*/(iω − a*)], shown with Im ε > 0 for loss.") }),
        element("div", { className: "editor-field" }, [element("span", { textContent: "ε∞" }),
          num(work.eps_inf, (v) => { work.eps_inf = v; }, "eps_inf")]),
        element("div", { className: "editor-field" }, [element("span", { textContent: "Fit interval (nm)" }),
          num(v0, (v) => { work.valid_nm[0] = v; }, "fit interval min"), num(v1, (v) => { work.valid_nm[1] = v; }, "fit interval max")]),
        work.model === "pole_residue"
          ? element("table", { className: "poles" }, [element("tr", {}, ["#", "Re a", "Im a", "Re c", "Im c", ""]
            .map((t) => element("th", { textContent: t }))), ...rows])
          : element("div", {}, [
            element("div", { className: "editor-field" }, [element("span", { textContent: "ωp (rad/s)" }),
              num(work.omega_p_rad_s, (v) => { work.omega_p_rad_s = v; }, "omega_p")]),
            element("div", { className: "editor-field" }, [element("span", { textContent: "γ (rad/s)" }),
              num(work.gamma_rad_s, (v) => { work.gamma_rad_s = v; }, "gamma")])]),
        addPole,
        checks,
        element("table", { className: "poles" }, [element("tr", {}, ["λ (nm)", "Re ε", "Im ε", "n", "k"]
          .map((t) => element("th", { textContent: t }))), ...table]),
      );
    }
    const cancel = element("button", { type: "button", textContent: "Cancel" });
    cancel.addEventListener("click", close);
    const ok = element("button", { type: "button", className: "button primary", textContent: "OK" });
    ok.addEventListener("click", () => {
      if (JSON.stringify(work) !== JSON.stringify(original)) {
        let target = path;
        if (LIBRARY.some((x) => x.file === path)) {
          const base = (original.name || "material") + "_edited";
          target = `materials/${base}.json`;
          work.name = base;
          work.note = `Edited in the femtowave web editor from ${original.name}. ` + (original.note || "");
        }
        storeFile(target, work);
        doc.materials[name] = { file: target };
        changed();
      }
      close();
    });
    dialog.addEventListener("cancel", () => dialog.remove());
    // The buttons stay outside the redrawn part: removing a focused input fires its change event, which redraws
    // again while the outer redraw is still building, and nodes moved by that inner redraw would be lost.
    dialog.append(body, element("div", { className: "dialog-buttons" }, [cancel, ok]));
    document.body.append(dialog);
    draw();
    dialog.showModal();
  }

  function objectFields(o, index) {
    const rows = [];
    const shape = SHAPES[o.shape];
    if (!shape) return [element("p", { className: "editor-note", textContent: o.shape + " (edit in the file)" })];
    for (const [key, label, count] of shape.fields) {
      const values = count === 1 ? [o[key]] : o[key];
      const inputs = values.map((value, axis) => numberInput(value, (v) => {
        if (count === 1) o[key] = v; else o[key][axis] = v;
        changed();
      }, `${o.name} ${label} ${count === 1 ? "" : AXES[axis]}`));
      rows.push(element("div", { className: "editor-field" }, [element("span", { textContent: label }), ...inputs]));
    }
    if (o.shape === "cylinder") {
      const select = element("select");
      for (const axis of AXES) select.append(new Option("axis " + axis, axis, false, o.axis === axis));
      select.addEventListener("change", () => { o.axis = select.value; changed(); });
      rows.push(element("div", { className: "editor-field" }, [element("span", { textContent: "Axis" }), select]));
    }
    if (o.shape === "polygon") {
      const text = element("input", { type: "text", value: o.vertices.map((v) => v.join(", ")).join("; ") });
      text.setAttribute("aria-label", o.name + " vertices");
      text.addEventListener("change", () => {
        const vertices = text.value.split(";").map((pair) => pair.split(",").map(Number));
        if (vertices.length >= 3 && vertices.every((v) => v.length === 2 && v.every(Number.isFinite))) {
          o.vertices = vertices;
          if (o.layer) { delete o.layer; o.z = o.z || [0, 1]; }
          changed();
        }
      });
      rows.push(element("div", { className: "editor-field wide" }, [element("span", { textContent: "Vertices x, y; …" }), text]));
    }
    const count = o.repeat?.count ?? 1;
    const repeatInputs = [numberInput(count, (v) => {
      const n = Math.max(1, Math.round(v));
      if (n === 1) delete o.repeat; else o.repeat = { count: n, step: o.repeat?.step || [scaleFor(doc) * 2, 0, 0] };
      changed();
    }, o.name + " copies")];
    if (o.repeat) {
      o.repeat.step.forEach((value, axis) => repeatInputs.push(numberInput(value, (v) => {
        o.repeat.step[axis] = v; changed();
      }, o.name + " step " + AXES[axis])));
    }
    rows.push(element("div", { className: "editor-field" }, [
      element("span", { textContent: o.repeat ? "Copies (incl. this one), step x y z" : "Copies (incl. this one)" }), ...repeatInputs]));
    return rows;
  }

  function objectRow(o, index) {
    const select = element("select");
    for (const name of Object.keys(doc.materials)) select.append(new Option(name, name, false, o.material === name));
    // vacuum (ε = 1) is predefined by the format; it cuts holes without using a material slot of the run
    select.append(new Option("vacuum (hole)", "vacuum", false, o.material === "vacuum"));
    select.addEventListener("change", () => { o.material = select.value; changed(); });
    const nameInput = element("input", { type: "text", value: o.name, className: "object-name" });
    nameInput.setAttribute("aria-label", "Object name");
    nameInput.addEventListener("change", () => {
      const next = nameInput.value.trim();
      if (next && !doc.objects.some((other) => other !== o && other.name === next)) { o.name = next; changed(); }
      else nameInput.value = o.name;
    });
    const button = (text, title, action, disabled = false) => {
      const b = element("button", { type: "button", textContent: text, title, disabled });
      b.addEventListener("click", (event) => { event.stopPropagation(); action(); });
      return b;
    };
    const header = element("div", { className: "object-header" }, [
      button(open === o ? "▾" : "▸", "Edit", () => { open = open === o ? null : o; render(); onSelect?.(o.name); }),
      element("span", { className: "shape-tag", textContent: SHAPES[o.shape]?.label || o.shape }),
      nameInput, select,
      button("↑", "Earlier (lower precedence)", () => { doc.objects.splice(index - 1, 0, ...doc.objects.splice(index, 1)); changed(); }, index === 0),
      button("↓", "Later (wins overlaps)", () => { doc.objects.splice(index + 1, 0, ...doc.objects.splice(index, 1)); changed(); }, index === doc.objects.length - 1),
      button("⧉", "Duplicate", () => {
        const copy = structuredClone(o);
        copy.name = uniqueName(new Set(doc.objects.map((x) => x.name)), o.shape);
        doc.objects.splice(index + 1, 0, copy); open = copy; changed();
      }),
      button("✕", "Delete", () => { doc.objects.splice(index, 1); if (open === o) open = null; changed(); }),
    ]);
    const row = element("div", { className: "object-row" + (open === o ? " open" : "") }, [header]);
    if (open === o) row.append(element("div", { className: "object-fields" }, objectFields(o, index)));
    return row;
  }

  function render() {
    const units = element("select", { id: "structure-units" });
    for (const unit of ["nm", "um"]) units.append(new Option(unit === "um" ? "µm" : "nm", unit, false, doc.units === unit));
    units.addEventListener("change", () => {
      // Keep the physical size: convert every length to the new unit.
      const f = doc.units === "nm" && units.value === "um" ? 1e-3 : doc.units === "um" && units.value === "nm" ? 1e3 : 1;
      const scale = (v) => Number((v * f).toPrecision(12));
      for (const o of doc.objects) {
        for (const key of ["center", "size", "semi_axes", "z"]) if (Array.isArray(o[key])) o[key] = o[key].map(scale);
        for (const key of ["radius", "height"]) if (typeof o[key] === "number") o[key] = scale(o[key]);
        if (Array.isArray(o.vertices)) o.vertices = o.vertices.map((v) => v.map(scale));
        if (o.repeat) o.repeat.step = o.repeat.step.map(scale);
      }
      doc.units = units.value;
      changed();
    });

    const newMaterial = element("input", { type: "text", placeholder: "name", id: "new-material" });
    const newModel = element("select", { id: "new-material-model" });
    newModel.setAttribute("aria-label", "Model of the new material");
    modelOptions(newModel, materialSelect);
    newModel.lastChild.remove();               // "Load material file…" is offered on the row once it exists
    newModel.addEventListener("change", () => {
      materialSelect = newModel.value;
      const item = LIBRARY.find((x) => "lib:" + x.id === newModel.value);
      if (item && !newMaterial.value.trim()) newMaterial.value = item.id.split("_")[0];
    });
    const addMaterial = element("button", { type: "button", textContent: "Add material" });
    addMaterial.addEventListener("click", () => {
      const item = LIBRARY.find((x) => "lib:" + x.id === newModel.value);
      const name = newMaterial.value.trim() || (item ? item.id.split("_")[0] : "");
      if (!name || name in doc.materials || name === "vacuum") return;
      if (item) { storeFile(item.file, structuredClone(item.model)); doc.materials[name] = { file: item.file }; }
      else doc.materials[name] = { eps: 1 };
      changed();
    });

    const add = element("select", { id: "add-object" });
    add.append(new Option("Add object…", ""));
    for (const [shape, { label }] of Object.entries(SHAPES)) add.append(new Option(label, shape));
    add.disabled = Object.keys(doc.materials).length === 0;
    add.title = add.disabled ? "Add a material first" : "";
    add.addEventListener("change", () => {
      if (!add.value) return;
      const object = newObject(doc, add.value, Object.keys(doc.materials).at(-1));
      doc.objects.push(object);
      open = object;
      changed();
    });

    container.replaceChildren(
      element("div", { className: "editor-section" }, [
        element("div", { className: "editor-field" }, [element("span", { textContent: "Length unit" }), units]),
      ]),
      element("h3", { textContent: "Materials" }),
      element("p", { className: "editor-note" }, ["Type ε or n, with loss if needed (3+0.1j); a lossy value becomes a Drude model exact at the wavelength you give. ",
        "Or pick a fitted model from the list; “Edit poles…” opens it. Other materials or pole counts: fit one at ",
        element("a", { href: "https://fit.femtowave.org/", textContent: "fit.femtowave.org", target: "_blank", rel: "noopener" }),
        ", download its material file and choose “Load material file…”. ",
        "A run accepts one dispersive material (fitted or lossy) and two (periodic) or three (open space) constant ε values; ",
        "holes: give a later object the material “vacuum (hole)”."]),
      ...Object.keys(doc.materials).map(materialRow),
      element("div", { className: "editor-add" }, [newMaterial, newModel, addMaterial]),
      element("h3", { textContent: "Objects (later wins overlaps)" }),
      ...doc.objects.map(objectRow),
      element("div", { className: "editor-add" }, [add]),
    );
  }

  return {
    setDocument(next) {
      doc = next; open = null; history.length = 0; snapshot = JSON.stringify(doc); render();
    },
    canUndo: () => history.length > 0,
    pendingLossy: () => Object.keys(pending),
    undo() {
      if (!history.length) return;
      doc = JSON.parse(history.pop());
      snapshot = JSON.stringify(doc);
      open = null;
      render();
      onChange(doc);
    },
    document: () => doc,
    select(name) {
      const o = doc.objects.find((x) => x.name === name);
      if (o) { open = o; render(); container.querySelector(".object-row.open")?.scrollIntoView({ block: "nearest" }); }
    },
  };
}
