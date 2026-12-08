// Structure editor: materials and objects of a femtowave structure document (the format the FDTD solver reads).
// Shared with the femtowave package workspace; the FEM property fields of that version are not part of this page.
// Later objects win where they overlap, so the list order is the precedence order.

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

export function createEditor(container, { onChange, onSelect }) {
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

  function materialRow(name) {
    const spec = doc.materials[name];
    const used = doc.objects.some((o) => o.material === name);
    const kind = "eps" in spec ? "eps" : "file" in spec ? "file" : "drude";
    const optical = kind === "eps"
      ? numberInput(spec.eps, (v) => { doc.materials[name] = { eps: Math.max(1, v) }; changed(); }, name + " permittivity")
      : element("span", { className: "editor-note", textContent: kind === "file" ? "file: " + spec.file : "Drude" });
    const remove = element("button", { type: "button", textContent: "✕", title: used ? "Used by an object" : "Remove material",
      disabled: used });
    remove.addEventListener("click", () => { delete doc.materials[name]; changed(); });
    const labelled = (text, input) => element("label", { className: "inline" }, [text, input]);
    return element("div", { className: "material-row" }, [
      element("div", { className: "material-line" }, [
        element("span", { className: "material-name", textContent: name, title: name }),
        labelled("ε ", optical), remove]),
    ]);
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

    const newMaterial = element("input", { type: "text", placeholder: "new material name", id: "new-material" });
    const addMaterial = element("button", { type: "button", textContent: "Add material" });
    addMaterial.addEventListener("click", () => {
      const name = newMaterial.value.trim();
      if (name && !(name in doc.materials)) { doc.materials[name] = { eps: 1 }; changed(); }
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
      element("p", { className: "editor-note", textContent: "Relative permittivity ε of each material (constant, ≥ 1)." }),
      ...Object.keys(doc.materials).map(materialRow),
      element("div", { className: "editor-add" }, [newMaterial, addMaterial]),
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
