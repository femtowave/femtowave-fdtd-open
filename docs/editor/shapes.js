// Structure checks, preview shells and extents for the web structure editor. Lengths stay in the file's unit.
// The checks follow python/femtowave/structure.py (Structure.load); the solver's own check is authoritative.

const SHAPES = new Set(["box", "sphere", "cylinder", "ellipsoid", "polygon"]);

function finite(v) { return typeof v === "number" && Number.isFinite(v); }

export function copies(o) {
  const n = o.repeat?.count ?? 1;
  const step = o.repeat?.step ?? [0, 0, 0];
  const out = [];
  for (let c = 0; c < n; c += 1) out.push(step.map((s) => c * s));
  return out;                                      // offsets from the first copy
}

function polygonArea(v) {
  let a = 0;
  for (let k = 0; k < v.length; k += 1) {
    const [x0, y0] = v[k]; const [x1, y1] = v[(k + 1) % v.length];
    a += x0 * y1 - x1 * y0;
  }
  return a / 2;
}

function segmentsCross(p, q, r, s) {
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const d1 = cross(r, s, p), d2 = cross(r, s, q), d3 = cross(p, q, r), d4 = cross(p, q, s);
  return d1 * d2 < 0 && d3 * d4 < 0;
}

/** Problems that make the structure unusable (list of strings; empty = usable). */
export function check(doc) {
  const out = [];
  if (!["nm", "um"].includes(doc.units)) out.push('units must be "nm" or "um"');
  for (const [name, spec] of Object.entries(doc.materials)) {
    if ("eps" in spec && !(finite(spec.eps) && spec.eps >= 1)) out.push(`${name}: ε must be a number ≥ 1`);
  }
  if (!doc.objects.length) out.push("add at least one object");
  const names = new Set();
  for (const o of doc.objects) {
    const p = (msg) => out.push(`${o.name}: ${msg}`);
    if (names.has(o.name)) p("name used twice");
    names.add(o.name);
    if (!SHAPES.has(o.shape)) { p(`shape "${o.shape}" cannot be edited here`); continue; }
    if (o.material !== "vacuum" && !(o.material in doc.materials)) p(`material "${o.material}" is not defined`);
    const positive = (key, n) => {
      const v = n === 1 ? [o[key]] : o[key];
      if (!Array.isArray(v) || v.length !== n || !v.every((x) => finite(x) && x > 0)) p(`${key} must be positive`);
    };
    if (o.shape !== "polygon" && !(Array.isArray(o.center) && o.center.length === 3 && o.center.every(finite))) p("centre must be three numbers");
    if (o.shape === "box") positive("size", 3);
    if (o.shape === "sphere") positive("radius", 1);
    if (o.shape === "cylinder") { positive("radius", 1); positive("height", 1); }
    if (o.shape === "ellipsoid") positive("semi_axes", 3);
    if (o.shape === "polygon") {
      const v = o.vertices;
      if (!Array.isArray(o.z) || o.z.length !== 2 || !o.z.every(finite) || !(o.z[1] > o.z[0])) p("z from / to must increase");
      if (!Array.isArray(v) || v.length < 3 || !v.every((x) => x.length === 2 && x.every(finite))) p("needs at least three x, y vertices");
      else if (Math.abs(polygonArea(v)) === 0) p("polygon has zero area");
      else {
        for (let i = 0; i < v.length; i += 1) for (let j = i + 2; j < v.length; j += 1) {
          if (i === 0 && j === v.length - 1) continue;
          if (segmentsCross(v[i], v[(i + 1) % v.length], v[j], v[(j + 1) % v.length])) { p("polygon edges cross"); i = v.length; break; }
        }
      }
    }
    if (o.repeat && !(Number.isInteger(o.repeat.count) && o.repeat.count >= 1 && o.repeat.step.every(finite))) p("copies must be a whole number");
  }
  return out;
}

// ---- preview shells (outward-wound triangles, local coordinates) ----
function boxShell() {
  const points = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]];
  const quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
  return { points, triangles: quads.flatMap(([a, b, c, d]) => [[a, b, c], [a, c, d]]) };
}

function roundShell(shape) {
  const segments = 48;
  const angles = Array.from({ length: segments }, (_, k) => 2 * Math.PI * k / segments);
  const rings = shape === "sphere"
    ? Array.from({ length: 23 }, (_, k) => [Math.sin(Math.PI * (k + 1) / 24), -Math.cos(Math.PI * (k + 1) / 24)])
    : [[1, -1], [1, 1]];
  const points = rings.flatMap(([r, z]) => angles.map((a) => [r * Math.cos(a), r * Math.sin(a), z]));
  const bottom = points.length, top = points.length + 1;
  points.push([0, 0, -1], [0, 0, 1]);
  const triangles = [];
  for (let k = 0; k < segments; k += 1) {
    const f = (k + 1) % segments;
    triangles.push([bottom, f, k]);
    for (let ring = 0; ring < rings.length - 1; ring += 1) {
      const a = ring * segments + k, b = ring * segments + f;
      triangles.push([a, b, a + segments], [b, b + segments, a + segments]);
    }
    const last = (rings.length - 1) * segments;
    triangles.push([last + k, last + f, top]);
  }
  return { points, triangles };
}

function earClip(vertices) {
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  let order = vertices.map((_, k) => k);
  if (polygonArea(vertices) < 0) order.reverse();
  const triangles = [];
  while (order.length > 3) {
    let cut = false;
    for (let k = 0; k < order.length; k += 1) {
      const i = order[(k - 1 + order.length) % order.length], j = order[k], l = order[(k + 1) % order.length];
      const [a, b, c] = [vertices[i], vertices[j], vertices[l]];
      if (cross(a, b, c) <= 0) continue;
      if (order.some((m) => m !== i && m !== j && m !== l && cross(a, b, vertices[m]) >= 0
          && cross(b, c, vertices[m]) >= 0 && cross(c, a, vertices[m]) >= 0)) continue;
      triangles.push([i, j, l]); order.splice(k, 1); cut = true; break;
    }
    if (!cut) throw new Error("polygon is not simple");
  }
  triangles.push(order);
  return triangles;
}

function prismShell(outline, z0, z1) {
  const n = outline.length;
  const points = [...outline.map(([x, y]) => [x, y, z0]), ...outline.map(([x, y]) => [x, y, z1])];
  const cap = earClip(outline);
  const triangles = [...cap.map(([a, b, c]) => [a, c, b]), ...cap.map(([a, b, c]) => [a + n, b + n, c + n])];
  const ccw = polygonArea(outline) > 0;
  for (let k = 0; k < n; k += 1) {
    const [a, b] = ccw ? [k, (k + 1) % n] : [(k + 1) % n, k];
    triangles.push([a, b, b + n], [a, b + n, a + n]);
  }
  return { points, triangles };
}

/** Axis-aligned box of one copy: [[lo], [hi]] in file units. */
export function copyBox(o, offset) {
  if (o.shape === "polygon") {
    const xs = o.vertices.map((v) => v[0] + offset[0]), ys = o.vertices.map((v) => v[1] + offset[1]);
    return [[Math.min(...xs), Math.min(...ys), o.z[0] + offset[2]], [Math.max(...xs), Math.max(...ys), o.z[1] + offset[2]]];
  }
  let half;
  if (o.shape === "box") half = o.size.map((s) => s / 2);
  else if (o.shape === "sphere") half = [o.radius, o.radius, o.radius];
  else if (o.shape === "ellipsoid") half = o.semi_axes;
  else { half = [o.radius, o.radius, o.radius]; half["xyz".indexOf(o.axis)] = o.height / 2; }
  const c = o.center.map((v, a) => v + offset[a]);
  return [c.map((v, a) => v - half[a]), c.map((v, a) => v + half[a])];
}

/** Preview data for viewport.setModel: bounds and per-object vertices, triangles, copy offsets. */
export function preview(doc) {
  const lower = [Infinity, Infinity, Infinity], upper = [-Infinity, -Infinity, -Infinity];
  const objects = [];
  for (const o of doc.objects) {
    let shell, vertices, centres;
    const offsets = copies(o);
    if (o.shape === "polygon") {
      shell = prismShell(o.vertices, o.z[0], o.z[1]);
      vertices = shell.points;
      centres = offsets;
    } else {
      let scales = [1, 1, 1], axes = [0, 1, 2];
      if (o.shape === "box") { shell = boxShell(); scales = o.size.map((s) => s / 2); }
      else if (o.shape === "sphere") { shell = roundShell("sphere"); scales = [o.radius, o.radius, o.radius]; }
      else if (o.shape === "ellipsoid") { shell = roundShell("sphere"); scales = o.semi_axes; }
      else {
        shell = roundShell("cylinder");
        scales = [o.radius, o.radius, o.height / 2];
        axes = { x: [2, 0, 1], y: [1, 2, 0], z: [0, 1, 2] }[o.axis];
      }
      vertices = shell.points.map((pt) => axes.map((i) => pt[i] * scales[i]));
      centres = offsets.map((off) => o.center.map((v, a) => v + off[a]));
    }
    for (const off of offsets) {
      const [lo, hi] = copyBox(o, off);
      for (let a = 0; a < 3; a += 1) { lower[a] = Math.min(lower[a], lo[a]); upper[a] = Math.max(upper[a], hi[a]); }
    }
    objects.push({ name: o.name, material: o.material, shape: o.shape, vertices, triangles: shell.triangles, centres });
  }
  return { bounds: objects.length ? [lower, upper] : null, objects };
}

/**
 * Groups of object copies whose bounding boxes touch or overlap. More than one group means some part floats
 * free of the rest: a FEM model then needs supports on every part. Bounding boxes can touch when the shapes
 * do not (a sphere in a box corner), so one group is necessary, not sufficient, for a connected FEM body.
 */
export function touchingGroups(doc) {
  const boxes = [];
  for (const o of doc.objects) {
    copies(o).forEach((off, k) => boxes.push({ name: k ? `${o.name} (copy ${k + 1})` : o.name, box: copyBox(o, off) }));
  }
  const parent = boxes.map((_, k) => k);
  const find = (k) => (parent[k] === k ? k : (parent[k] = find(parent[k])));
  const span = Math.max(1e-30, ...boxes.flatMap((b) => b.box[1].map((v, a) => v - b.box[0][a])));
  const tol = 1e-9 * span;
  for (let i = 0; i < boxes.length; i += 1) for (let j = i + 1; j < boxes.length; j += 1) {
    const [a, b] = [boxes[i].box, boxes[j].box];
    if ([0, 1, 2].every((k) => a[0][k] <= b[1][k] + tol && b[0][k] <= a[1][k] + tol)) parent[find(i)] = find(j);
  }
  const groups = new Map();
  boxes.forEach((b, k) => { const r = find(k); if (!groups.has(r)) groups.set(r, new Set()); groups.get(r).add(b.name); });
  return [...groups.values()].map((s) => [...s]);
}

/** Largest distance of any object from the origin (file units): the solver's Object::reach rule. */
export function reach(doc) {
  let best = 0;
  for (const o of doc.objects) {
    for (const off of copies(o)) {
      if (o.shape === "polygon") {
        const zm = Math.max(Math.abs(o.z[0] + off[2]), Math.abs(o.z[1] + off[2]));
        for (const [x, y] of o.vertices) best = Math.max(best, Math.hypot(x + off[0], y + off[1], zm));
        continue;
      }
      const c = o.center.map((v, a) => v + off[a]);
      const d = Math.hypot(...c);
      if (o.shape === "sphere") best = Math.max(best, d + o.radius);
      else if (o.shape === "ellipsoid") best = Math.max(best, d + Math.max(...o.semi_axes));
      else {
        let h;
        if (o.shape === "box") h = o.size.map((s) => s / 2);
        else { h = [o.radius, o.radius, o.radius]; h["xyz".indexOf(o.axis)] = o.height / 2; }
        best = Math.max(best, Math.hypot(...c.map((v, a) => Math.abs(v) + h[a])));
      }
    }
  }
  return best;
}
