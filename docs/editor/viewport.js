import * as THREE from "three";
import { OrbitControls } from "./vendor/three-0.187.0/addons/controls/OrbitControls.js";

export const materials = {
  EMC: { label: "EMC", color: "#87aede", opacity: .23 },
  FR4: { label: "FR4 substrate", color: "#6caa97", opacity: .72 },
  Underfill: { label: "Underfill", color: "#e6b575", opacity: .52 },
  Silicon: { label: "Silicon die", color: "#a39bd1", opacity: .75 },
  Solder_60Sn40Pb: { label: "Solder", color: "#657f9f", opacity: .89 },
};

// Materials outside the package template (for example from FDTD structure files) take these in order.
const palette = ["#d98c6a", "#7fa7c9", "#a3c27a", "#c79bd1", "#e0c35a", "#6fbfb3", "#c98a9e", "#8f9fb5"];
const assigned = new Map();

export function styleFor(name) {
  if (materials[name]) return materials[name];
  if (name === "vacuum") return { label: "vacuum (hole)", color: "#2b3440", opacity: .25 };
  if (!assigned.has(name)) {
    assigned.set(name, { label: name, color: palette[assigned.size % palette.length], opacity: .6 });
  }
  return assigned.get(name);
}

const views = { iso: [1.15, -1.55, 1.05], top: [0, -1e-6, 1],
  front: [0, -1, 0], side: [1, 0, 0] };

export function createViewport(container, onSelect) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor("#edf3f7");
  renderer.localClippingEnabled = true;
  container.append(renderer.domElement);

  const scene = new THREE.Scene();
  const model = new THREE.Group();
  scene.add(model);
  scene.add(new THREE.HemisphereLight(0xfafeff, 0xa3b4c4, 2.05));
  const light = new THREE.DirectionalLight(0xffffff, 2.15);
  light.position.set(1, -2, 3);
  scene.add(light);
  const camera = new THREE.OrthographicCamera();
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minZoom = .18;
  controls.maxZoom = 30;

  const center = new THREE.Vector3();
  const clip = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  const ray = new THREE.Raycaster();
  let clipping = false;
  let fraction = .5;
  let translucent = true;
  let span = 30;
  let bounds;
  let selected;
  let grid;
  let overlay;
  let pointer;
  let activeView = "iso";
  let setup = null;            // THREE.Group of the FDTD setup overlay
  let setupBox = null;         // its domain box, for framing

  function resize() {
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (!width || !height) return;
    const aspect = width / height;
    const half = span * .73 / Math.min(1, aspect);
    camera.left = -half * aspect;
    camera.right = half * aspect;
    camera.top = half;
    camera.bottom = -half;
    // Relative clip distances: opened structure files can be nanometre-scale (spans near 1e-4 mm).
    camera.near = span * 1e-3;
    camera.far = span * 15;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
  }

  function setView(view) {
    const direction = new THREE.Vector3(...views[view]).normalize();
    camera.zoom = 1;
    activeView = view;
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(direction, span * 3);
    controls.update();
    camera.updateProjectionMatrix();
  }

  function updateDisplay() {
    const planes = clipping ? [clip] : [];
    for (const item of model.children) {
      const material = item.material;
      // A hole (vacuum) stays see-through so the material it removes from shows around it.
      const see = translucent || item.userData.material === "vacuum";
      material.transparent = see;
      material.opacity = see ? item.userData.opacity : 1;
      material.depthTest = !translucent;
      material.depthWrite = !see;
      material.clippingPlanes = planes;
      material.side = clipping ? THREE.DoubleSide : THREE.FrontSide;
      material.emissive.setHex(item.userData.name === selected ? 0x05796b : 0);
      material.emissiveIntensity = .55;
      material.needsUpdate = true;
    }
    if (overlay) {
      overlay.material.clippingPlanes = planes;
      overlay.material.depthTest = !translucent;
      overlay.material.needsUpdate = true;
    }
  }

  function remove(item) {
    item.parent.remove(item);
    item.geometry.dispose();
    item.material.dispose();
    item.dispose?.();
  }

  function setModel(data) {
    for (const item of [...model.children]) remove(item);
    const first = !bounds;
    bounds = data.bounds;
    const low = new THREE.Vector3(...bounds[0]);
    const high = new THREE.Vector3(...bounds[1]);
    if (setupBox) { low.min(new THREE.Vector3(...setupBox[0])); high.max(new THREE.Vector3(...setupBox[1])); }
    const extent = high.clone().sub(low);
    const nextSpan = Math.max(extent.x, extent.y, extent.z);
    center.copy(low).add(high).multiplyScalar(.5);
    if (first) span = nextSpan;
    for (const [index, object] of data.objects.entries()) {
      const style = styleFor(object.material);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(object.vertices.flat(), 3));
      geometry.setIndex(object.triangles.flat());
      geometry.computeVertexNormals();
      const material = new THREE.MeshStandardMaterial({
        color: style.color, roughness: .73, flatShading: object.shape === "box",
        forceSinglePass: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      });
      const item = new THREE.InstancedMesh(geometry, material, object.centres.length);
      const matrix = new THREE.Matrix4();
      object.centres.forEach((point, copy) => item.setMatrixAt(copy, matrix.makeTranslation(...point)));
      item.instanceMatrix.needsUpdate = true;
      item.renderOrder = index + 1;
      item.userData = { name: object.name, material: object.material, opacity: style.opacity,
        group: groupFor(object) };
      model.add(item);
    }
    if (grid) remove(grid);
    grid = new THREE.GridHelper(nextSpan * 4, 48, 0xc7d8e2, 0xdbe6ec);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = low.z - nextSpan * .035;
    grid.renderOrder = 0;
    grid.material.depthWrite = false;
    scene.add(grid);

    if (first || nextSpan > span * 1.5 || nextSpan < span / 1.5) {
      span = nextSpan;
      setView(activeView);
      resize();
    }
    setSection(clipping, fraction);
  }

  function setSection(enabled, value) {
    clipping = enabled;
    fraction = value;
    const min = bounds?.[0][1] ?? 0;
    const max = bounds?.[1][1] ?? 0;
    const offset = min + (max - min) * fraction;
    clip.constant = -offset;
    updateDisplay();
    return offset;
  }

  function setOverlay(triangles) {
    if (overlay) {
      remove(overlay);
      overlay = null;
    }
    if (!triangles?.length) return;
    const points = [];
    for (const [a, b, c] of triangles) points.push(...a, ...b, ...b, ...c, ...c, ...a);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
    overlay = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({
      color: 0x253f54, transparent: true, opacity: .5, depthWrite: false,
    }));
    overlay.renderOrder = 1000;
    scene.add(overlay);
    updateDisplay();
  }

  // ---- FDTD setup overlay: domain, boundary layers, periodic faces, source, monitors, axes ----
  function label(text, color, size) {
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    ctx.font = "600 44px sans-serif";
    canvas.width = Math.ceil(ctx.measureText(text).width) + 16;
    canvas.height = 60;
    ctx.font = "600 44px sans-serif";
    ctx.fillStyle = "rgba(255,255,255,.82)";
    ctx.beginPath(); ctx.roundRect(0, 0, canvas.width, canvas.height, 12); ctx.fill();
    ctx.fillStyle = color;
    ctx.fillText(text, 8, 46);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false, transparent: true }));
    sprite.scale.set(size * canvas.width / canvas.height, size, 1);
    sprite.renderOrder = 2000;
    return sprite;
  }
  function boxLines([lo, hi], color, dashed, opacity = 1) {
    const size = hi.map((v, a) => v - lo[a]);
    const geometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(...size));
    const material = dashed
      ? new THREE.LineDashedMaterial({ color, dashSize: Math.max(...size) / 40, gapSize: Math.max(...size) / 60, transparent: true, opacity })
      : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    const lines = new THREE.LineSegments(geometry, material);
    lines.position.set(...lo.map((v, a) => v + size[a] / 2));
    if (dashed) lines.computeLineDistances();
    return lines;
  }
  function slab([lo, hi], color, opacity) {
    const size = hi.map((v, a) => Math.max(v - lo[a], 1e-9));
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide }));
    mesh.position.set(...lo.map((v, a) => v + size[a] / 2));
    return mesh;
  }
  function zPlane(z, [lo, hi], color, opacity) {
    const plane = slab([[lo[0], lo[1], z], [hi[0], hi[1], z]], color, opacity);
    const group = new THREE.Group();
    group.add(plane, boxLines([[lo[0], lo[1], z], [hi[0], hi[1], z]], color, false, .9));
    return group;
  }
  function disposeTree(root) {
    root.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
  }
  function setSetup(layout) {
    if (setup) { scene.remove(setup); disposeTree(setup); setup = null; }
    setupBox = layout ? layout.domain : null;
    if (!layout) return;
    const g = new THREE.Group();
    const [lo, hi] = layout.domain;
    const size = Math.max(...hi.map((v, a) => v - lo[a]));
    const text = size / 26;
    const pad = text * .6;
    g.add(boxLines(layout.domain, 0x253f54, false, .9));
    // PML: shaded slabs between the domain box and the inner box on each open face
    const inner = layout.pml.inner;
    for (const face of layout.pml.faces) {
      const a = "xyz".indexOf(face);
      for (const side of [0, 1]) {
        const s0 = lo.slice(), s1 = hi.slice();
        if (side === 0) s1[a] = inner[0][a]; else s0[a] = inner[1][a];
        g.add(slab([s0, s1], 0xe08a2e, .035));
      }
    }
    g.add(boxLines(inner, 0xe08a2e, true, .9));
    const pmlLabel = label("PML", "#c46f12", text);
    pmlLabel.position.set((lo[0] + inner[0][0]) / 2, lo[1], (hi[2] + inner[1][2]) / 2);
    g.add(pmlLabel);
    // periodic faces: tinted planes on both sides of each periodic axis
    for (const face of layout.periodic) {
      const a = "xyz".indexOf(face);
      for (const v of [lo[a], hi[a]]) {
        const s0 = lo.slice(), s1 = hi.slice();
        s0[a] = v; s1[a] = v;
        g.add(slab([s0, s1], 0x2f7fc1, .08), boxLines([s0, s1], 0x2f7fc1, true, .8));
      }
      const tag = label("periodic " + face, "#2f7fc1", text);
      const p = [lo[0], lo[1], hi[2] + text]; p[a] = hi[a];
      tag.position.set(...p);
      g.add(tag);
    }
    if (layout.tfsfBox) {
      const t = layout.tfsfBox, f = layout.fluxBox;
      g.add(boxLines([[-t, -t, -t], [t, t, t]], 0x2e9e5b, true));
      const tag = label("TF/SF box", "#2e9e5b", text);
      tag.position.set(-t, -t, t);
      g.add(tag);
      g.add(boxLines([[-f, -f, -f], [f, f, f]], 0x7b4fb3, false, .8));
      const flux = label("flux / NTFF box", "#7b4fb3", text);
      flux.position.set(f, -f, -f);
      g.add(flux);
      const sphere = new THREE.LineSegments(new THREE.WireframeGeometry(new THREE.SphereGeometry(layout.sphere, 24, 12)),
        new THREE.LineBasicMaterial({ color: 0x7b4fb3, transparent: true, opacity: .18 }));
      g.add(sphere);
    }
    if (layout.objectRegion) {
      const [z0, z1] = layout.objectRegion;
      g.add(boxLines([[lo[0], lo[1], z0], [hi[0], hi[1], z1]], 0x8aa0b3, true, .6));
    }
    for (const plane of layout.planes) {
      // a TF/SF plane takes the TF/SF colour of the legend; other sources (mode source) stay red
      const tfsf = plane.kind === "source" && /TF\/SF/.test(plane.label);
      const css = tfsf ? "#2e9e5b" : plane.kind === "source" ? "#d0342c" : "#7b4fb3";
      g.add(zPlane(plane.z, [lo, hi], parseInt(css.slice(1), 16), plane.kind === "source" ? .12 : .1));
      const tag = label(plane.label, css, text);
      // source labels on the left of the domain, monitor labels on the right, just outside the box
      const w = tag.scale.x / 2 + pad;
      tag.position.set(plane.kind === "source" ? lo[0] - w : hi[0] + w, hi[1], plane.z);
      g.add(tag);
    }
    // source: red arrow for k (+z), shorter dark-red double arrow for E (x); both start on the plane where the solver
    // injects the wave (open space: the low-z face of the TF/SF box; periodic: the TF/SF plane)
    const len = Math.min((hi[2] - lo[2]) * .28, Math.max(hi[0] - lo[0], hi[1] - lo[1]) * .8);
    const start = new THREE.Vector3(0, 0, layout.source.z);
    g.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), start, len, 0xd0342c, len * .18, len * .09));
    const eLen = Math.min(len * .5, (hi[0] - lo[0]) * .3);
    for (const sign of [1, -1]) {
      g.add(new THREE.ArrowHelper(new THREE.Vector3(sign, 0, 0), start, eLen, 0x8b1a14, eLen * .25, eLen * .14));
    }
    const k = label("k (+z)", "#d0342c", text);
    k.position.set(k.scale.x / 2 + pad, 0, start.z + len);
    const e = label(layout.scene === "waveguide" ? "dominant E (x)" : "E (x)", "#8b1a14", text);
    e.position.set(-eLen * 1.25 - e.scale.x / 2, 0, start.z);   // left of the arrow: the flux/NTFF label sits on the right
    g.add(k, e);
    // axes at the lower corner
    const axisLen = size * .14;
    const origin = new THREE.Vector3(...lo);
    for (const [dir, name, color] of [[[1, 0, 0], "x", "#c0392b"], [[0, 1, 0], "y", "#27ae60"], [[0, 0, 1], "z", "#2c64c0"]]) {
      g.add(new THREE.ArrowHelper(new THREE.Vector3(...dir), origin, axisLen, new THREE.Color(color), axisLen * .2, axisLen * .1));
      const tag = label(name, color, text);
      tag.position.copy(origin).addScaledVector(new THREE.Vector3(...dir), axisLen * 1.2);
      g.add(tag);
    }
    g.traverse((o) => { o.renderOrder = Math.max(o.renderOrder, 900); });
    setup = g;
    scene.add(g);
  }

  renderer.domElement.addEventListener("pointerdown", (event) => {
    pointer = [event.clientX, event.clientY];
  });
  renderer.domElement.addEventListener("pointerup", (event) => {
    if (event.button !== 0 || !pointer ||
        Math.hypot(event.clientX - pointer[0], event.clientY - pointer[1]) > 4) return;
    const rect = renderer.domElement.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(
      2 * (event.clientX - rect.left) / rect.width - 1,
      1 - 2 * (event.clientY - rect.top) / rect.height,
    ), camera);
    const hits = ray.intersectObjects(model.children, false)
      .filter(({ object, point }) => object.visible && (!clipping || clip.distanceToPoint(point) >= 0));
    if (translucent) hits.sort((a, b) => b.object.renderOrder - a.object.renderOrder);
    const item = hits[0]?.object.userData;
    selected = item?.name;
    updateDisplay();
    onSelect(item?.group, item?.name);
  });

  setView("iso");
  new ResizeObserver(resize).observe(container);
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  return {
    setModel, setView, setSection, setOverlay, setSetup,
    setTranslucent(value) { translucent = value; updateDisplay(); },
    setHidden(names) {
      for (const item of model.children) item.visible = !names.has(item.userData.material);
    },
  };
}

function groupFor(object) {
  if (object.name.startsWith("fillet")) return "Mould compound";
  return {
    EMC: "Mould compound", FR4: "Substrate", Underfill: "Underfill",
    Silicon: "Silicon die", Solder_60Sn40Pb: "Solder bumps",
  }[object.material];
}
