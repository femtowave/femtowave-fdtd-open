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
      material.transparent = translucent;
      material.opacity = translucent ? item.userData.opacity : 1;
      material.depthTest = !translucent;
      material.depthWrite = !translucent;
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
    setModel, setView, setSection, setOverlay,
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
