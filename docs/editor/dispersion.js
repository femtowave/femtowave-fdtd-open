// Dispersive material files in the browser: evaluate eps(lambda) and check a file the way the repository's tools do.
// eps() follows tools/check_material_json.py (eps_of): the pole-residue pair sum, returned as its complex conjugate,
// so a passive material has Im(eps) > 0. checkMaterial() repeats the run wrapper's file rules
// (python/femtowave/run.py material_file) and the checker's band and spectrum passivity scans.

const C0 = 299792458.0;

/** Courant number the run wrapper uses for each scene (python/femtowave/run.py). */
export function courantFor(scene) {
  return scene === "pbc" ? 0.99 / Math.sqrt(3) : 0.5;
}

/** eps at wavelength lamNm as [re, im], project convention (Im > 0 = loss). */
export function eps(model, lamNm) {
  const w = 2 * Math.PI * C0 / (lamNm * 1e-9);
  if (model.model === "drude") {
    // eps_inf - wp^2 / (w^2 + i g w)
    const wp2 = model.omega_p_rad_s ** 2, dr = w * w, di = model.gamma_rad_s * w, d = dr * dr + di * di;
    return [model.eps_inf - wp2 * dr / d, wp2 * di / d];
  }
  let re = model.eps_inf, im = 0;
  for (const { a: [ar, ai], c: [cr, ci] } of model.poles) {
    // c / (jw - a) + conj(c) / (jw - conj(a))
    for (const [pr, pi, qr, qi] of [[cr, ci, -ar, w - ai], [cr, -ci, -ar, w + ai]]) {
      const d = qr * qr + qi * qi;
      re += (pr * qr + pi * qi) / d;
      im += (pi * qr - pr * qi) / d;
    }
  }
  return [re, -im];
}

/** Complex refractive index n + ik for eps = [re, im]. */
export function index([re, im]) {
  const m = Math.hypot(re, im);
  return [Math.sqrt((m + re) / 2), Math.sign(im || 1) * Math.sqrt(Math.max(0, (m - re) / 2))];
}

const finite = (x) => typeof x === "number" && Number.isFinite(x);
const pair = (p) => Array.isArray(p) && p.length === 2 && p.every(finite);

/** Format problems of a material file object (the wrapper's MATERIAL_MODEL rules), [] when well formed. */
export function formatProblems(m) {
  const out = [];
  if (!m || typeof m !== "object") return ["not a JSON object"];
  if (!(finite(m.eps_inf) && m.eps_inf > 0)) out.push("eps_inf must be a positive number");
  if (m.model === "drude") {
    for (const key of ["omega_p_rad_s", "gamma_rad_s"]) if (!(finite(m[key]) && m[key] > 0)) out.push(`${key} must be positive`);
  } else if (m.model === "pole_residue") {
    if (!["tidy3d", "project"].includes(m.convention)) out.push('convention must be "tidy3d" or "project"');
    if (!(Array.isArray(m.poles) && m.poles.length >= 1 && m.poles.length <= 8)) out.push("one to eight poles");
    else m.poles.forEach((p, i) => {
      if (!(p && Object.keys(p).join() === "a,c" && pair(p.a) && pair(p.c))) out.push(`pole ${i + 1}: needs a and c as [real, imag]`);
      else if (p.a[0] > 0) out.push(`pole ${i + 1}: Re(a) > 0 is a growing pole`);
    });
  } else {
    out.push('model must be "drude" or "pole_residue"');
  }
  const v = m.valid_nm;
  if (!(Array.isArray(v) && v.length === 2 && v.every(finite) && v[0] > 0 && v[0] < v[1])) {
    out.push("valid_nm (the fit interval [min, max] in nm) is required by the run wrapper; enter it in “Edit poles…”");
  }
  return out;
}

/**
 * Checks for one run: band = [lmin, lmax] in nm, scene for the Courant number.
 * Returns { bad: [...], warn: [...], nMax } where bad blocks a run input and nMax is the largest Re(n) in the band.
 */
export function checkMaterial(m, band, scene) {
  const bad = formatProblems(m), warn = [];
  if (bad.length) return { bad, warn, nMax: 1 };
  const [lo, hi] = band;
  if (!(m.valid_nm[0] <= lo && hi <= m.valid_nm[1])) {
    bad.push(`fit interval ${m.valid_nm[0]}–${m.valid_nm[1]} nm does not cover λ ${lo}–${hi} nm`);
  }
  const s = courantFor(scene);
  if (m.eps_inf < 3 * s * s) bad.push(`eps_inf ${m.eps_inf.toPrecision(6)} is below ${(3 * s * s).toPrecision(5)}, ` +
    `the time-step bound for this scene (Courant ${s.toFixed(4)})`);
  // [1] of tools/check_material_json.py: Im(eps) > 0 across the band, 0.5 nm steps.
  let worst = Infinity, at = lo, nMax = 0;
  for (let l = lo; l <= hi; l += 0.5) {
    const e = eps(m, l);
    if (e[1] < worst) { worst = e[1]; at = l; }
    nMax = Math.max(nMax, index(e)[0]);
  }
  if (!(worst > 0)) bad.push(`Im(ε) = ${worst.toPrecision(3)} at ${at.toFixed(1)} nm: not lossy there (wrong sign or a gain medium)`);
  // [5]: passivity from 0.1 to 20 µm on a log grid.
  const n = 4000;
  let first = null, last = null;
  for (let k = 0; k <= n; k += 1) {
    const l = 100 * 200 ** (k / n);
    if (eps(m, l)[1] < 0) { first ??= l; last = l; }
  }
  if (first !== null) warn.push(`amplifies (Im ε < 0) from ${first.toFixed(0)} to ${last.toFixed(0)} nm, outside the band; ` +
    "a long or broadband run can gain energy");
  return { bad, warn, nMax: Math.max(1, nMax) };
}

/** Parse "3", "2.25", "3+1j", "3 - 0.2i" -> [re, im] or null. */
export function parseComplex(text) {
  const t = String(text).replace(/\s+/g, "").replace(/i$/, "j");
  if (/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t)) return [Number(t), 0];
  const m = t.match(/^([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)?([-+])((?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)?\*?j$/i);
  if (!m) return null;
  return [Number(m[1] ?? 0), (m[2] === "-" ? -1 : 1) * Number(m[3] ?? 1)];
}

/**
 * A Drude material file that equals eps0 = [re, im] (im > 0) exactly at lam0Nm, for a lossy value typed by the user.
 * eps(w) = eps_inf - wp^2 / (w^2 + i g w) with eps_inf = max(1, re + 1), so eps_inf - re > 0 and both wp and g are
 * real and positive: wp^2 = w0^2 |e|^2 / er and g = w0 im / er, with e = eps_inf - eps0 and er = eps_inf - re.
 * valid_nm is the interval around lam0 where Re and Im each stay within tol of the typed value (0.1-20 um scan),
 * rounded inwards.
 */
export function drudeFor([re, im], lam0Nm, tol = 0.05) {
  if (!(im > 0)) throw new Error("the imaginary part must be positive (loss)");
  const w0 = 2 * Math.PI * C0 / (lam0Nm * 1e-9);
  const epsInf = Math.max(1, re + 1), er = epsInf - re;
  const model = { name: "", model: "drude", convention: "project", eps_inf: epsInf,
    omega_p_rad_s: Math.sqrt(w0 * w0 * (er * er + im * im) / er), gamma_rad_s: w0 * im / er };
  // Re and Im each within tol: |Re - re| <= tol |re| (|eps0| when re = 0) and |Im - im| <= tol im.
  const reScale = Math.abs(re) || Math.hypot(re, im);
  const off = (l) => { const e = eps(model, l); return Math.max(Math.abs(e[0] - re) / reScale, Math.abs(e[1] - im) / im); };
  let lo = lam0Nm, hi = lam0Nm;
  while (lo > 100 && off(lo / 1.001) <= tol) lo /= 1.001;
  while (hi < 20000 && off(hi * 1.001) <= tol) hi *= 1.001;
  model.valid_nm = [Math.ceil(lo), Math.floor(hi)];
  return model;
}
