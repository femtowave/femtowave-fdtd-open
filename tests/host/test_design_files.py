#!/usr/bin/env python3
"""python/femtowave/design.py against src/design_region.hpp (docs/inverse_design_m1.md), without a GPU.

    test_design_files.py <design_files binary built from tests/host/design_files.cpp>

Checks (each prints ok / FAIL; the script exits 1 if any fails):
  A. files written by Python are read by the C++ reader with the same numbers (eps map sums, source list header)
  B. the source signal the kernel evaluates (C++ source_signal) equals the Python signal, and its running DFT
     (C++ running_dft, the solver's convention) equals the requested amplitudes to 1e-12 relative
  C. a region file written by C++ is read by Python with the header and every value intact
  D. snap_frequencies: nearest table entry; two requests on one entry are refused
  E. refusals: the reader rejects a design file with an unknown key, a region with hi < lo, an eps map with NaN,
     eps_bounds below 1; the Python writer rejects a map outside the bounds and a wrong shape
  F. reverse checks: a signal with one weight perturbed does not give the amplitudes (the DFT check can fail);
     a region file with one byte changed is not read back intact
"""
import json
import struct
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
import femtowave.design as fd  # noqa: E402

BIN = sys.argv[1]
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("  ok   " if ok else "  FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        fails += 1


def run(*args, stdin=None):
    r = subprocess.run([BIN] + [str(a) for a in args], input=stdin, capture_output=True, text=True)
    return r.returncode, r.stdout


rng = np.random.default_rng(20261105)
d = tempfile.mkdtemp()
c0 = 299792458.0
dt = 0.5 * 1e-9 / c0
nmax = 2500
lam = np.array([500e-9, 600e-9, 720e-9])
om = 2 * np.pi * c0 / lam
wmin, wmax = 2 * np.pi * c0 / 900e-9, 2 * np.pi * c0 / 300e-9
tau = 4.0 / (wmax - wmin)

# ---- A: Python writes, C++ reads ----
box = fd.Box(41, 44, 46, 48, 41, 45)
ex = 1.0 + 1.25 * rng.random(box.shape); ez = 1.0 + 1.25 * rng.random(box.shape); ey = 1.0 + 1.25 * rng.random(box.shape)
D = fd.Design([500.0, 600.0, 720.0]); D.region("design", box, "design_dft.bin"); D.region("probe", fd.Box(50, 52, 50, 52, 70, 72), "probe_dft.bin")
D.design_map("design", (ex, ez, ey), (1.0, 2.25))
samples = [("ex", 51, 51, 51), ("ey", 50, 52, 60), ("ez", 49, 50, 50)]
A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
info = fd.write_sources(os.path.join(d, "src.bin"), samples, A, om, dt, nmax, 4 * tau, tau)
info_dc = fd.write_sources(os.path.join(d, "src_dc.bin"), samples, A, om, dt, nmax, 4 * tau, tau, dc_free=False)
D.sources_file = "src.bin"; D.plane_wave = False
D.write(os.path.join(d, "design.json"))
rc, out = run("load", os.path.join(d, "design.json"))
check("A1 C++ reads the design file", rc == 0 and out.startswith("OK regions=2 freqs=3 design=0"), out.splitlines()[0] if out else "")
line = [l for l in out.splitlines() if l.startswith("epsmap")]
ok = False
if line:
    f = line[0].split()
    ok = (int(f[1]), int(f[2]), int(f[3])) == box.shape and abs(float(f[5]) - ex.sum()) < 1e-9 * abs(ex.sum()) and \
         abs(float(f[6]) - ez.sum()) < 1e-9 * abs(ez.sum()) and abs(float(f[7]) - ey.sum()) < 1e-9 * abs(ey.sum()) and \
         float(f[9]) == ex.flat[0] and float(f[11]) == ey.flat[-1]
check("A2 eps map shape, sums, first / last value identical in C++", ok, line[0] if line else "no epsmap line")
line = [l for l in out.splitlines() if l.startswith("sources")]
check("A3 source list header and first sample (K + 1 basis functions: the window first)", bool(line) and line[0] == "sources 3 K 4 nsteps %d first 0 51 51 51" % (nmax + 1), line[0] if line else "")
check("A4 plane_wave false and both regions listed", "plane_wave=0" in out and "region probe i 50 52 k 50 52 j 70 72 n 27" in out)

# ---- B: the signal and its DFT ----
smp, B, phi = fd.read_sources(os.path.join(d, "src.bin"))
sig = fd.source_signal(B, phi)
rc, out = run("signal", os.path.join(d, "src.bin"), 1, 0, 40, stdin="".join("%.17e %.17e\n" % (w, dt) for w in om))
vals = np.array([float(l.split()[3]) for l in out.splitlines() if l.startswith("s ")])
check("B1 C++ source_signal == Python signal (41 steps, source 1)", rc == 0 and vals.size == 41 and np.max(np.abs(vals - sig[1, :41])) <= 1e-15 * max(1.0, np.max(np.abs(sig))),
      "max diff %.2e" % (np.max(np.abs(vals - sig[1, :41])) if vals.size == 41 else -1))
dfts = np.array([complex(float(l.split()[2]), float(l.split()[3])) for l in out.splitlines() if l.startswith("dft ")])
scale = np.max(np.abs(A))
check("B2 C++ running DFT of the signal == requested amplitudes (1e-12 relative)", dfts.size == 3 and np.max(np.abs(dfts - A[1])) <= 1e-12 * scale,
      "max rel %.2e" % (np.max(np.abs(dfts - A[1])) / scale if dfts.size == 3 else -1))
check("B3 Python self-check of the solve", info["dft_rel_error"] <= 1e-12, "%.2e" % info["dft_rel_error"])
check("B4 the signal starts at zero (n = 0 unused) and is real", sig[:, 0].tolist() == [0.0, 0.0, 0.0] and np.isrealobj(sig))
check("B5 the time sum of every signal is zero (no net charge left on the edge)", float(np.max(np.abs(sig.sum(axis=1))) / np.max(np.abs(sig))) <= 1e-10,
      "%.2e" % (np.max(np.abs(sig.sum(axis=1))) / np.max(np.abs(sig))))
sig_dc = fd.source_signal(*fd.read_sources(os.path.join(d, "src_dc.bin"))[1:]) if os.path.exists(os.path.join(d, "src_dc.bin")) else None

# ---- C: region file written by C++, read by Python ----
rc, out = run("region", os.path.join(d, "reg.bin"))
R = fd.read_region(os.path.join(d, "reg.bin"))
q = np.arange(2 * 3 * 4 * 2, dtype=float)
ok = rc == 0 and R.box == fd.Box(10, 11, 20, 22, 30, 33) and R.nsteps_run == 1234 and (R.dx, R.dy, R.dz, R.dt) == (1e-9, 2e-9, 3e-9, 4e-18) and \
     R.centre == (51.0, 52.0, 53.0) and R.lambda_nm.tolist() == [500.0, 600.0] and R.nf_index.tolist() == [17, 25] and \
     np.array_equal(R.ex.reshape(-1), q - 1j * q) and np.array_equal(R.ez.reshape(-1), 2.0 * q + 0.5j) and np.array_equal(R.ey.reshape(-1), -1.0 + 0.25j * q)
check("C1 region file: header and every value intact across the languages", ok)
check("C2 the layout is (i, k, j, K) with the frequency fastest", R.ex[0, 0, 0, 1] == (1 - 1j) and R.ex[0, 0, 1, 0] == (2 - 2j) and R.ex[1, 0, 0, 0] == (24 - 24j))

# ---- D: snapping ----
rc, out = run("snap", stdin="500 601 300 900 \n")
check("D1 nearest table entries (300..900 nm, 50 points)", rc == 0 and out.strip() == "OK 17 26 1 50", out.strip())
rc, out = run("snap", stdin="500 498\n")
check("D2 two wavelengths on one entry are refused", rc == 1 and "same monitor frequency" in out, out.strip())

# ---- E2: source-file refusals of the C++ reader (version, short file, component range, duplicate sample) ----
raw = open(os.path.join(d, "src.bin"), "rb").read()
def src_refused(name, data, needle):
    pth = os.path.join(d, "bad_" + name + ".bin")
    open(pth, "wb").write(data)
    rc_, out_ = run("signal", pth, 0, 0, 1, stdin="")
    check("E2 " + name, rc_ == 1 and needle in out_, out_.strip()[:120])
src_refused("version", raw[:8] + struct.pack("<i", 2) + raw[12:], "version must be 1")
src_refused("short_file", raw[:-8], "shorter than its header")
nsrc_ = struct.unpack("<i", raw[12:16])[0]
src_refused("component_range", raw[:24] + struct.pack("<i", 3) + raw[28:], "component must be")
if nsrc_ >= 2:   # sample 1 made equal to sample 0 (16 bytes each, after the 24-byte header)
    src_refused("duplicate_sample", raw[:40] + raw[24:40] + raw[56:], "listed twice")
else:
    check("E2 duplicate_sample", False, "fixture has fewer than 2 sources")
try:
    fd.write_sources(os.path.join(d, "dup.bin"), [("ex", 51, 51, 51), ("ex", 51, 51, 51)], np.ones((2, len(om))), om, dt, 200, 50 * dt, 10 * dt)
    py_dup = False
except fd.DesignError:
    py_dup = True
check("E2 python refuses a duplicate source sample", py_dup)

# ---- E: refusals ----
def refused(name, obj, needle):
    p = os.path.join(d, name + ".json")
    with open(p, "w") as f:
        json.dump(obj, f)
    rc, out = run("load", p)
    check("E " + name, rc == 1 and needle in out, out.strip()[:120])

base = D.as_dict()
bad = json.loads(json.dumps(base)); bad["extra"] = 1; refused("unknown_key", bad, "unknown key")
bad = json.loads(json.dumps(base)); bad["regions"][0]["i"] = [44, 41]; refused("hi_lt_lo", bad, "hi < lo")
bad = json.loads(json.dumps(base)); bad["design"]["eps_bounds"] = [0.5, 2.0]; refused("bounds_below_1", bad, "eps_bounds")
bad = json.loads(json.dumps(base)); bad["design"]["region"] = "nowhere"; refused("unknown_region", bad, "not in regions")
bad = json.loads(json.dumps(base)); bad["regions"].append(dict(bad["regions"][0])); refused("duplicate_region", bad, "used twice")
nanmap = ex.copy(); nanmap.flat[3] = np.nan
try:
    fd.write_eps_map(os.path.join(d, "nan.bin"), nanmap, ez, ey); py_nan = False
except fd.DesignError:
    py_nan = True
check("E python refuses a NaN map", py_nan)
with open(os.path.join(d, "nan.bin"), "wb") as f:   # the same file written by hand: the C++ reader must refuse it too
    import struct
    f.write(fd.EPS_MAGIC); f.write(struct.pack("<5i", 1, *box.shape, 0)); f.write(nanmap.tobytes()); f.write(ez.tobytes()); f.write(ey.tobytes())
bad = json.loads(json.dumps(base)); bad["design"]["eps_map"] = "nan.bin"; refused("nan_map", bad, "NaN")
try:
    fd.Design([500.0]).region("r", box).design_map("r", (ex * 3, ez, ey), (1.0, 2.25)); py_bounds = False
except fd.DesignError:
    py_bounds = True
check("E python refuses a map outside eps_bounds", py_bounds)
try:
    fd.Design([500.0]).region("r", box).design_map("r", (ex[:2], ez, ey), (1.0, 10.0)); py_shape = False
except fd.DesignError:
    py_shape = True
check("E python refuses a map of the wrong shape", py_shape)

# ---- F: reverse checks ----
B2 = B.copy(); B2[1, 0] *= 1.001
sig2 = fd.source_signal(B2, phi)
check("F1 a perturbed weight is seen by the DFT check (relative error > 1e-6)", np.max(np.abs(fd.running_dft(sig2, om, dt)[1] - A[1])) / scale > 1e-6)
raw = bytearray(open(os.path.join(d, "reg.bin"), "rb").read()); raw[-5] ^= 0x40
with open(os.path.join(d, "reg2.bin"), "wb") as f:
    f.write(raw)
R2 = fd.read_region(os.path.join(d, "reg2.bin"))
check("F2 a changed byte in a region file is seen", not np.array_equal(R2.ey, R.ey))
check("F3 without the window term the time sum is not zero (the reverse of B5)", info_dc["dc_rel"] > 1.0, "%.2e" % info_dc["dc_rel"])

print("design file checks: %d failures" % fails)
sys.exit(1 if fails else 0)
