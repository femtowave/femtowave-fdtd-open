#!/usr/bin/env python3
"""NU-G1a gates N0a and N0b (docs/mesh.md), run by .github/ci/mesh_checks.sh.

    mesh_compare.py CXX_BINARY WORKDIR [--seed S]

Draws random region sets (seeded), writes them in the SPEC format of tools/mesh_builder.py, builds them with the C++
header (CXX_BINARY build SPEC) and with the Python twin, and checks
  N0a  every set the C++ builder accepts: the twin gives the same primal spacings bit for bit, and the same dual
       spacings; every set it refuses: the twin refuses with the same code. At least 40 accepted and 10 refused sets.
  N0b  on every accepted set (from the C++ output, checked here independently of both builders): every neighbour ratio
       <= r (1e-9 relative, the virtual coarse cells outside the axis included); every region covered by cells of at
       most its h (1e-9 relative); keep-coarse ranges exactly coarse; snapped faces on mesh lines (1e-12 of the axis
       length); total length = the requested extent (1e-12 relative); the dual spacing = the mean of its two primal
       spacings, bit for bit.
Exit 0 when every check passes, 1 otherwise.
"""
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import mesh_builder as twin  # noqa: E402

N_VALID, N_INVALID = 40, 10


def draw(rng, k):
    """One random axis. Mostly valid layouts; some deliberately invalid ones."""
    C = rng.choice([0.02, 0.025, 0.04, 0.05, 0.08])
    r = rng.choice([1.05, 1.1, 1.15, 1.2, 2 ** 0.25, 1.25, 1.3])
    ncoarse = rng.randint(60, 240)
    start = rng.choice([0.0, -ncoarse * C / 2, 1.5])
    end = start + ncoarse * C
    spec = {"start": start, "end": end, "coarse": C, "ratio": r, "regions": [], "keep": []}
    pml = rng.randint(6, 14) * C
    if rng.random() < 0.6:
        spec["keep"] = [{"lo": start, "hi": start + pml, "what": "CPML_lo"}, {"lo": end - pml, "hi": end, "what": "CPML_hi"}]
    nreg = rng.randint(1, 4)
    for i in range(nreg):
        h = C / rng.choice([1.5, 2, 3, 4, 5, 8])
        # on the coarse lattice half of the time, so that gaps are whole coarse cells
        lo = start + (rng.randint(int(0.2 * ncoarse), int(0.75 * ncoarse)) * C if rng.random() < 0.5
                      else rng.uniform(0.2, 0.75) * (end - start))
        L = rng.choice([rng.randint(1, 12) * h, rng.uniform(0.02, 0.6)])
        spec["regions"].append({"lo": lo, "hi": min(lo + L, end), "h": h, "snap": rng.random() < 0.3, "name": "g%d" % i})
    bad = rng.random()
    if bad < 0.08:
        spec["ratio"] = rng.choice([1.0, 1.31, 1.5])
    elif bad < 0.14:
        spec["regions"][0]["h"] = rng.choice([0.0, -C, 1.5 * C])
    elif bad < 0.18:
        spec["regions"][0]["hi"] = end + C
    elif bad < 0.22 and spec["keep"]:
        spec["regions"][0]["lo"] = start + pml / 2
    return spec


def write_spec(cases, path):
    with open(path, "w") as f:
        for name, s in cases:
            f.write("case %s\naxis %s %s %s %s\n" % (name, s["start"].hex(), s["end"].hex(), s["coarse"].hex(), s["ratio"].hex()))
            for g in s["regions"]:
                f.write("region %s %s %s %d %s\n" % (g["lo"].hex(), g["hi"].hex(), g["h"].hex(), int(g["snap"]), g["name"]))
            for kc in s["keep"]:
                f.write("keep %s %s %s\n" % (kc["lo"].hex(), kc["hi"].hex(), kc["what"]))
            f.write("end\n")


def parse_out(text):
    out, cur = {}, None
    for line in text.splitlines():
        w = line.split()
        if w[0] == "case":
            cur = w[1]
            out[cur] = {"status": w[2], "code": w[3] if w[2] == "err" else None}
        elif w[0] in ("dH", "dE"):
            out[cur][w[0]] = [float.fromhex(t) for t in w[1:]]
    return out


def invariants(s, dH, dE):
    """List of N0b violations on one accepted layout."""
    bad = []
    C, r, n = s["coarse"], s["ratio"], len(dH)
    L = s["end"] - s["start"]
    seq = [C] + dH + [C]
    for k in range(1, len(seq)):
        q = max(seq[k] / seq[k - 1], seq[k - 1] / seq[k])
        if q > r * (1 + 1e-9):
            bad.append("ratio %.12g at cell %d" % (q, k - 1))
            break
    x = [s["start"]]
    for v in dH:
        x.append(x[-1] + v)
    if abs((x[-1] - x[0]) - L) > 1e-12 * abs(L):
        bad.append("length %r vs %r" % (x[-1] - x[0], L))
    tol = 1e-10 * abs(L)
    for g in s["regions"]:
        if not (g["h"] < C * (1.0 - 1e-12)):
            continue
        for k in range(n):
            if x[k] < g["hi"] - tol and x[k + 1] > g["lo"] + tol and dH[k] > g["h"] * (1 + 1e-9):
                bad.append("region %s cell %d is %r > h %r" % (g["name"], k, dH[k], g["h"]))
                break
        if g["snap"]:
            for face in (g["lo"], g["hi"]):
                if min(abs(xi - face) for xi in x) > 1e-12 * abs(L):
                    bad.append("snapped face %r of %s not on a mesh line" % (face, g["name"]))
    for kc in s["keep"]:
        for k in range(n):
            if x[k] < kc["hi"] - 1e-9 * C and x[k + 1] > kc["lo"] + 1e-9 * C and dH[k] != C:
                bad.append("keep range %s cell %d is %r" % (kc["what"], k, dH[k]))
                break
    if len(dE) != n - 1 or any(dE[k - 1] != 0.5 * (dH[k - 1] + dH[k]) for k in range(1, n)):
        bad.append("dual spacing is not the mean of its two primal spacings")
    return bad


def main():
    exe, work = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 20261003
    rng = random.Random(seed)
    os.makedirs(work, exist_ok=True)
    cases = [("c%04d" % k, draw(rng, k)) for k in range(1000)]
    spec_path = os.path.join(work, "random.spec")
    write_spec(cases, spec_path)
    cxx = parse_out(subprocess.run([exe, "build", spec_path], check=True, capture_output=True, text=True).stdout)
    fails, nval, ninv, codes = [], 0, 0, {}
    for name, s in cases:
        c = cxx[name]
        try:
            t = twin.build_axis(s)
            tcode = None
        except twin.MeshError as e:
            t, tcode = None, e.code
        if c["status"] == "ok":
            nval += 1
            if t is None:
                fails.append("N0a %s: C++ accepts, twin refuses (%s)" % (name, tcode))
                continue
            if t["dH"] != c["dH"]:
                k = next((i for i in range(min(len(t["dH"]), len(c["dH"]))) if t["dH"][i] != c["dH"][i]), None)
                fails.append("N0a %s: primal spacings differ (n %d vs %d, first at %s)" % (name, len(c["dH"]), len(t["dH"]), k))
                continue
            if t["dE"][1:] != c["dE"]:
                fails.append("N0a %s: dual spacings differ" % name)
            for b in invariants(s, c["dH"], c["dE"]):
                fails.append("N0b %s: %s" % (name, b))
        else:
            ninv += 1
            codes[c["code"]] = codes.get(c["code"], 0) + 1
            if tcode != c["code"]:
                fails.append("N0a %s: C++ refuses (%s), twin %s" % (name, c["code"], "accepts" if tcode is None else "refuses (%s)" % tcode))
    print("random sets (seed %d): %d accepted, %d refused (%s)" % (seed, nval, ninv, ", ".join("%s %d" % kv for kv in sorted(codes.items()))))
    if nval < N_VALID:
        fails.append("only %d accepted sets (need %d)" % (nval, N_VALID))
    if ninv < N_INVALID:
        fails.append("only %d refused sets (need %d)" % (ninv, N_INVALID))
    for f in fails[:20]:
        print("  FAIL " + f)
    if len(fails) > 20:
        print("  ... %d more" % (len(fails) - 20))
    print("%s: N0a/N0b, %d failures" % ("FAIL" if fails else "PASS", len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
