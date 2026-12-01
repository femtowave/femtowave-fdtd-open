#!/usr/bin/env python3
"""Geometry audit checker (item B1): mirror symmetry of every structure, on the physical Yee sample positions.

The scenes write their index layout with FDTD_GEOM_AUDIT=<file.json> (no GPU needed; format in src/geom_audit.hpp).
This tool turns the indices into physical positions, in cells, with the per-component Yee offsets declared in the
file (position = index + offset), and checks per axis the mirror identity

    x_a(i) + x_a(i') = 2 x_c

for every paired structure (low face vs high face, left vs right absorber profile, ...) and for every structure that
must be symmetric on its own (update ranges, material maps, correction lists, ...). H values that a monitor averages
over two neighbouring cells sit at the mean of the two positions; entries sharing a "colocate" key must sit at the
same positions (E on a flux face and its averaged H partner).

    geom_audit.py check  AUDIT.json                    table + exit 1 on an asymmetry not on the allowed list
    geom_audit.py compare FULL.json HALF.json           a symmetry-plane run (FDTD_SYM_X/Y) against the full grid:
                                                        on the plane axis, every hi-side / self structure of HALF must
                                                        sit at the same distance from the centre as in FULL
    geom_audit.py selftest                              the checker on hand-made inputs (must pass and must bite)

Axes where a symmetry plane replaces the low half (sym = 1) are "n/a" in check (use compare for them). Periodic axes
are compared modulo the period.

Graded grids (open space, FDTD_NU_FINE_NM; the dump has "axes"): every position is taken from the solver's own node
tables instead of index + offset. Per axis, "E" lists the integer nodes 0..N+1 and "H" the half nodes 0..N+1 (nm,
relative to the scatterer centre, so the mirror centre is 0); a Yee offset 0 selects E, 0.5 selects H; indices outside
the tables (the 1-D line's absorbing ends) continue with the coarse spacing. Positions are compared on a 1e-6 nm grid. A structure that is asymmetric by design, or a known finding, is listed in ALLOWED
below (printed on every run); it is reported but does not fail the check.
"""
import json
import sys
from fractions import Fraction as F

AXES = ("x", "y", "z")

# Structures allowed to be asymmetric: (scene, group) -> (kind, reason). Printed on every run; every entry here is also
# described in B1_REPORT.md. "design" = one-sided or asymmetric on purpose; "finding" = found by this audit, reported,
# not fixed (a physics change is out of scope of the audit).
ALLOWED = {
    ("openspace", "dpw.leak.Ex"): ("design", "DPW leak probe region: lo = pml+1, hi = N-pml-1 on every axis (diagnostic only)"),
    ("openspace", "dpw.leak.Ez"): ("design", "DPW leak probe region: lo = pml+1, hi = N-pml-1 on every axis (diagnostic only)"),
    ("openspace", "dpw.leak.Ey"): ("design", "DPW leak probe region: lo = pml+1, hi = N-pml-1 on every axis (diagnostic only)"),
    ("openspace", "line1d.source"): ("design", "hard source Hyinc[4]: the core frame always propagates along +z"),
    ("pbc", "line1d.source"): ("design", "hard source Hyinc[kf_src]: the incident wave enters from low z"),
    ("openspace", "volmon.face.Ez"): ("finding", "FDTD_VOLMON=face samples Ez/Ey on the Ex face index range; only Ex is compared (self-check)"),
    ("openspace", "volmon.face.Ey"): ("finding", "FDTD_VOLMON=face samples Ez/Ey on the Ex face index range; only Ex is compared (self-check)"),
    ("openspace", "volmon.vol.Ex"): ("finding", "FDTD_VOLMON=vol box is (int)c-R..(int)c+R in index space for every component"),
    ("openspace", "volmon.vol.Ez"): ("finding", "FDTD_VOLMON=vol box is (int)c-R..(int)c+R in index space for every component"),
    ("openspace", "volmon.vol.Ey"): ("finding", "FDTD_VOLMON=vol box is (int)c-R..(int)c+R in index space for every component"),
    ("pbc", "line1d.pml.H"): ("finding", "pbc_endpoint_zeroing (source.hpp): sig_h_right(1) = 0 has no mirror on the left end"),
    ("pbc", "tfsf.Hy.z"): ("finding", "second TF/SF plane inj_hi = Nz+1-inj_lo is one cell off the mirror of inj_lo (inactive: use_bottom_tfsf = 0)"),
    ("pbc", "tfsf.Ex.z"): ("finding", "second TF/SF plane inj_hi = Nz+1-inj_lo is one cell off the mirror of inj_lo (inactive: use_bottom_tfsf = 0)"),
    ("pbc", "tfsf.Hy.z.inc"): ("finding", "second TF/SF plane inj_hi = Nz+1-inj_lo is one cell off the mirror of inj_lo (inactive: use_bottom_tfsf = 0)"),
    ("pbc", "tfsf.Ex.z.inc"): ("finding", "second TF/SF plane inj_hi = Nz+1-inj_lo is one cell off the mirror of inj_lo (inactive: use_bottom_tfsf = 0)"),
}


# Features that Grid::from refuses together with FDTD_SYM_X / FDTD_SYM_Y (FDTD_VOLMON, FDTD_INCIDENT_DIR): compare
# skips them, their half-grid indices are never used.
REFUSED_WITH_PLANE = ("volmon.", "dpw.")


class Audit:
    def __init__(self, d):
        self.d = d
        self.scene = d["scene"]
        self.yee = {c: [None if v is None else F(v).limit_denominator(64) for v in o] for c, o in d["yee"].items()}
        self.centre = {a: F(d["centre"][a]).limit_denominator(64) for a in AXES}
        self.sym = {a: int(d["sym"][a]) for a in AXES}
        self.period = {a: int(d["period"][a]) for a in AXES}
        self.tab = d.get("axes")            # graded grid: node positions (nm) relative to the centre
        if self.tab is not None:
            self.coarse = float(d["graded"]["coarse_nm"])
            self.centre = {a: F(0) for a in AXES}

    def off(self, comp, a):
        return self.yee[comp][AXES.index(a)]

    @staticmethod
    def quant(p):
        """a position in nm on the 1e-6 nm grid (exact Fraction; quant(-p) == -quant(p))"""
        return F(int(round(p * 1e6)), 10 ** 6)

    def tpos(self, a, o, n):
        """graded grid: float position (nm) of node n of family o (0 = integer / E, 1/2 = half / H) on axis a"""
        t = self.tab[a]["E" if o == 0 else "H"]
        if o not in (0, F(1, 2)):
            raise ValueError("graded audit: Yee offset %s is neither 0 nor 1/2" % o)
        if n < 0:
            return t[0] - (0 - n) * self.coarse
        if n >= len(t):
            return t[-1] + (n - len(t) + 1) * self.coarse
        return t[n]

    def p1(self, comp, a, n):
        """position of node n of component comp along a: index + offset (cells), or the graded table (nm)"""
        o = self.off(comp, a)
        if self.tab is None:
            return F(n) + o
        return self.quant(self.tpos(a, o, n))

    def c_of(self, e, a):
        ab = e.get("about") or {}
        return F(ab[a]).limit_denominator(64) if a in ab else self.centre[a]

    def pos(self, e, a):
        """Physical positions of entry e along axis a (None if the component has no position on a)."""
        o = self.off(e["comp"], a)
        if o is None:
            return None
        lo, hi = e[a]
        if self.tab is not None:
            if a in e.get("avg", []):
                return frozenset([self.quant(0.5 * (self.tpos(a, o, lo) + self.tpos(a, o, hi)))])
            return frozenset(self.quant(self.tpos(a, o, n)) for n in range(lo, hi + 1))
        if a in e.get("avg", []):
            return frozenset([F(lo + hi, 2) + o])
        return frozenset(F(n) + o for n in range(lo, hi + 1))

    def norm(self, a, p):
        P = self.period[a]
        return p % P if P else p

    def mirror(self, a, c, s):
        return frozenset(self.norm(a, 2 * c - p) for p in s)

    def nset(self, a, s):
        return frozenset(self.norm(a, p) for p in s)


def fmt_set(s):
    if not s:
        return "{}"
    v = sorted(s)
    return "[%s..%s] (%d)" % (float(v[0]), float(v[-1]), len(v)) if len(v) > 1 else str(float(v[0]))


def check(d):
    """Returns rows [(group, {axis: status}, note)] and the list of failing groups."""
    A = Audit(d)
    rows, fails = [], []

    def add(group, st, note=""):
        rows.append((group, st, note))
        if any(v.startswith("NO") for v in st.values()):
            fails.append(group)

    # ---- samples: pairs, self, one-sided ----
    groups = {}
    for e in d["samples"]:
        groups.setdefault(e["group"], []).append(e)
    for g, es in groups.items():
        sides = {e["side"] for e in es}
        st, notes = {}, []
        if sides & {"lo", "hi"}:
            lo = [e for e in es if e["side"] == "lo"]
            hi = [e for e in es if e["side"] == "hi"]
            nrm = es[0]["normal"]
            for a in AXES:
                ref = (lo or hi)[0]
                if A.off(ref["comp"], a) is None:
                    st[a] = "-"
                    continue
                if A.sym[a]:
                    st[a] = "n/a (plane)"
                    continue
                c = A.c_of(ref, a)
                if a == nrm:
                    if not lo or not hi:
                        st[a] = "NO: no %s partner" % ("hi" if lo else "lo")
                        continue
                    sl, sh = A.nset(a, A.pos(lo[0], a)), A.nset(a, A.pos(hi[0], a))
                    ml = A.mirror(a, c, sl)
                    if ml == sh:
                        st[a] = "yes"
                    else:
                        st[a] = "NO"
                        d_ = float(min(sh) - min(ml)) if ml and sh else 0.0
                        notes.append("%s: lo mirrored %s vs hi %s (hi - mirror(lo) = %+g cells)" % (a, fmt_set(ml), fmt_set(sh), d_))
                else:
                    ok, why = True, []
                    for e in lo + hi:
                        s = A.nset(a, A.pos(e, a))
                        if A.mirror(a, c, s) != s:
                            ok = False
                            why.append("%s %s about %s" % (e["side"], fmt_set(s), float(c)))
                    if lo and hi and A.nset(a, A.pos(lo[0], a)) != A.nset(a, A.pos(hi[0], a)):
                        ok = False
                        why.append("lo and hi extents differ")
                    st[a] = "yes" if ok else "NO"
                    if not ok:
                        notes.append("%s: %s" % (a, "; ".join(why)))
        elif sides <= {"self", "onesided"}:
            e = es[0]
            for a in AXES:
                if A.off(e["comp"], a) is None:
                    st[a] = "-"
                elif e["side"] == "onesided" and a == e["normal"]:
                    st[a] = "one-sided"
                elif A.sym[a]:
                    st[a] = "n/a (plane)"
                else:
                    c = A.c_of(e, a)
                    s = A.nset(a, A.pos(e, a))
                    m = A.mirror(a, c, s)
                    if m == s:
                        st[a] = "yes"
                    else:
                        st[a] = "NO"
                        notes.append("%s: %s, mirror about %s is %s" % (a, fmt_set(s), float(c), fmt_set(m)))
        else:
            continue
        add(g, st, "; ".join(notes))

    # ---- colocation: E on a face and the averaged H of the same face ----
    colo = {}
    for e in d["samples"]:
        if e.get("colocate"):
            colo.setdefault(e["colocate"], []).append(e)
    for k, es in sorted(colo.items()):
        st, notes = {}, []
        for a in AXES:
            sets = [(e["name"], A.nset(a, A.pos(e, a))) for e in es if A.off(e["comp"], a) is not None]
            if len(sets) < 2:
                st[a] = "-"
                continue
            if all(s == sets[0][1] for _, s in sets):
                st[a] = "yes"
            else:
                st[a] = "NO"
                notes.append("%s: " % a + ", ".join("%s %s" % (n, fmt_set(s)) for n, s in sets))
        add("colocate:" + k, st, "; ".join(notes))

    # ---- profiles (CPML, 1D-line PML): value at p on the lo side == value at the mirror of p on the hi side ----
    prof = {}
    for p in d["profiles"]:
        prof.setdefault(p["group"], {})[p["side"]] = p
    for g, pr in prof.items():
        ref = pr.get("lo") or pr.get("hi")
        a = ref["axis"]
        st = {b: "-" for b in AXES}
        note = ""
        lo, hi = pr.get("lo", {"samples": []}), pr.get("hi", {"samples": []})
        if A.sym[a]:
            st[a] = "n/a (plane)"
        else:
            c = A.c_of(ref, a)
            ml = {2 * c - A.p1(ref["comp"], a, n): v for n, v in lo["samples"]}
            mh = {A.p1(ref["comp"], a, n): v for n, v in hi["samples"]}
            bad = [p_ for p_ in set(ml) | set(mh) if p_ not in ml or p_ not in mh or abs(ml[p_] - mh[p_]) > 1e-12 * max(1.0, abs(ml[p_]))]
            if not ml and not mh:
                st[a] = "-"
            elif not bad:
                st[a] = "yes"
            else:
                st[a] = "NO"
                b = sorted(bad)[:3]
                note = "%s: %d mismatching positions, e.g. " % (a, len(bad)) + ", ".join(
                    "%s: mirror(lo)=%s hi=%s" % (float(p_), ml.get(p_), mh.get(p_)) for p_ in b)
        add("profile:" + g, st, note)

    # ---- point lists (material maps, DPW surface lists): invariant under the mirror of each axis ----
    for p in d["points"]:
        comp = p["comp"]
        pts = p["points"]
        st, notes = {}, []
        for a in AXES:
            ia = AXES.index(a)
            if A.sym[a]:
                st[a] = "n/a (plane)"
                continue
            c = A.centre[a]
            key = set()
            for q in pts:
                t = list(q)
                t[ia] = A.norm(a, A.p1(comp, a, q[ia]))
                key.add(tuple(t))
            mir = set()
            for t in key:
                u = list(t)
                u[ia] = A.norm(a, 2 * c - t[ia])
                mir.add(tuple(u))
            if mir == key:
                st[a] = "yes"
            else:
                st[a] = "NO"
                notes.append("%s: %d of %d points have no mirror image" % (a, len(mir - key), len(key)))
        add("points:" + p["group"] + " (%d)" % len(pts), st, "; ".join(notes))
    return rows, fails


def base_group(g):
    for pre in ("profile:", "colocate:", "points:"):
        if g.startswith(pre):
            g = g[len(pre):]
    return g.split(" (")[0]


def print_allowed(scene):
    print("Allowed asymmetric structures (reported, never fail the check):")
    for (sc, g), (kind, why) in sorted(ALLOWED.items()):
        if sc == scene:
            print("  %-22s %-8s %s" % (g, kind, why))


def cmd_check(path):
    d = json.load(open(path))
    rows, fails = check(d)
    scene = d["scene"]
    print("geometry audit: %s  scene=%s  N=(%s,%s,%s)  centre=(%s,%s,%s)  sym=(%s,%s)  period=(%s,%s)%s" % (
        path, scene, d["N"]["x"], d["N"]["y"], d["N"]["z"], d["centre"]["x"], d["centre"]["y"], d["centre"]["z"],
        d["sym"]["x"], d["sym"]["y"], d["period"]["x"], d["period"]["y"], "  AUDIT_BUG" if d.get("audit_bug") else ""))
    if "axes" in d:
        g = d["graded"]
        print("graded grid: positions from the solver's node tables (nm from the centre): fine %g nm, coarse %g nm, "
              "ratio %g, %d fine + %d ramp cells each side of the centre, %d coarse cells per end"
              % (g["fine_nm"], g["coarse_nm"], g["ratio"], g["q"], g["m"], g["C"]))
    print("%-34s %-12s %-12s %-12s %s" % ("structure", "x", "y", "z", "note"))
    hard, allowed = [], []
    for g, st, note in rows:
        bad = any(v.startswith("NO") for v in st.values())
        mark = ""
        if bad:
            key = (scene, base_group(g))
            if key in ALLOWED:
                mark = "  [allowed: %s]" % ALLOWED[key][0]
                allowed.append(g)
            else:
                mark = "  [FAIL]"
                hard.append(g)
        print("%-34s %-12s %-12s %-12s %s%s" % (g, st["x"][:12], st["y"][:12], st["z"][:12], note, mark))
    print()
    print_allowed(scene)
    print()
    print("%d structures checked, %d asymmetric on the allowed list, %d failing" % (len(rows), len(allowed), len(hard)))
    for g in hard:
        print("  FAIL", g)
    return 1 if hard else 0


def cmd_compare(full_path, half_path):
    """Symmetry-plane run against the full grid, on the plane axes of HALF (distance from the centre)."""
    Fd, Hd = json.load(open(full_path)), json.load(open(half_path))
    AF, AH = Audit(Fd), Audit(Hd)
    axes = [a for a in AXES if AH.sym[a] and not AF.sym[a]]
    if not axes:
        print("compare: HALF has no symmetry plane that FULL lacks")
        return 2
    bad = 0
    fs = {e["name"]: e for e in Fd["samples"]}
    print("compare %s (full) vs %s (plane on %s): distance from the centre on the plane axis" % (full_path, half_path, ",".join(axes)))
    n = 0
    skipped = set()
    for e in Hd["samples"]:
        if e["name"].startswith(REFUSED_WITH_PLANE):
            skipped.add(e["group"])
            continue
        if (e["side"] == "lo" and e["normal"] in axes) or e["name"] not in fs:
            continue
        f = fs[e["name"]]
        for a in axes:
            if AH.off(e["comp"], a) is None:
                continue
            h = frozenset(p - AH.c_of(e, a) for p in AH.pos(e, a))
            full = frozenset(p - AF.c_of(f, a) for p in AF.pos(f, a))
            if e["side"] in ("hi", "onesided") and a == e["normal"]:
                ok = h == full
            else:   # a structure that spans the centre: the half grid holds its non-negative part
                ok = frozenset(p for p in h if p > 0) == frozenset(p for p in full if p > 0) and all(p >= 0 for p in h)
            n += 1
            if not ok:
                bad += 1
                print("  NO  %-28s %s: half %s  full %s" % (e["name"], a, fmt_set(h), fmt_set(full)))
    for p in Hd["profiles"]:
        if p["side"] != "hi" or p["axis"] not in axes:
            continue
        q = [x for x in Fd["profiles"] if x["name"] == p["name"]]
        if not q:
            continue
        a = p["axis"]
        oh, of = AH.off(p["comp"], a), AF.off(q[0]["comp"], a)
        h = {F(i) + oh - AH.c_of(p, a): v for i, v in p["samples"]}
        f = {F(i) + of - AF.c_of(q[0], a): v for i, v in q[0]["samples"]}
        n += 1
        if h != f:
            bad += 1
            print("  NO  profile %-20s %s differs" % (p["name"], a))
    for p in Hd["points"]:
        q = [x for x in Fd["points"] if x["name"] == p["name"]]
        if p["name"].startswith(REFUSED_WITH_PLANE):
            skipped.add(p["group"])
            continue
        if not q:
            continue
        for a in axes:
            ia = AXES.index(a)
            def rel(A_, pts, comp):
                out = set()
                for t in pts:
                    u = list(t)
                    u[ia] = F(t[ia]) + A_.off(comp, a) - A_.centre[a]
                    for b in AXES:   # the other axes relative to their own centre too
                        if b != a:
                            ib = AXES.index(b)
                            u[ib] = F(t[ib]) + A_.off(comp, b) - A_.centre[b]
                    out.add(tuple(u))
                return out
            pos_all = lambda t: all(t[AXES.index(b)] > 0 for b in axes)   # the part both runs hold
            h = {t for t in rel(AH, p["points"], p["comp"]) if pos_all(t)}
            f = {t for t in rel(AF, q[0]["points"], q[0]["comp"]) if pos_all(t)}
            n += 1
            if h != f:
                bad += 1
                print("  NO  points %-20s %s: %d half vs %d full points" % (p["name"], a, len(h), len(f)))
    if skipped:
        print("  skipped (the solver refuses these features with a symmetry plane): %s" % ", ".join(sorted(skipped)))
    print("compare: %d comparisons, %d mismatching" % (n, bad))
    return 1 if bad else 0


def selftest():
    base = {"scene": "selftest", "N": {"x": 10, "y": 10, "z": 10}, "centre": {"x": 6, "y": 6, "z": 6},
            "sym": {"x": 0, "y": 0, "z": 0}, "period": {"x": 0, "y": 0, "z": 0},
            "yee": {"Ex": [0.5, 0, 0], "Hy": [0.5, 0, 0.5], "Et": [0, 0, 0]}, "profiles": [], "points": []}

    def run(samples, profiles=(), points=()):
        d = dict(base, samples=list(samples), profiles=list(profiles), points=list(points))
        return check(d)[1]

    def s(name, group, side, normal, comp, x, y, z, avg=(), colocate=None):
        e = {"name": name, "group": group, "side": side, "normal": normal, "comp": comp, "x": x, "y": y, "z": z, "avg": list(avg)}
        if colocate:
            e["colocate"] = colocate
        return e
    ok = True
    # Ex faces at z = 3 and 9 about 6, x range 1..10 -> positions 1.5..10.5 about 6: symmetric
    good = [s("f.lo", "f", "lo", "z", "Ex", [1, 10], [2, 10], [3, 3]), s("f.hi", "f", "hi", "z", "Ex", [1, 10], [2, 10], [9, 9])]
    ok &= run(good) == []
    ok &= run([good[0], dict(good[1], z=[10, 10])]) == ["f"]                           # hi face one cell off
    ok &= run([s("u", "u", "self", "", "Ex", [2, 10], [2, 10], [2, 10])]) == ["u"]       # x positions 2.5..10.5
    # averaged H on the face must sit at the E position
    colo = [s("e", "e", "lo", "z", "Ex", [1, 10], [2, 10], [3, 3], colocate="k"), s("e2", "e", "hi", "z", "Ex", [1, 10], [2, 10], [9, 9]),
            s("h", "h", "lo", "z", "Hy", [1, 10], [2, 10], [2, 3], avg=["z"], colocate="k"), s("h2", "h", "hi", "z", "Hy", [1, 10], [2, 10], [8, 9], avg=["z"])]
    ok &= run(colo) == []
    ok &= run(colo[:2] + [dict(colo[2], z=[3, 4]), dict(colo[3], z=[7, 8])]) == ["colocate:k"]   # H pair symmetric, off E
    prof = [{"name": "p.lo", "group": "p", "side": "lo", "axis": "z", "comp": "Et", "samples": [[2, 0.5], [3, 0.25]]},
            {"name": "p.hi", "group": "p", "side": "hi", "axis": "z", "comp": "Et", "samples": [[10, 0.5], [9, 0.25]]}]
    ok &= run([], prof) == []
    ok &= run([], [prof[0], dict(prof[1], samples=[[10, 0.5], [9, 0.3]])]) == ["profile:p"]
    pts = [{"name": "m", "group": "m", "comp": "Ex", "points": [[5, 6, 6, 1], [6, 6, 6, 1]]}]
    ok &= run([], [], pts) == []
    ok &= run([], [], [dict(pts[0], points=[[5, 6, 6, 1], [6, 6, 6, 2]])]) == ["points:m (2)"]
    # graded grid: positions from node tables (dH = 2 2 1 1 2 2 about the centre node 3 of a 4-cell axis)
    tab = {"E": [-5.0, -3.0, -1.0, 0.0, 1.0, 3.0], "H": [-4.0, -2.0, -0.5, 0.5, 2.0, 4.0]}
    gbase = dict(base, N={"x": 4, "y": 4, "z": 4}, centre={"x": 3, "y": 3, "z": 3},
                 axes={a: tab for a in AXES}, graded={"coarse_nm": 2.0, "fine_nm": 1.0, "ratio": 1.2, "q": 1, "m": 0, "C": 2})
    def grun(samples, axes=None):
        d = dict(gbase, samples=list(samples), profiles=[], points=[])
        if axes is not None:
            d["axes"] = axes
        return check(d)[1]
    gf = [s("g.lo", "g", "lo", "z", "Ex", [1, 4], [1, 5], [1, 1]), s("g.hi", "g", "hi", "z", "Ex", [1, 4], [1, 5], [5, 5])]
    ok &= grun(gf) == []                                                                # symmetric positions
    ok &= grun([gf[0], dict(gf[1], x=[0, 4])]) == ["g"]                                  # half nodes 0..4: not symmetric
    bad_tab = {"E": tab["E"], "H": [-4.0, -2.0, -0.5, 0.5, 2.1, 4.0]}                     # one H position moved
    ok &= grun(gf, {a: (bad_tab if a == "x" else tab) for a in AXES}) == ["g"]
    ok &= grun([s("gl", "gl", "self", "", "Hy", [1, 4], [2, 4], [-1, 6])]) == []         # beyond the table: coarse steps
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main(argv):
    if len(argv) >= 3 and argv[1] == "check":
        return cmd_check(argv[2])
    if len(argv) >= 4 and argv[1] == "compare":
        return cmd_compare(argv[2], argv[3])
    if len(argv) >= 2 and argv[1] == "selftest":
        return selftest()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
