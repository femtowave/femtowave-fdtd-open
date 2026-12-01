// CPU unit test of src/storage_frame.hpp (slot order (x, z, y) <-> physical (x, y, z), det(P) = -1).
// Host-only: g++ -std=c++17 -ffp-contract=off -I src tests/unit/storage_frame_test.cc  (run by .github/ci/cpu_checks.sh)
//
// What it checks:
//   1. to_physical / to_storage: the permutation itself and the round trip (also in place).
//   2. cross_storage against the textbook cross product in the physical frame (basis vectors and random vectors, exact).
//   3. outward normals of all six faces, and the NTFF surface-current terms J = n x H, M = -n x E of every face.
//   4. the polarisation basis (u, e, h = u x e) for several propagation directions, right-handed in the physical frame.
//   5. the hand-written forms that stay in src/scene_openspace.cu, re-typed here: the NTFF sign table as it stood before
//      the helper, the fixed-frame cut vectors, the solid-angle basis ph2, the pre-helper cross products, and the DPW
//      1D-lattice curl brackets of the device kernels k_dpw_H / k_dpw_E.
//   6. reverse test: a cross product without the det(P) sign must fail the same checks. The whole program is also built
//      with -DFDTD_STORAGE_FRAME_BUG_SIGN in CI, which must make it exit 1.
// Exit code: 0 pass, 1 fail.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "storage_frame.hpp"

namespace sf = fdtd::sframe;

static int g_fail = 0, g_n = 0;
static void check(bool ok, const char* what) {
    ++g_n;
    if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what); }
}
static bool eq3(const double a[3], const double b[3]) { return a[0] == b[0] && a[1] == b[1] && a[2] == b[2]; }
static bool near3(const double a[3], const double b[3], double tol) {
    return std::fabs(a[0] - b[0]) <= tol && std::fabs(a[1] - b[1]) <= tol && std::fabs(a[2] - b[2]) <= tol;
}
static double dot(const double a[3], const double b[3]) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

// deterministic pseudo-random numbers in [-1, 1)
static unsigned long long g_seed = 0x9E3779B97F4A7C15ull;
static double rnd() { g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull; return ((g_seed >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0; }

using CrossFn = void (*)(const double*, const double*, double*);
static void cross_storage_hdr(const double* a, const double* b, double* o) { sf::cross_storage(a, b, o); }
// deliberately wrong: the textbook formula on slot components, det(P) sign forgotten (the in-program reverse test)
static void cross_storage_wrong(const double* a, const double* b, double* o) {
    const double t[3] = {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
    o[0] = t[0]; o[1] = t[1]; o[2] = t[2];
}

// Cross-product checks through a given slot-order cross product; returns the number of failures.
static int cross_suite(CrossFn cs, bool quiet) {
    const int f0 = g_fail, n0 = g_n;
    const double ex[3] = {1, 0, 0}, ey[3] = {0, 1, 0}, ez[3] = {0, 0, 1};
    const double* E[3] = {ex, ey, ez};
    // e_a x e_b = e_c for (a, b, c) cyclic, through storage
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        double sa[3], sb[3], so[3], po[3];
        sf::to_storage(E[a], sa); sf::to_storage(E[b], sb); cs(sa, sb, so); sf::to_physical(so, po);
        char msg[96]; std::snprintf(msg, sizeof msg, "cross: e%c x e%c = e%c via storage", "xyz"[a], "xyz"[b], "xyz"[c]);
        if (!quiet) check(eq3(po, E[c]), msg); else { ++g_n; if (!eq3(po, E[c])) ++g_fail; }
    }
    // random vectors: exact agreement with the physical cross product (only exact negations separate the two forms)
    for (int t = 0; t < 1000; ++t) {
        double a[3] = {rnd(), rnd(), rnd()}, b[3] = {rnd(), rnd(), rnd()}, pc[3], sa[3], sb[3], so[3], po[3];
        sf::cross_physical(a, b, pc);
        sf::to_storage(a, sa); sf::to_storage(b, sb); cs(sa, sb, so); sf::to_physical(so, po);
        if (!quiet) check(eq3(po, pc), "cross: random vectors, storage == physical (exact)");
        else { ++g_n; if (!eq3(po, pc)) ++g_fail; }
    }
    const int nf = g_fail - f0;
    if (quiet) { g_fail = f0; g_n = n0; }   // the reverse run does not count toward the verdict
    return nf;
}

int main() {
    std::printf("storage_frame unit test (src/storage_frame.hpp)\n");
    // ---- 1. the permutation and the round trip ----
    {
        const double s[3] = {1.5, 2.5, 3.5}; double p[3], s2[3];
        sf::to_physical(s, p);
        const double want[3] = {1.5, 3.5, 2.5};   // slot (x, z, y) -> (x, y, z)
        check(eq3(p, want), "to_physical: slot (x, z, y) = (1.5, 2.5, 3.5) -> physical (1.5, 3.5, 2.5)");
        sf::to_storage(p, s2); check(eq3(s2, s), "round trip storage -> physical -> storage");
        double q[3] = {1.5, 2.5, 3.5}; sf::to_physical(q, q); check(eq3(q, want), "to_physical in place");
        sf::to_storage(q, q); check(eq3(q, s), "to_storage in place");
        for (int t = 0; t < 100; ++t) {
            double a[3] = {rnd(), rnd(), rnd()}, b[3], c[3];
            sf::to_storage(a, b); sf::to_physical(b, c); check(eq3(a, c), "round trip physical -> storage -> physical");
        }
        const int m[3] = {1, 2, 3}; int mp[3]; sf::to_physical(m, mp);
        check(mp[0] == 1 && mp[1] == 3 && mp[2] == 2, "to_physical<int>");
        for (int a = 0; a < 3; ++a) {
            check(sf::axis_of_slot(sf::slot_of_axis(a)) == a, "axis_of_slot(slot_of_axis(a)) == a");
            double e[3] = {0, 0, 0}, s3[3]; e[a] = 1; sf::to_storage(e, s3);
            check(s3[sf::slot_of_axis(a)] == 1.0, "slot_of_axis agrees with to_storage");
        }
        check(sf::slot_of_axis(sf::AXIS_X) == sf::SLOT_X && sf::slot_of_axis(sf::AXIS_Y) == sf::SLOT_Y
              && sf::slot_of_axis(sf::AXIS_Z) == sf::SLOT_Z && sf::SLOT_Z == 1 && sf::SLOT_Y == 2, "slot constants");
        // det(P) = -1: P e_x, P e_y, P e_z as columns
        double c0[3], c1[3], c2[3]; const double ex[3] = {1,0,0}, ey[3] = {0,1,0}, ez[3] = {0,0,1};
        sf::to_storage(ex, c0); sf::to_storage(ey, c1); sf::to_storage(ez, c2);
        double x[3]; sf::cross_physical(c0, c1, x);
        check(dot(x, c2) == (double)sf::PERM_DET && sf::PERM_DET == -1, "det(P) = -1");
    }
    // ---- 2. cross products ----
    cross_suite(cross_storage_hdr, false);
    {   // aliasing: o may be one of the inputs
        double a[3] = {0.3, -0.7, 0.2}, b[3] = {-0.1, 0.4, 0.9}, r[3];
        sf::cross_storage(a, b, r); sf::cross_storage(a, b, a); check(eq3(a, r), "cross_storage in place");
    }
    // ---- 3. faces ----
    {
        const sf::Face F[6] = {sf::FACE_XLO, sf::FACE_XHI, sf::FACE_YLO, sf::FACE_YHI, sf::FACE_ZLO, sf::FACE_ZHI};
        const double want[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};   // physical
        const char* nm[6] = {"-x", "+x", "-y", "+y", "-z", "+z"};
        for (int f = 0; f < 6; ++f) {
            double np[3], ns[3], nsp[3]; char msg[96];
            sf::face_normal_physical(F[f], np);
            std::snprintf(msg, sizeof msg, "face %s: outward normal (physical)", nm[f]); check(eq3(np, want[f]), msg);
            sf::face_normal_storage(F[f], ns); sf::to_physical(ns, nsp);
            std::snprintf(msg, sizeof msg, "face %s: storage normal == to_storage(physical)", nm[f]); check(eq3(nsp, want[f]), msg);
            // NTFF terms for each tangential axis b: J = n x e_b, M = -(n x e_b), checked against cross_physical
            for (int b = 0; b < 3; ++b) {
                const sf::SlotSign J = sf::ntff_J(F[f], b), M = sf::ntff_M(F[f], b);
                if (b == F[f].axis) { check(J.sign == 0.0 && M.sign == 0.0, "normal component gives no current"); continue; }
                double e[3] = {0, 0, 0}, c[3], js[3] = {0, 0, 0}, jp[3]; e[b] = 1;
                sf::cross_physical(want[f], e, c);
                js[J.slot] = J.sign; sf::to_physical(js, jp);
                std::snprintf(msg, sizeof msg, "face %s: J = n x e%c", nm[f], "xyz"[b]); check(eq3(jp, c), msg);
                double ms[3] = {0, 0, 0}, mp[3], mc[3] = {-c[0], -c[1], -c[2]};
                ms[M.slot] = M.sign; sf::to_physical(ms, mp);
                std::snprintf(msg, sizeof msg, "face %s: M = -n x e%c", nm[f], "xyz"[b]); check(eq3(mp, mc), msg);
            }
        }
        // The NTFF sign table of scene_openspace.cu ScatteredFluxBox::report as it stood before the helper
        // (FF_ADD arguments CJ, SJ, CM, SM), re-typed: face, H axis, E axis, CJ, SJ, CM, SM.
        struct Row { sf::Face f; int h, e, cj; double sj; int cm; double sm; };
        const int X = sf::AXIS_X, Y = sf::AXIS_Y, Z = sf::AXIS_Z;
        const Row T[12] = {
            {sf::FACE_ZHI, Y, X, 0, -1.0, 2, -1.0}, {sf::FACE_ZLO, Y, X, 0, +1.0, 2, +1.0},
            {sf::FACE_ZHI, X, Y, 2, +1.0, 0, +1.0}, {sf::FACE_ZLO, X, Y, 2, -1.0, 0, -1.0},
            {sf::FACE_XHI, Y, Z, 1, +1.0, 2, +1.0}, {sf::FACE_XLO, Y, Z, 1, -1.0, 2, -1.0},
            {sf::FACE_XHI, Z, Y, 2, -1.0, 1, -1.0}, {sf::FACE_XLO, Z, Y, 2, +1.0, 1, +1.0},
            {sf::FACE_YHI, Z, X, 0, +1.0, 1, +1.0}, {sf::FACE_YLO, Z, X, 0, -1.0, 1, -1.0},
            {sf::FACE_YHI, X, Z, 1, -1.0, 0, -1.0}, {sf::FACE_YLO, X, Z, 1, +1.0, 0, +1.0}};
        for (int r = 0; r < 12; ++r) {
            const sf::SlotSign J = sf::ntff_J(T[r].f, T[r].h), M = sf::ntff_M(T[r].f, T[r].e);
            char msg[96]; std::snprintf(msg, sizeof msg, "NTFF table row %d (pre-helper literals) == ntff_J / ntff_M", r);
            check(J.slot == T[r].cj && J.sign == T[r].sj && M.slot == T[r].cm && M.sign == T[r].sm, msg);
        }
    }
    // ---- 4. polarisation bases ----
    {
        const int dirs[5][3] = {{1, 2, 0}, {1, 2, 2}, {2, -3, 1}, {0, 0, 1}, {-1, 1, 3}};   // physical (x, y, z)
        const double pols[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (auto& d : dirs) for (auto& pq : pols) {
            double up[3] = {(double)d[0], (double)d[1], (double)d[2]};
            const double un = std::sqrt(dot(up, up)); for (double& v : up) v /= un;
            double pp[3] = {pq[0], pq[1], pq[2]};
            if (std::fabs(dot(pp, up)) > 0.999) continue;   // pol (nearly) parallel to u: the scene refuses it
            double us[3], ps[3], es[3], hs[3], ep[3], hp[3];
            sf::to_storage(up, us); sf::to_storage(pp, ps);
            sf::pol_basis_storage(us, ps, es, hs);
            sf::to_physical(es, ep); sf::to_physical(hs, hp);
            char msg[128];
            std::snprintf(msg, sizeof msg, "pol basis u=(%d,%d,%d) p=(%g,%g,%g): e.u = 0, |e| = |h| = 1, e.h = 0",
                          d[0], d[1], d[2], pp[0], pp[1], pp[2]);
            check(std::fabs(dot(ep, up)) < 1e-15 && std::fabs(dot(ep, ep) - 1) < 1e-15 && std::fabs(dot(hp, hp) - 1) < 1e-15
                  && std::fabs(dot(ep, hp)) < 1e-15, msg);
            double uxe[3]; sf::cross_physical(up, ep, uxe);
            std::snprintf(msg, sizeof msg, "pol basis u=(%d,%d,%d): h == u x e in the physical frame", d[0], d[1], d[2]);
            check(near3(hp, uxe, 1e-15), msg);
            double exh[3]; sf::cross_physical(ep, hp, exh);
            std::snprintf(msg, sizeof msg, "pol basis u=(%d,%d,%d): right-handed, e x h == u, det = +1", d[0], d[1], d[2]);
            check(near3(exh, up, 1e-15) && std::fabs(dot(exh, up) - 1) < 1e-15, msg);
            // e is the physical transverse part of p (a projection does not depend on the component order; the sums
            // run in a different order, so they agree to rounding, not bit for bit)
            double ep2[3]; sf::transverse_unit(pp, up, ep2);
            std::snprintf(msg, sizeof msg, "pol basis u=(%d,%d,%d): e (storage) == e (physical)", d[0], d[1], d[2]);
            check(near3(ep, ep2, 1e-15), msg);
            // bit-identity with the inline form the scene used before the helper (NTFF frame set-up), re-typed
            const double* u_ = us; const double* p_ = ps;
            const double pu = p_[0]*u_[0] + p_[1]*u_[1] + p_[2]*u_[2];
            double e_[3] = {p_[0] - pu*u_[0], p_[1] - pu*u_[1], p_[2] - pu*u_[2]};
            const double en = std::sqrt(e_[0]*e_[0] + e_[1]*e_[1] + e_[2]*e_[2]);
            double eold[3]; for (int q = 0; q < 3; ++q) eold[q] = e_[q] / en;
            std::snprintf(msg, sizeof msg, "pol basis u=(%d,%d,%d): transverse_unit == pre-helper inline form, exact", d[0], d[1], d[2]);
            check(eq3(es, eold), msg);
        }
    }
    // ---- 5. hand-written forms kept in the scene ----
    {
        // pre-helper cross products (NTFF: A = u x e and ph_ = rh x th_), re-typed: bit-identical to cross_storage
        for (int t = 0; t < 1000; ++t) {
            const double U[3] = {rnd(), rnd(), rnd()}, E_[3] = {rnd(), rnd(), rnd()};
            const double A[3] = {-(U[1]*E_[2] - U[2]*E_[1]), -(U[2]*E_[0] - U[0]*E_[2]), -(U[0]*E_[1] - U[1]*E_[0])};
            double B[3]; sf::cross_storage(U, E_, B);
            check(eq3(A, B), "pre-helper hand-written slot cross == cross_storage (exact)");
        }
        // fixed-frame cuts: pl=0 (E-plane) phi = +y, pl=1 (H-plane) phi = -x; slot components as in the scene
        for (int it = 0; it < 19; ++it) {
            const double th = 3.14159265358979 * it / 18.0, st = std::sin(th), ct = std::cos(th);
            const double rh0[3] = {st, ct, 0.0}, th0[3] = {ct, -st, 0.0}, rh1[3] = {0.0, ct, st}, th1[3] = {0.0, -st, ct};
            double p0[3], p1[3], pp0[3], pp1[3];
            sf::cross_storage(rh0, th0, p0); sf::cross_storage(rh1, th1, p1);
            sf::to_physical(p0, pp0); sf::to_physical(p1, pp1);
            const double wy[3] = {0, 1, 0}, wmx[3] = {-1, 0, 0};
            check(near3(pp0, wy, 1e-15), "fixed frame pl=0: phi = r x theta = +y");
            check(near3(pp1, wmx, 1e-15), "fixed frame pl=1: phi = r x theta = -x");
        }
        // solid-angle integral: ph2 = {sp, -cp, 0} (polar axis = slot 2 = y) equals cross_storage(rh2, th2)
        for (int i = 0; i < 7; ++i) for (int j = 0; j < 12; ++j) {
            const double ct2 = -0.9 + 0.3 * i, st2 = std::sqrt(1.0 - ct2 * ct2), phv = 0.5236 * (j + 0.5);
            const double cp = std::cos(phv), sp = std::sin(phv);
            const double rh2[3] = {st2 * cp, st2 * sp, ct2}, th2[3] = {ct2 * cp, ct2 * sp, -st2}, ph2[3] = {sp, -cp, 0.0};
            double c[3]; sf::cross_storage(rh2, th2, c);
            check(near3(c, ph2, 1e-15), "solid-angle basis: ph2 closed form == cross_storage(rh2, th2)");
        }
        // DPW 1D lattice (device kernels k_dpw_H, k_dpw_E): the brackets re-typed from the kernels, evaluated for a
        // field linear in P (F_c[P] = F'_c * P, integers, so every step is exact). Slot order: m = (mx, mz, my),
        // arrays EX = 0, EZ = 1, EY = 2 and HX, HZ, HY; idx = idy = idz = 1.
        const int M[4][3] = {{1, 2, 0}, {1, 2, 2}, {2, -3, 1}, {0, 1, 0}};   // physical (x, y, z)
        for (auto& mq : M) {
            int ms[3]; sf::to_storage(mq, ms);
            const long long mx = ms[0], mz = ms[1], my = ms[2], p = 100;
            const double Fp[3] = {3, -5, 7};   // F' in slot order (x, z, y)
            auto Ex = [&](long long P) { return Fp[0] * P; }; auto Ez = [&](long long P) { return Fp[1] * P; };
            auto Ey = [&](long long P) { return Fp[2] * P; };
            const double idx = 1, idy = 1, idz = 1;
            // k_dpw_H brackets (Hx, Hz, Hy), with E
            const double bH[3] = {(Ey(p + mz) - Ey(p - mz)) * idy + (Ez(p - my) - Ez(p + my)) * idz,
                                  (Ey(p - mx) - Ey(p + mx)) * idx + (Ex(p + my) - Ex(p - my)) * idz,
                                  (Ez(p + mx) - Ez(p - mx)) * idx + (Ex(p - mz) - Ex(p + mz)) * idy};
            // k_dpw_E brackets (Ex, Ez, Ey), with H = the same linear field (Hx = Fp[0] P, Hz = Fp[1] P, Hy = Fp[2] P)
            auto Hx = Ex; auto Hz = Ez; auto Hy = Ey;
            const double bE[3] = {(Hy(p - mz) - Hy(p + mz)) * idy + (Hz(p + my) - Hz(p - my)) * idz,
                                  (Hy(p + mx) - Hy(p - mx)) * idx + (Hx(p - my) - Hx(p + my)) * idz,
                                  (Hz(p - mx) - Hz(p + mx)) * idx + (Hx(p + mz) - Hx(p - mz)) * idy};
            const double md[3] = {(double)ms[0], (double)ms[1], (double)ms[2]};
            double c[3]; sf::cross_storage(md, Fp, c);
            const double wH[3] = {-2 * c[0], -2 * c[1], -2 * c[2]}, wE[3] = {2 * c[0], 2 * c[1], 2 * c[2]};
            char msg[96];
            std::snprintf(msg, sizeof msg, "k_dpw_H brackets == -2 m x E' (m=(%d,%d,%d)): H <- ... - curl E", mq[0], mq[1], mq[2]);
            check(eq3(bH, wH), msg);
            std::snprintf(msg, sizeof msg, "k_dpw_E brackets == +2 m x H' (m=(%d,%d,%d)): E <- ... + curl H", mq[0], mq[1], mq[2]);
            check(eq3(bE, wE), msg);
        }
    }
    // ---- 6. reverse test: the det(P) sign forgotten must be caught ----
    {
        const int nbad = cross_suite(cross_storage_wrong, true);
        char msg[96]; std::snprintf(msg, sizeof msg, "reverse test: a slot cross without the det(P) sign fails (%d failures)", nbad);
        check(nbad > 0, msg);
        std::printf("  reverse test: wrong-sign cross product caught by %d checks\n", nbad);
    }
#ifdef FDTD_STORAGE_FRAME_BUG_SIGN
    std::printf("  (built with FDTD_STORAGE_FRAME_BUG_SIGN: failures are expected)\n");
#endif
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    if (g_fail) { std::printf("storage_frame unit test FAILED\n"); return 1; }
    std::printf("storage_frame unit test passed\n");
    return 0;
}
