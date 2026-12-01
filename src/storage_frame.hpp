#pragma once
// =====================================================================================================================
// storage_frame.hpp -- the one conversion point between the open-space scene's slot order and the physical frame.
//
// In src/scene_openspace.cu the three-component vectors of the diagonal plane wave (dpw::Source m, u, K, pol, J), the
// NTFF direction arrays (g_ff_u, g_ff_e, rh, th_, ph_) and the NTFF potentials N, L are stored in SLOT order
//     slot 0 = x,  slot 1 = z,  slot 2 = y          s = P p,   P = [[1,0,0],[0,0,1],[0,1,0]]
// while the physical frame is (x, y, z). The storage layout is kept (reordering it would touch the validated kernels);
// what this header fixes is the arithmetic that crosses between the two:
//   * P is its own inverse (a single swap of y and z), so to_storage and to_physical are the same permutation.
//   * det(P) = -1 (odd permutation). For a cross product, P (a x b) = det(P) (P a) x (P b), so a cross product written
//     with the textbook formula on slot components must be negated: cross_storage() does exactly that, once, here.
//   * Dot products and projections do not depend on the order (P is orthogonal), so they need no helper.
// Face normals, the NTFF surface-current terms (J = n x H, M = -n x E) and the polarisation basis (e transverse to u,
// h = u x e) are built from these, so the sign rule lives in one place and is checked by a CPU unit test
// (tests/unit/storage_frame_test.cc, run by .github/ci/cpu_checks.sh), including a reverse test.
//
// Everything is inline and header-only, usable on the host and the device. Device kernels of the scene do NOT call it
// (changing them would change their SASS); where a kernel carries the rule by hand, its comment points here and the
// unit test re-types that formula and checks it against these helpers.
//
// Axis numbering used by the helpers: physical axis 0 = x, 1 = y, 2 = z.
// FDTD_STORAGE_FRAME_BUG_SIGN: test hook for the reverse test (drops the det(P) = -1 sign); never set in a build.
// =====================================================================================================================

#include <cmath>

#if defined(__CUDACC__)
#define FDTD_SF_HD __host__ __device__
#else
#define FDTD_SF_HD
#endif

namespace fdtd {
namespace sframe {

// slot index of each physical axis, and the determinant of the slot permutation
constexpr int SLOT_X = 0, SLOT_Z = 1, SLOT_Y = 2;
constexpr int AXIS_X = 0, AXIS_Y = 1, AXIS_Z = 2;
constexpr int PERM_DET = -1;

// physical axis (0 = x, 1 = y, 2 = z) -> slot; the map is an involution, so the same table gives slot -> axis
FDTD_SF_HD constexpr int slot_of_axis(int axis) { return axis == AXIS_X ? SLOT_X : (axis == AXIS_Y ? SLOT_Y : SLOT_Z); }
FDTD_SF_HD constexpr int axis_of_slot(int slot) { return slot == SLOT_X ? AXIS_X : (slot == SLOT_Y ? AXIS_Y : AXIS_Z); }

// Component copies only (no arithmetic): value-identical to writing the permuted indices by hand. in and out may alias.
template <class T> FDTD_SF_HD inline void to_physical(const T s[3], T p[3]) {
    const T a = s[0], b = s[2], c = s[1]; p[0] = a; p[1] = b; p[2] = c;
}
template <class T> FDTD_SF_HD inline void to_storage(const T p[3], T s[3]) {
    const T a = p[0], b = p[2], c = p[1]; s[0] = a; s[1] = b; s[2] = c;
}

// Textbook cross product, physical components (x, y, z).
template <class T> FDTD_SF_HD inline void cross_physical(const T a[3], const T b[3], T o[3]) {
    const T o0 = a[1] * b[2] - a[2] * b[1];
    const T o1 = a[2] * b[0] - a[0] * b[2];
    const T o2 = a[0] * b[1] - a[1] * b[0];
    o[0] = o0; o[1] = o1; o[2] = o2;
}

// Cross product of two slot-order vectors, result in slot order: the textbook formula on slot components times
// det(P) = -1. The expression -(a[1]*b[2] - a[2]*b[1]) is the one the scene used by hand (same operations, same
// order), so replacing a hand-written site by this call is bit-identical. in and out may alias.
template <class T> FDTD_SF_HD inline void cross_storage(const T a[3], const T b[3], T o[3]) {
#ifndef FDTD_STORAGE_FRAME_BUG_SIGN
    const T o0 = -(a[1] * b[2] - a[2] * b[1]);
    const T o1 = -(a[2] * b[0] - a[0] * b[2]);
    const T o2 = -(a[0] * b[1] - a[1] * b[0]);
#else   // reverse-test hook: the det(P) sign forgotten
    const T o0 = (a[1] * b[2] - a[2] * b[1]);
    const T o1 = (a[2] * b[0] - a[0] * b[2]);
    const T o2 = (a[0] * b[1] - a[1] * b[0]);
#endif
    o[0] = o0; o[1] = o1; o[2] = o2;
}

// ---- faces ----------------------------------------------------------------------------------------------------------
// A face of an axis-aligned box: its physical axis and side (+1 = high side, -1 = low side). Outward unit normal.
struct Face { int axis; int side; };
constexpr Face FACE_XLO{AXIS_X, -1}, FACE_XHI{AXIS_X, +1};
constexpr Face FACE_YLO{AXIS_Y, -1}, FACE_YHI{AXIS_Y, +1};
constexpr Face FACE_ZLO{AXIS_Z, -1}, FACE_ZHI{AXIS_Z, +1};

template <class T> FDTD_SF_HD inline void face_normal_physical(Face f, T n[3]) {
    n[0] = T(0); n[1] = T(0); n[2] = T(0); n[f.axis] = T(f.side);
}
template <class T> FDTD_SF_HD inline void face_normal_storage(Face f, T n[3]) {
    n[0] = T(0); n[1] = T(0); n[2] = T(0); n[slot_of_axis(f.axis)] = T(f.side);
}

// n x e_b for the unit vector e_b of physical axis b: +-e_c with c the third axis. Returned as the SLOT of e_c and
// the sign (+1, -1; 0 if b is the normal axis). Levi-Civita: eps(a, b, c) = +1 for (a, b, c) cyclic.
struct SlotSign { int slot; double sign; };
FDTD_SF_HD constexpr SlotSign n_cross_axis(Face f, int b) {
    return f.axis == b ? SlotSign{-1, 0.0}
                       : SlotSign{slot_of_axis(3 - f.axis - b),
#ifndef FDTD_STORAGE_FRAME_BUG_SIGN
                                  (((b - f.axis + 3) % 3) == 1 ? 1.0 : -1.0) * (f.side > 0 ? 1.0 : -1.0)};
#else
                                  (((b - f.axis + 3) % 3) == 1 ? -1.0 : 1.0) * (f.side > 0 ? 1.0 : -1.0)};
#endif
}
// NTFF equivalent surface currents on face f from a unit tangential field along physical axis b:
//   J = n x H (component slot, sign),   M = -n x E (component slot, sign)
FDTD_SF_HD constexpr SlotSign ntff_J(Face f, int h_axis) { return n_cross_axis(f, h_axis); }
FDTD_SF_HD constexpr SlotSign ntff_M(Face f, int e_axis) {
    return SlotSign{n_cross_axis(f, e_axis).slot, -n_cross_axis(f, e_axis).sign};
}

// ---- polarisation basis -----------------------------------------------------------------------------------------------
// e = the part of p transverse to the unit vector u, normalised; operation order as in the scene's NTFF-frame set-up
// (dot, subtract, norm, divide), so a call there is bit-identical. Works in either frame (no cross product).
template <class T> FDTD_SF_HD inline void transverse_unit(const T p[3], const T u[3], T e[3]) {
    const T pu = p[0]*u[0] + p[1]*u[1] + p[2]*u[2];
    const T t[3] = {p[0] - pu*u[0], p[1] - pu*u[1], p[2] - pu*u[2]};
    const T en = std::sqrt(t[0]*t[0] + t[1]*t[1] + t[2]*t[2]);
    for (int q = 0; q < 3; ++q) e[q] = t[q] / en;
}
// Right-handed basis (u, e, h) of a plane wave in slot order: e from the polarisation request, h = u x e.
template <class T> FDTD_SF_HD inline void pol_basis_storage(const T u[3], const T p[3], T e[3], T h[3]) {
    transverse_unit(p, u, e);
    cross_storage(u, e, h);
}

}  // namespace sframe
}  // namespace fdtd
