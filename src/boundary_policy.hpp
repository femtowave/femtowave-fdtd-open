#pragma once
// =============================================================================
// BoundaryPolicy: the kind of boundary on each of the six faces.
//
// `Boundary` holds CPML coefficients but has no notion of what kind a face is. PBC needs periodic faces in x and y
// with CPML on the z faces; a symmetry plane is a PEC/PMC face plus a halved domain. This header names those kinds.
//
// Hard constraint: the face kind is a compile-time property, not a per-step branch.
// CPML is fused into the field-update kernels (no separate psi kernels are launched), and the PBC periodic wrap is
// fused the same way (`if (i == Nx) Ez[idx3(0, j, k, Nz, Ny)] = ez_new;` sits inside the E update). That fusion is
// one reason the PBC kernels run close to peak bandwidth. So a policy may only select which kernel variant is
// compiled and what is computed at setup time; it must never add a per-face kernel launch to each step, because
// that would break the fusion and slow PBC down. This is a measured constraint, not a style preference.
// =============================================================================

namespace fdtd {

enum class FaceKind : int { CPML = 0, Periodic, Bloch, PEC, PMC };

// Face order is the slot order (x, z, y): XLO/XHI are the x faces (nxPML_1/nxPML_2, index i), ZLO/ZHI the z faces
// (nzPML_1/nzPML_2, index k), YLO/YHI the y faces (nyPML_1/nyPML_2, index j). _1 = lo, _2 = hi.
enum Face : int { XLO = 0, XHI = 1, ZLO = 2, ZHI = 3, YLO = 4, YHI = 5, NFACE = 6 };

inline const char* face_name(int f) {
    switch (f) {
        case XLO: return "x-lo"; case XHI: return "x-hi";
        case ZLO: return "z-lo"; case ZHI: return "z-hi";
        case YLO: return "y-lo"; case YHI: return "y-hi";
        default:  return "?";
    }
}
inline const char* kind_name(FaceKind j) {
    switch (j) {
        case FaceKind::CPML:     return "CPML";
        case FaceKind::Periodic: return "Periodic";
        case FaceKind::Bloch:    return "Bloch";
        case FaceKind::PEC:      return "PEC";
        case FaceKind::PMC:      return "PMC";
        default:                 return "?";
    }
}

struct BoundaryPolicy {
    FaceKind face[NFACE] = { FaceKind::CPML, FaceKind::CPML, FaceKind::CPML,
                             FaceKind::CPML, FaceKind::CPML, FaceKind::CPML };
    int count(FaceKind j) const {
        int n = 0;
        for (int f = 0; f < NFACE; ++f) if (face[f] == j) ++n;
        return n;
    }
    bool all(FaceKind j) const { return count(j) == NFACE; }
};

// The actual configuration of the two solvers, written down as a shared reference.
// open-space uses openspace_policy(). pbc_policy() is not read by any code yet; it records which faces are
// periodic so that the PBC scene has a reviewed target when it adopts the policy.
inline BoundaryPolicy openspace_policy() { return BoundaryPolicy{}; }   // CPML on all six faces

inline BoundaryPolicy pbc_policy() {
    BoundaryPolicy p;
    p.face[XLO] = FaceKind::Periodic;   // x faces periodic (fused into the field kernels)
    p.face[XHI] = FaceKind::Periodic;
    p.face[ZLO] = FaceKind::CPML;       // z: CPML (nzPML_1 / nzPML_2)
    p.face[ZHI] = FaceKind::CPML;
    p.face[YLO] = FaceKind::Periodic;   // y faces periodic
    p.face[YHI] = FaceKind::Periodic;
    return p;
}

}  // namespace fdtd
