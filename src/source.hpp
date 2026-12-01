#pragma once
// =============================================================================
// PML conductivity profile of the 1D auxiliary incident line, shared by both solvers.
//
// Only the formulas are shared, not the storage. Both scenes run the same 1D recurrence along z (Exinc / Hyinc
// plus left and right PML segments Ex?inc / Hy?inc), but they allocate it differently (open space writes managed
// DeviceBuffers; PBC fills std::vectors on the host and copies them). Allocation is not physics; the four sigma
// formulas are, and they must agree between the two scenes. The one known disagreement is made explicit below as
// `pbc_endpoint_zeroing`. "left" is the low-z end of the line (where it is driven), "right" the high-z end.
//
// Geometry, as read from the recurrence (not assumed):
//   Exrinc[1] is never used: the last main-line node Exinc[Nz+1] acts as the first E node of the right PML, and it
//   uses the lossless caexinc[Nz+1], so that node is the interface.
//   => E node i is (i-1) cells deep and the PML is (pm-1) cells thick;
//      Hy?inc[i] lies between E nodes i and i+1, so it is (i-0.5) cells deep.
//   Hence pow((i-0.5)/(pm-1), m1d) is the correct staggered sampling.
// =============================================================================

#include <cmath>

namespace fdtd {

struct Line1DPml {
    int    pm  = 0;        // E nodes in each end PML of the 1D line (PML thickness = pm-1 cells)
    int    m1d = 0;        // grading exponent
    double sigmax1d = 0.0;
    double muo_over_epso = 0.0;   // computed by the caller as muo/epso (keeps the operation order)
    double eps_bg = 1.0;          // open space: mats.eps_bg; PBC: 1.0 (the 1D line is in vacuum)

    // PBC behaviour kept for bit-identical results; it is not a physical choice. The PBC scene sets it to true.
    //   If true, sig_h_right(1) and sig_h_left(pm) return 0. The two effects are NOT symmetric:
    //     sig_h_right(1) -> dahyr[1]/dbhyr[1], which the kernel DOES read
    //                       (differs from the textbook value by about 5.2e-7, about 4 ulp in fp32)
    //     sig_h_left(pm) -> dahyl[pm]/dbhyl[pm], which is never read (padding only)
    //   The second is a genuine guard (the base of the power is negative for i == pm); the first is its mirror image.
    //   Aligning PBC with open space (false) would change PBC results, so it is a separate change.
    bool   pbc_endpoint_zeroing = false;

    // A template on purpose: the caller's muo/epso/dz may not be double, and std::sqrt(float) and
    // std::sqrt(double) are different functions. The template lets overload resolution happen with the caller's
    // types, so the result is bit-identical to computing it inline at the call site.
    template <class T, class U>
    static double sigma_max(int m1d_, T muo, T epso, U dz) {
        return 0.8 * (double)(m1d_ + 1) / (std::sqrt(muo / epso) * dz);
    }

    // E nodes: (i-1) cells deep, i = 1..pm. i = 1 is on the interface, so sigma = 0 (in both scenes).
    double sig_e_right(int i) const {
        return sigmax1d * std::pow((double)(i - 1) / (double)(pm - 1), m1d);
    }
    double sig_e_left(int i) const {
        return sigmax1d * std::pow((double)(pm - i) / (double)(pm - 1), m1d);
    }

    // H nodes: (i-0.5) cells deep (staggered); i = 1 is already half a cell inside the PML.
    double sig_h_right(int i) const {
        if (pbc_endpoint_zeroing && i == 1) return 0.0;
        return muo_over_epso * sigmax1d * std::pow(((double)i - 0.5) / (double)(pm - 1), m1d) / eps_bg;
    }
    double sig_h_left(int i) const {
        if (pbc_endpoint_zeroing && i == pm) return 0.0;
        return muo_over_epso * sigmax1d * std::pow(((double)(pm - i) - 0.5) / (double)(pm - 1), m1d) / eps_bg;
    }
};

}  // namespace fdtd
