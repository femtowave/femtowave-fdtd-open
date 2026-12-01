#pragma once
// =============================================================================
// MG1b: x-slab domain decomposition of the open-space scene (FDTD_OPEN_DOMAINS=N, FDTD_OPEN_SPLIT=i1,i2,...).
//
// Domain d owns the global x planes i = i0+1 .. i0+Nx (Nx here is the domain's own extent). Its arrays have the
// same component-dependent shapes as the single-domain grid with Nx_d in place of Nx, so i_loc = i - i0 and the
// extra planes i_loc = 0 / Nx_d+1 (where the global array has them) are ghost planes: at a domain interface they
// are filled by an explicit halo copy (H after the H kernels: Hy, Hz plane Nx_d of d -> plane 0 of d+1; E after
// the E kernels: Ey, Ez plane 1 of d+1 -> plane Nx_d+1 of d), at the two x ends of the grid they are the
// untouched planes of the single domain. The kernels decode the thread with the LOCAL Nx_d and test every
// global-i condition with ig = i_loc + i0 and the total Nx; with one domain (i0 = 0, Nx_d = Nx) every index and
// every arithmetic operation is the single-domain one.
//
// Host only (no CUDA): the split plane rule and the plan. A split plane s is the first owned plane of the next
// domain (s = i0 of d+1); it is refused inside or next to the x-CPML slabs, on the TF/SF x faces, on the flux /
// NTFF x faces and their H pairs, on the QSCA2 x faces, and with the x symmetry plane on.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fdtd {

struct XSlab {
    int i0 = 0;   // global offset: owned planes are i0+1 .. i0+Nx
    int Nx = 0;   // number of owned planes
};

struct XSplitGeometry {
    int Nx = 0;                    // total x extent
    int nxPML_1 = 0, nxPML_2 = 0;  // x-CPML thicknesses (E nodes 1..nxPML_1 low, Nx-nxPML_2+2..Nx+1 high)
    int tfsf = 0, sfr = 0;         // TF/SF x faces (Ez planes tfsf and sfr; Hy pairs tfsf-1 and sfr-1)
    int ntff = 0;                  // NTFF flux box x faces: E at ntff / Nx-ntff+2, H pairs (ntff-1, ntff) / (Nx-ntff+1, Nx-ntff+2)
    int n2 = 0;                    // QSCA2 outer box face index (0 = off), same face pattern as ntff
    bool sym_x = false;            // x PEC mirror plane (FDTD_SYM_X)
};

// Why a split plane s is refused (empty string: admissible).
inline std::string x_split_refused(const XSplitGeometry& g, int s) {
    if (g.sym_x) return "the x symmetry plane (FDTD_SYM_X) is on";
    if (s <= g.nxPML_1 + 1) return "inside or next to the low x-CPML slab (i <= nxPML_1 + 1 = " + std::to_string(g.nxPML_1 + 1) + ")";
    if (s >= g.Nx - g.nxPML_2) return "inside or next to the high x-CPML slab (i >= Nx - nxPML_2 = " + std::to_string(g.Nx - g.nxPML_2) + ")";
    if (s == g.tfsf - 1 || s == g.tfsf) return "on the low TF/SF x face (tfsf-1, tfsf) = (" + std::to_string(g.tfsf - 1) + ", " + std::to_string(g.tfsf) + ")";
    if (s == g.sfr - 1 || s == g.sfr) return "on the high TF/SF x face (sfr-1, sfr) = (" + std::to_string(g.sfr - 1) + ", " + std::to_string(g.sfr) + ")";
    if (s >= g.ntff - 2 && s <= g.ntff) return "on the low flux-box x face and its H pair (ntff-2 .. ntff = " + std::to_string(g.ntff - 2) + " .. " + std::to_string(g.ntff) + ")";
    if (s >= g.Nx - g.ntff && s <= g.Nx - g.ntff + 2) return "on the high flux-box x face and its H pair (Nx-ntff .. Nx-ntff+2 = " + std::to_string(g.Nx - g.ntff) + " .. " + std::to_string(g.Nx - g.ntff + 2) + ")";
    if (g.n2 > 0) {
        if (s >= g.n2 - 2 && s <= g.n2) return "on the low QSCA2 x face and its H pair (n2-2 .. n2 = " + std::to_string(g.n2 - 2) + " .. " + std::to_string(g.n2) + ")";
        if (s >= g.Nx - g.n2 && s <= g.Nx - g.n2 + 2) return "on the high QSCA2 x face and its H pair (Nx-n2 .. Nx-n2+2 = " + std::to_string(g.Nx - g.n2) + " .. " + std::to_string(g.Nx - g.n2 + 2) + ")";
    }
    return std::string();
}

// FDTD_OPEN_DOMAINS=N (equal split, each plane moved to the nearest admissible one) or FDTD_OPEN_SPLIT=i1,i2,...
// (explicit planes, refused if inadmissible). Default: ndom_default domains (1 = the whole grid; MG3 passes the
// device count of FDTD_OPEN_DEVICES, and then FDTD_OPEN_DOMAINS, if set, must equal it).
inline std::vector<XSlab> plan_x_slabs(const XSplitGeometry& g, int ndom_default = 1) {
    int ndom = ndom_default;
    if (const char* e = std::getenv("FDTD_OPEN_DOMAINS")) {
        ndom = std::atoi(e);
        if (ndom < 1) throw std::runtime_error("FDTD_OPEN_DOMAINS must be >= 1");
        if (ndom_default > 1 && ndom != ndom_default)
            throw std::runtime_error("FDTD_OPEN_DEVICES=" + std::to_string(ndom_default) + " needs FDTD_OPEN_DOMAINS=" + std::to_string(ndom_default) +
                                     " (one x slab per device) or FDTD_OPEN_DOMAINS unset, got " + std::to_string(ndom));
    }
    std::vector<int> splits;   // s_1 < s_2 < ... < s_{ndom-1}
    bool explicit_split = false;
    if (const char* e = std::getenv("FDTD_OPEN_SPLIT")) {
        explicit_split = true;
        std::string s(e); std::replace(s.begin(), s.end(), ',', ' ');
        std::istringstream is(s); int v;
        while (is >> v) splits.push_back(v);
        if (splits.empty()) throw std::runtime_error("FDTD_OPEN_SPLIT: no split plane given (expected i1,i2,...)");
        if (std::getenv("FDTD_OPEN_DOMAINS") && ndom != int(splits.size()) + 1)
            throw std::runtime_error("FDTD_OPEN_SPLIT gives " + std::to_string(splits.size() + 1) + " domains but FDTD_OPEN_DOMAINS=" + std::to_string(ndom));
        ndom = int(splits.size()) + 1;
    }
    if (!explicit_split) {
        for (int d = 1; d < ndom; ++d) {
            const int lo = splits.empty() ? 1 : splits.back() + 1;   // keep the planes strictly increasing
            const int target = int(std::lround(double(g.Nx) * double(d) / double(ndom)));
            int chosen = -1;
            for (int off = 0; off <= g.Nx && chosen < 0; ++off)
                for (int sgn = +1; sgn >= -1 && chosen < 0; sgn -= 2) {   // target, +1, -1, +2, -2, ...
                    const int s = target + sgn * off;
                    if (s >= lo && s <= g.Nx - 1 && x_split_refused(g, s).empty()) chosen = s;
                    if (off == 0) break;
                }
            if (chosen < 0) throw std::runtime_error("FDTD_OPEN_DOMAINS=" + std::to_string(ndom) + ": no admissible split plane for domain " +
                                                     std::to_string(d) + " (Nx = " + std::to_string(g.Nx) + (g.sym_x ? ", FDTD_SYM_X on" : "") +
                                                     "); use fewer domains or FDTD_OPEN_SPLIT");
            splits.push_back(chosen);
        }
    }
    for (size_t q = 0; q < splits.size(); ++q) {
        const int s = splits[q];
        if (s < 1 || s > g.Nx - 1) throw std::runtime_error("FDTD_OPEN_SPLIT: plane " + std::to_string(s) + " is outside 1..Nx-1 (Nx = " + std::to_string(g.Nx) + ")");
        if (q > 0 && s <= splits[q - 1]) throw std::runtime_error("FDTD_OPEN_SPLIT: planes must be strictly increasing");
        const std::string why = x_split_refused(g, s);
        if (!why.empty()) throw std::runtime_error("split plane i = " + std::to_string(s) + " refused: a domain boundary would fall " + why);
    }
    std::vector<XSlab> dom(ndom);
    for (int d = 0; d < ndom; ++d) {
        dom[d].i0 = (d == 0) ? 0 : splits[d - 1];
        const int iend = (d == ndom - 1) ? g.Nx : splits[d];
        dom[d].Nx = iend - dom[d].i0;
    }
    return dom;
}

// Index of the domain that owns global plane i (i in 1..Nx); 0 for i = 0, the last for i = Nx+1.
inline int x_slab_owner(const std::vector<XSlab>& dom, int i) {
    for (size_t d = 0; d < dom.size(); ++d)
        if (i <= dom[d].i0 + dom[d].Nx) return int(d);
    return int(dom.size()) - 1;
}

}  // namespace fdtd
