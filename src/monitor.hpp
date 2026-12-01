#pragma once
// =============================================================================
// DFT monitor interface.
//
// The DFT is the largest single cost of an open-space run with many frequencies, and the running DFT already runs
// near peak memory bandwidth, so the remaining speed-up comes from the algorithm (chunked GEMM). This header defines
// an interface that fits both the running DFT (bit-identical to the original) and a chunked backend, so switching
// backends does not change the callers. Each part that looks superfluous exists for the chunked backend:
//
//   finalize()      a no-op for the running DFT, but a chunked backend must flush the last partial chunk here.
//                   Without it, callers would assume the accumulators are final when the time loop ends.
//
//   chunk_length    chunk length T for the chunked backend; ignored by the running DFT.
//
//   Region          an axis-aligned integer box. Surface = exactly one extent is 1; volume = all extents > 1.
//                   One type covers both flux-box faces and volume DFTs.
//
//   frequency list  frequencies are passed as an array, not an FFT grid, so arbitrary (non-uniform) wavelengths
//                   can be sampled. The chunked GEMM keeps this ability; an FFT would not, so the interface must
//                   not assume uniform spacing.
// =============================================================================

#include <cstddef>
#include <cstdio>
#include <vector>

namespace fdtd {

// Field component, in slot order (x, z, y): ordinal 0 = Ex, 1 = Ez, 2 = Ey, then the same for H.
enum class Component { Ex, Ez, Ey, Hx, Hz, Hy };

// Axis-aligned integer box, bounds inclusive: i0/i1 (ni) along x, k0/k1 (nk) along z, j0/j1 (nj) along y.
struct Region {
    int i0 = 0, i1 = -1;
    int k0 = 0, k1 = -1;
    int j0 = 0, j1 = -1;

    int    ni()    const { return i1 - i0 + 1; }
    int    nk()    const { return k1 - k0 + 1; }
    int    nj()    const { return j1 - j0 + 1; }
    size_t count() const { return (size_t)ni() * (size_t)nk() * (size_t)nj(); }

    // Surface = exactly one degenerate extent. Volume = all three extents > 1.
    bool is_surface() const {
        int deg = (ni() == 1) + (nk() == 1) + (nj() == 1);
        return deg == 1;
    }
    bool is_volume() const { return ni() > 1 && nk() > 1 && nj() > 1; }
};

// Backend configuration. The frequency list itself is owned by the caller (the omega array on the device);
// only its length and backend parameters are stored here.
struct DftConfig {
    int    nfreq        = 0;
    int    chunk_length = 256;   // chunked backend only; ignored by the running DFT
};

// -----------------------------------------------------------------------------
// Backend interface
//
// Calling contract (callers may rely on exactly these three rules):
//   1. accumulate() is called once per time step, step counting from 1
//   2. finalize() is called once after the time loop
//   3. before finalize() returns, the accumulator contents are NOT guaranteed to be final
//
// Rule 3 is trivially true for the running DFT, but stating it lets a chunked backend be used without changing
// any caller.
// -----------------------------------------------------------------------------
class IDftBackend {
public:
    virtual ~IDftBackend() = default;

    virtual void accumulate(int step, double pulse) = 0;
    virtual void finalize() = 0;

    virtual const char* name() const = 0;
    virtual DftConfig   config() const = 0;
};

// -----------------------------------------------------------------------------
// Results go into an in-memory object; writing a file is an optional later step.
// Currently holds the three NTFF spectra (extinction, absorption, scattering).
// -----------------------------------------------------------------------------
struct SpectraResult {
    std::vector<double> lambda_nm;
    std::vector<double> ext;
    std::vector<double> abs;
    std::vector<double> sca;
    size_t size() const { return lambda_nm.size(); }
};

// Writing to a file is optional and separate from the computation: a Python binding receives the object above,
// not a file path. Returns false if the file cannot be opened; the library neither exits nor prints.
inline bool write_spectra(const SpectraResult& r, const char* path) {
    std::FILE* fp = std::fopen(path, "w");
    if (!fp) return false;
    std::fprintf(fp, "# lambda_nm   EXT   ABS   SCA\n");
    // 17 significant digits: a lossless double round trip needs 17 (%22.14e gives only 15).
    for (size_t i = 0; i < r.size(); ++i)
        std::fprintf(fp, " %25.17e %25.17e %25.17e %25.17e\n",
                     r.lambda_nm[i], r.ext[i], r.abs[i], r.sca[i]);
    std::fclose(fp);
    return true;
}

}  // namespace fdtd
