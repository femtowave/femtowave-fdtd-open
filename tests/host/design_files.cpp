// Host check of src/design_region.hpp against python/femtowave/design.py (docs/inverse_design_m1.md): the reader of
// the design file, the eps map and the source list, the source signal the kernel evaluates, the DFT convention, and
// the region file writer. Driven by tests/host/test_design_files.py through .github/ci/design_checks.sh.
//
//   design_files load   design.json            -> prints the spec (regions, frequencies, eps map / source summaries)
//   design_files signal sources.bin p n0 n1    -> prints s_p[n] for n0..n1 (%.17e), then the running DFT of the whole
//                                                 signal at the K frequencies given on stdin (omega dt pairs)
//   design_files region out.bin                -> writes a region file with known values (ni 2, nk 3, nj 4, K 2)
//   design_files snap                          -> snap_frequencies on a 50-entry 300..900 nm table (stdin: wavelengths)
#include "design_region.hpp"
#include <cstdlib>
#include <iostream>

using namespace fdtd::design;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string cmd = argv[1];
    std::string err;
    if (cmd == "load" && argc == 3) {
        Spec S;
        if (!load(argv[2], S, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
        std::printf("OK regions=%zu freqs=%zu design=%d eps_map=%s sources=%s plane_wave=%d\n", S.regions.size(), S.wavelengths_nm.size(),
                    S.design_region, S.eps_map.c_str(), S.sources.c_str(), S.plane_wave ? 1 : 0);
        for (const auto& R : S.regions)
            std::printf("region %s i %d %d k %d %d j %d %d n %zu out %s\n", R.name.c_str(), R.i0, R.i1, R.k0, R.k1, R.j0, R.j1, R.count(), R.dft_out.c_str());
        if (!S.eps_map.empty()) {
            EpsMap M;
            if (!load_eps_map(S.resolve(S.eps_map), M, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
            double sx = 0, sz = 0, sy = 0;
            for (double v : M.ex) sx += v;
            for (double v : M.ez) sz += v;
            for (double v : M.ey) sy += v;
            std::printf("epsmap %d %d %d sums %.17e %.17e %.17e first %.17e last %.17e\n", M.ni, M.nk, M.nj, sx, sz, sy, M.ex.front(), M.ey.back());
        }
        if (!S.sources.empty()) {
            SourceList L;
            if (!load_sources(S.resolve(S.sources), L, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
            std::printf("sources %d K %d nsteps %d first %d %d %d %d\n", L.nsrc, L.K, L.nsteps, L.sample[0], L.sample[1], L.sample[2], L.sample[3]);
        }
        return 0;
    }
    if (cmd == "signal" && argc == 6) {
        SourceList L;
        if (!load_sources(argv[2], L, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
        const int p = std::atoi(argv[3]), n0 = std::atoi(argv[4]), n1 = std::atoi(argv[5]);
        for (int n = n0; n <= n1; ++n) std::printf("s %d %d %.17e\n", p, n, source_signal(L, p, n));
        std::vector<double> x((size_t)L.nsteps, 0.0);
        for (int n = 1; n < L.nsteps; ++n) x[(size_t)n] = source_signal(L, p, n);
        double omega, dt;
        while (std::cin >> omega >> dt) {
            const std::complex<double> d = running_dft(x, omega, dt);
            std::printf("dft %.17e %.17e %.17e\n", omega, d.real(), d.imag());
        }
        return 0;
    }
    if (cmd == "region" && argc == 3) {
        RegionHeader h; h.ni = 2; h.nk = 3; h.nj = 4; h.K = 2; h.nsteps_run = 1234; h.i0 = 10; h.k0 = 20; h.j0 = 30;
        h.dx = 1e-9; h.dy = 2e-9; h.dz = 3e-9; h.dt = 4e-18; h.ic = 51.0; h.kc = 52.0; h.jc = 53.0;
        std::vector<double> lam = {500.0, 600.0}, om = {3.7e15, 3.1e15}; std::vector<int32_t> nf = {17, 25};
        const size_t n = 2 * 3 * 4 * 2;
        std::vector<std::complex<double> > ex(n), ez(n), ey(n);
        for (size_t q = 0; q < n; ++q) { ex[q] = std::complex<double>((double)q, -(double)q); ez[q] = std::complex<double>(2.0 * q, 0.5); ey[q] = std::complex<double>(-1.0, (double)q * 0.25); }
        if (!write_region_file(argv[2], h, lam, om, nf, ex.data(), ez.data(), ey.data(), err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
        std::printf("OK\n");
        return 0;
    }
    if (cmd == "snap") {
        double lam[51];
        for (int i = 1; i <= 50; ++i) lam[i] = 300.0 + (double)(i - 1) * 600.0 / 49.0;
        Spec S; double w;
        while (std::cin >> w) S.wavelengths_nm.push_back(w);
        std::vector<int32_t> nf;
        if (!snap_frequencies(S, lam, 50, nf, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
        std::printf("OK");
        for (int32_t v : nf) std::printf(" %d", v);
        std::printf("\n");
        return 0;
    }
    return 2;
}
