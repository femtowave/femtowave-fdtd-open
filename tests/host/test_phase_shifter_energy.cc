#define main phase_shifter_example_main
#include "../../examples/registered/09_thermo_optic_phase_shifter/phase_shifter.cc"
#undef main

static constexpr double tolerance = 1e-12;

static bool check_sample(double x, double weight) {
    constexpr double field_squared = 2.25;
    const Geo geometry{0.50, 2.0, 1.2, 0.02};
    const double mixed = eps_at(geometry, 0, 0, x, 0, 0);
    const double silicon = silicon_electric_energy(weight, field_squared);
    const double oxide = (1 - weight) * N_OX * N_OX * field_squared;
    const double total = mixed * field_squared;
    const double relative_error = std::fabs(silicon + oxide - total) / total;
    const double share_error = std::fabs(silicon / total - weight * N_SI * N_SI / mixed);
    std::printf("w=%.1f: relative total error %.3e, absolute share error %.3e\n",
                weight, relative_error, share_error);
    return relative_error <= tolerance && share_error <= tolerance;
}

static double axis_weight(int offset, int half_width) {
    const int distance = std::abs(offset);
    if (distance == half_width) return 0.5;
    return distance < half_width ? 1.0 : 0.0;
}

int main() {
    bool ok = check_sample(0.50, 0.0);
    ok = check_sample(0.25, 0.5) && ok;
    ok = check_sample(0.00, 1.0) && ok;

    const Geo geometry{0.50, 2.0, 1.2, 0.02};
    const auto sample_grid = grid(geometry, 0);
    const auto modes = solve(sample_grid);
    for (bool te : {true, false}) {
        const char* label = te ? "TE0" : "TM0";
        const int mode_index = pick(modes, te);
        const Result result = analyse(geometry, te);
        if (mode_index < 0 || !result.ok) {
            std::printf("20 nm %s: mode missing\n", label);
            ok = false;
            continue;
        }
        const auto& mode = modes[mode_index];
        double silicon = 0, oxide = 0;
        // Use integer coordinates in 10 nm units. The core half-widths are 25 and 11 units.
        for (int i = 0; i < sample_grid.Nx; ++i)
            for (int j = 0; j < sample_grid.Ny; ++j) {
                const size_t k = (size_t)i * sample_grid.Ny + j;
                const int x = 2 * i - sample_grid.Nx, y = 2 * j - sample_grid.Ny;
                auto accumulate = [&](int dx, int dy, double field) {
                    const double weight = axis_weight(x + dx, 25) * axis_weight(y + dy, 11);
                    silicon += weight * field * field;
                    oxide += (1 - weight) * field * field;
                };
                accumulate(1, 0, mode.ex[k]);
                accumulate(0, 1, mode.ey[k]);
                accumulate(0, 0, mode.ez_im[k]);
            }
        silicon *= N_SI * N_SI;
        oxide *= N_OX * N_OX;
        const double reference = silicon / (silicon + oxide);
        const double error = std::fabs(result.conf - reference);
        std::printf("20 nm %s: diagnostic %.12f, reference %.12f, absolute error %.3e\n",
                    label, result.conf, reference, error);
        ok = error <= tolerance && ok;
    }
    std::printf("[%s] phase_shifter_silicon_energy\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
