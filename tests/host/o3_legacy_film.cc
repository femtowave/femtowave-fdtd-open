#include "geometry.hpp"
#include "grid_axis.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    constexpr double nm = 1e-9;
    const double coarse = 8 * nm, fine = 2 * nm;
    const auto ramp = fdtd::grading_ramp(fine, coarse, 1.189207115);
    const int first_ramp = 64 + 4 + 20 + 40;
    const int pad = 2, cells = int(std::ceil((2 * (0.5 * 0.08 * 1e-6)) / fine));
    const int m = int(ramp.size()), f = 2 * pad + cells;
    const int first_obj = first_ramp + m + pad;
    const int n = first_ramp + 2 * m + f + 1 + 40 + 20 + 8 + 64;
    const auto axis = fdtd::make_axis_from_primal(fdtd::graded_block_primal(n, first_ramp, f, fine, coarse, ramp), coarse);
    const double centre = 0.5 * (axis.zH[first_obj] + axis.zH[first_obj + cells]);
    fdtd::PolygonPrismShape film;
    film.vx = {-32 * nm, 32 * nm, 32 * nm, -32 * nm};
    film.vy = {-32 * nm, -32 * nm, 32 * nm, 32 * nm};
    for (const auto bounds : {std::pair<double, double>{-9, 11}, {-9.625, 9.625}}) {
        film.z0 = bounds.first * nm;
        film.z1 = bounds.second * nm;
        int ex_count = 0, ey_count = 0;
        std::cout << std::setprecision(17) << "film " << bounds.first << ' ' << bounds.second
                  << " m " << film.z0 << ' ' << film.z1 << " centre_m " << centre << '\n';
        for (int k = 1; k <= n + 1; ++k) {
            const double z = axis.zE[k] - centre;
            const bool ex = film.inside(0, z, -4 * nm), ey = film.inside(-4 * nm, z, 0);
            ex_count += ex;
            ey_count += ey;
            if (z >= film.z0 - 2.1 * nm && z <= film.z1 + 2.1 * nm)
                std::cout << k << ' ' << z << ' ' << std::hexfloat << z << std::defaultfloat
                          << ' ' << ex << ' ' << ey << '\n';
        }
        std::cout << "fill Ex/Ey " << ex_count << '/' << ey_count << '\n';
    }
}
