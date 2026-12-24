#include "mhd/dpdm_export.hpp"
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>

int main(int argc, char** argv)
{
    try {
        if (argc != 1 && argc != 3 && argc != 8) {
            std::cerr << "Usage: mhd_disk [ny orbits [output_prefix L_cm rho_g_cm3 V_cm_s mu]]\n";
            return 2;
        }
        const int ny = argc > 1 ? std::stoi(argv[1]) : 64;
        const double orbits = argc > 2 ? std::stod(argv[2]) : 3;
        if (ny < 4 || !(orbits >= 0) || !std::isfinite(orbits))
            throw std::invalid_argument("Invalid resolution/orbits");
        Grid2D g(4, ny, -.25, .25, -2, 2);
        DiskConfig d;
        StateField u(g.get_size_x(), g.get_size_y());
        DiskWorkspace work(g);
        initialize_disk(u, g, d);
        const auto result =
            solve_disk(u, g, d, work, orbits * 2 * std::numbers::pi / d.physics.Omega);
        double maxv = 0, error = 0;
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i) {
                const auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
                const auto b = d.equilibrium(g.get_x(i), g.get_y(j));
                maxv = std::max(maxv, std::abs(a.vy));
                error = std::max(error, std::abs(a.rho / b.rho - 1));
            }
        std::cout << "CPU fp64 hydrostatic disk: orbits=" << orbits << " ny=" << ny
                  << " steps=" << result.steps << " max_vvertical=" << maxv
                  << " max_relative_density_error=" << error << '\n';
        if (argc == 8) {
            DPDMUnits units{std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6]),
                            std::stod(argv[7])};
            units.validate();
            std::ofstream csv(std::string(argv[3]) + ".csv"), meta(std::string(argv[3]) + ".json");
            if (!csv || !meta)
                throw std::runtime_error("Cannot open export files");
            export_dpdm(csv, meta, u, g, d, units, result.t);
            std::cout << "Exported " << argv[3]
                      << ".csv and .json (Gaussian CGS, local rotating frame)\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
