#include "mhd/dpdm_export.hpp"
#include "mhd/rhs_reference.hpp"
#include <gtest/gtest.h>
#include <iostream>
#include <numbers>
#include <sstream>

namespace {
constexpr double pi = std::numbers::pi;
double dot(Vec3 a, Vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Isolate the additive nonideal operator, including its energy flux, from
// ideal numerical dissipation. The expected answer is the continuum heat equation.
void ni_rhs(StateField& u, StateField& r, const Grid2D& g, NonIdealConfig n, int path)
{
    apply_boundary_conditions(
        u, g, BoundaryConditions(BoundaryConditionType::Periodic, BoundaryConditionType::Periodic));
    StateField ideal(u.nx, u.ny);
    if (path == 0) {
        RHSWorkspace w(u.nx, u.ny);
        compute_rhs(u, r, g, w, 5. / 3., 1., 0., SlopeLimiter::MC, n);
        compute_rhs(u, ideal, g, w, 5. / 3., 1., 0., SlopeLimiter::MC);
    } else {
        compute_rhs_reference(u, r, g, 5. / 3., 1., 0., SlopeLimiter::MC, n);
        compute_rhs_reference(u, ideal, g, 5. / 3., 1., 0., SlopeLimiter::MC);
    }
    auto a = detail::state_ptrs(r), b = detail::state_ptrs(ideal);
    for (int c = 0; c < 9; ++c)
        for (std::size_t k = 0; k < u.rho.size(); ++k)
            a[c][k] -= b[c][k];
}
} // namespace

TEST(PhysicalNonideal, JouleIdentities)
{
    Vec3 j{2, -3, 4}, b{1, 2, -1};
    const double j2 = dot(j, j), jb = dot(j, b), b2 = dot(b, b);
    auto a = nonideal_electric_field(j, b, NonIdealConfig::with_ambipolar(.7));
    EXPECT_NEAR(dot(j, a), .7 * (j2 - jb * jb / b2), 1e-13);
    auto h = nonideal_electric_field(j, b, NonIdealConfig::with_hall(-.9));
    EXPECT_NEAR(dot(j, h), 0, 1e-13);
    auto p = nonideal_electric_field({3, 6, -3}, b, NonIdealConfig::with_ambipolar(.7));
    EXPECT_NEAR(dot(p, p), 0, 1e-25);
    // Right-handed coordinate map preserves the cross product.
    auto map = [](Vec3 v) { return Vec3{v.x, -v.z, v.y}; };
    auto lhs = map(cross(j, b)), rhs = cross(map(j), map(b));
    EXPECT_DOUBLE_EQ(lhs.x, rhs.x);
    EXPECT_DOUBLE_EQ(lhs.y, rhs.y);
    EXPECT_DOUBLE_EQ(lhs.z, rhs.z);
}

TEST(PhysicalNonideal, DecayAndLocalThermalBalance)
{
    for (int path : {0, 1})
        for (bool ad : {false, true})
            for (bool vertical : {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << "path=" << path << " AD=" << ad << " y=" << vertical);
                Grid2D g(vertical ? 4 : 64, vertical ? 64 : 4, 0, 1, 0, 1);
                StateField u(g.get_size_x(), g.get_size_y()), r(u.nx, u.ny), stage(u.nx, u.ny);
                auto n = ad ? NonIdealConfig::with_ambipolar(.1) : NonIdealConfig::with_ohmic(.1);
                double e0 = 0, m0 = 0, heat0 = 0;
                for (int j = g.j_begin(); j < g.j_end(); ++j)
                    for (int i = g.i_begin(); i < g.i_end(); ++i) {
                        const double x = vertical ? g.get_y(j) : g.get_x(i);
                        MHDPrimitive a{1, 0, 0, 0, 1, 0, 0, 1 + .1 * std::sin(2 * pi * x), 0};
                        u.set_state(i, j, to_conservative(a, 5. / 3.));
                        e0 += u.energy[u.index(i, j)];
                        m0 += .5 * a.bz * a.bz;
                        heat0 += 1.5;
                    }
                ni_rhs(u, r, g, n, path);
                double err = 0, magnetic_rate = 0, energy_rate = 0;
                for (int j = g.j_begin(); j < g.j_end(); ++j)
                    for (int i = g.i_begin(); i < g.i_end(); ++i) {
                        const int k = u.index(i, j);
                        const double x = vertical ? g.get_y(j) : g.get_x(i);
                        const double heat = .1 * std::pow(.1 * 2 * pi * std::cos(2 * pi * x), 2);
                        err = std::max(err, std::abs(r.energy[k] - u.bz[k] * r.bz[k] - heat));
                        magnetic_rate += u.bz[k] * r.bz[k];
                        energy_rate += r.energy[k];
                    }
                EXPECT_LT(err, 4e-4);
                EXPECT_LT(magnetic_rate, 0);
                EXPECT_NEAR(energy_rate, 0, 1e-10);
                double t = 0;
                const double end = .05, dt0 = .1 * std::pow(1. / 64, 2) / .1;
                while (t < end) {
                    const double dt = std::min(dt0, end - t);
                    ni_rhs(u, r, g, n, path);
                    field_xpay(stage, u, dt, r);
                    ni_rhs(stage, r, g, n, path);
                    field_ssp_rk2_combine(u, stage, r, dt);
                    t += dt;
                }
                double amp = 0, e1 = 0, m1 = 0, heat1 = 0;
                for (int j = g.j_begin(); j < g.j_end(); ++j)
                    for (int i = g.i_begin(); i < g.i_end(); ++i) {
                        const int k = u.index(i, j);
                        const double x = vertical ? g.get_y(j) : g.get_x(i);
                        amp += 2 * (u.bz[k] - 1) * std::sin(2 * pi * x) / (g.nx * g.ny);
                        e1 += u.energy[k];
                        m1 += .5 * u.bz[k] * u.bz[k];
                        heat1 += u.energy[k] - .5 * u.bz[k] * u.bz[k];
                    }
                EXPECT_NEAR(amp, .1 * std::exp(-.1 * 4 * pi * pi * end), 6e-5);
                EXPECT_NEAR(e1, e0, 1e-9);
                EXPECT_LT(m1, m0);
                EXPECT_GT(heat1, heat0);
                EXPECT_NEAR(heat1 - heat0, m0 - m1, 1e-9);
            }
}

TEST(PhysicalNonideal, ParallelCurrentAndHallSpatialEnergy)
{
    Grid2D g(64, 4, 0, 1, 0, 1);
    StateField u(g.get_size_x(), g.get_size_y()), r(u.nx, u.ny);
    // Force-free helix: curl B = -k B. AD must vanish, including discrete curl.
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            double x = 2 * pi * g.get_x(i);
            u.set_state(i, j,
                        to_conservative({1, 0, 0, 0, 1, 0, std::cos(x), std::sin(x), 0}, 5. / 3.));
        }
    ni_rhs(u, r, g, NonIdealConfig::with_ambipolar(.1), 0);
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            int k = u.index(i, j);
            EXPECT_NEAR(r.by[k], 0, 1e-11);
            EXPECT_NEAR(r.bz[k], 0, 1e-11);
            EXPECT_NEAR(r.energy[k], 0, 1e-11);
            u.bx[k] = .7;
            u.energy[k] += .5 * .7 * .7;
        }
    ni_rhs(u, r, g, NonIdealConfig::with_hall(.2), 0);
    double rate = 0, total = 0, magnitude = 0;
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            int k = u.index(i, j);
            rate += u.bx[k] * r.bx[k] + u.by[k] * r.by[k] + u.bz[k] * r.bz[k];
            total += r.energy[k];
            magnitude += std::abs(r.by[k]) + std::abs(r.bz[k]);
        }
    EXPECT_GT(magnitude, 1);
    EXPECT_NEAR(rate, 0, 1e-10);
    EXPECT_NEAR(total, 0, 1e-10);
}

TEST(DiskPhysics, SourcesAndShearBoundaries)
{
    Grid2D g(8, 8, -.5, .5, -1, 1);
    DiskConfig d;
    StateField u(g.get_size_x(), g.get_size_y()), r(u.nx, u.ny);
    initialize_disk(u, g, d);
    add_disk_sources(u, r, g, d);
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            int k = u.index(i, j);
            EXPECT_NEAR(r.mx[k], 0, 1e-15);
            EXPECT_NEAR(r.my[k], -u.rho[k] * g.get_y(j), 1e-15);
            EXPECT_DOUBLE_EQ(r.energy[k], 0);
        }
    const int i = g.ng, j = g.ng, k = u.index(i, j);
    u.mx[k] = .3 * u.rho[k];
    u.mz[k] += .2 * u.rho[k];
    StateField r2(u.nx, u.ny);
    add_disk_sources(u, r2, g, d);
    EXPECT_NEAR(r2.mx[k], -.4 * u.rho[k], 1e-14);
    EXPECT_NEAR(r2.mz[k], .6 * u.rho[k], 1e-14);
    apply_disk_boundaries(u, g, d);
    const auto a = to_primitive(u.get_state(g.i_end(), j), d.physics.gamma);
    EXPECT_NEAR(a.vz, .2 + d.physics.q * g.get_x(g.i_end()), 1e-14);
}

TEST(DiskPhysics, ThreeOrbitsAndRefinement)
{
    double previous = 1e9;
    for (int n : {16, 32, 64}) {
        Grid2D g(4, n, -.25, .25, -2, 2);
        DiskConfig d;
        StateField u(g.get_size_x(), g.get_size_y());
        DiskWorkspace w(g);
        initialize_disk(u, g, d);
        solve_disk(u, g, d, w, 6 * pi);
        double maxv = 0, err = 0;
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i) {
                auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
                auto b = d.equilibrium(g.get_x(i), g.get_y(j));
                maxv = std::max(maxv, std::abs(a.vy));
                err = std::max(err, std::abs(a.rho / b.rho - 1));
            }
        std::cout << "disk balanced ny=" << n << " orbits=3 max_vvertical=" << maxv
                  << " max_relative_rho=" << err << '\n';
        EXPECT_LT(maxv, 1e-10);
        EXPECT_LT(err, 1e-10);
        // Uncorrected operator must converge toward the analytic stationary atmosphere.
        d.well_balanced = false;
        initialize_disk(u, g, d);
        solve_disk(u, g, d, w, 6 * pi);
        double error = 0, flux = 0;
        maxv = 0;
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i) {
                auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
                auto b = d.equilibrium(g.get_x(i), g.get_y(j));
                error += std::abs(a.rho - b.rho) / (g.nx * g.ny);
                maxv = std::max(maxv, std::abs(a.vy));
                flux = std::max(flux, std::abs(a.rho * a.vy));
            }
        std::cout << "disk unbalanced ny=" << n << " orbits=3 L1rho=" << error
                  << " max_vvertical=" << maxv << " max_rho_v=" << flux << '\n';
        EXPECT_LT(error, previous * .8);
        EXPECT_LT(maxv, .1);
        previous = error;
    }
}

TEST(DiskPhysics, PerturbationsAreEvolved)
{
    Grid2D g(4, 32, -.25, .25, -2, 2);
    DiskConfig d;
    StateField u(g.get_size_x(), g.get_size_y());
    DiskWorkspace w(g);
    initialize_disk(u, g, d);
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
            a.vy = 1e-3 * std::cos(pi * g.get_y(j) / 4);
            u.set_state(i, j, to_conservative(a, d.physics.gamma));
        }
    solve_disk(u, g, d, w, .1);
    double motion = 0, change = 0;
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            int k = u.index(i, j);
            motion += std::abs(u.my[k]);
            change += std::abs(u.rho[k] - d.equilibrium(g.get_x(i), g.get_y(j)).rho);
        }
    EXPECT_GT(motion, 1e-3);
    EXPECT_GT(change, 1e-4);
}

TEST(DPDMExport, GaussianUnitsAndOrientation)
{
    DPDMUnits units{1e13, 1e-10, 1e5, 2.34};
    EXPECT_NEAR(units.magnetic_gauss() * units.magnetic_gauss() / (8 * pi), .5 * units.pressure(),
                1e-14);
    EXPECT_NEAR(units.current_statA_cm2() * units.electric_statV_cm(),
                units.pressure() / units.time_s(), 1e-20);
    Grid2D g(4, 4, -.5, .5, -1, 1);
    DiskConfig d;
    StateField u(g.get_size_x(), g.get_size_y());
    initialize_disk(u, g, d);
    std::ostringstream csv, json;
    export_dpdm(csv, json, u, g, d, units, 2);
    EXPECT_NE(json.str().find("Gaussian CGS"), std::string::npos);
    std::istringstream lines(csv.str());
    std::string line;
    std::getline(lines, line);
    std::getline(lines, line);
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    std::vector<double> a;
    double v;
    while (row >> v)
        a.push_back(v);
    ASSERT_EQ(a.size(), 19u);
    const auto eq = d.equilibrium(g.get_x(g.ng), g.get_y(g.ng));
    EXPECT_DOUBLE_EQ(a[3], 2 * units.time_s());
    EXPECT_NEAR(a[8], -eq.vz * 1e5, 1e-10);
    EXPECT_NEAR(a[12], d.B_vertical * units.magnetic_gauss(), 1e-14);
    EXPECT_NEAR(a[6], units.mean_molecular_weight * 1.6735575e-24 * 1e10 / 1.380649e-16, 1e-10);
    for (int k = 13; k < 19; ++k)
        EXPECT_NEAR(a[k], 0, 1e-14);
}

TEST(DiskPhysics, EpicyclicMotion)
{
    double previous = 1;
    for (int n : {32, 64}) {
        Grid2D g(8, n, -.5, .5, -2, 2);
        DiskConfig d;
        StateField u(g.get_size_x(), g.get_size_y());
        DiskWorkspace w(g);
        initialize_disk(u, g, d);
        constexpr double amplitude = 1e-3;
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i) {
                auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
                a.vx = amplitude;
                u.set_state(i, j, to_conservative(a, d.physics.gamma));
            }
        solve_disk(u, g, d, w, 1.);
        // κ²=2(2-q)Ω²=1. Sign of delta-vz is positive in the solver basis.
        double ex = 0, ez = 0;
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i) {
                auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
                ex = std::max(ex, std::abs(a.vx - amplitude * std::cos(1.)));
                ez = std::max(
                    ez, std::abs(a.vz - d.physics.q * g.get_x(i) - .5 * amplitude * std::sin(1.)));
            }
        const double error = std::max(ex, ez);
        std::cout << "epicycle ny=" << n << " max_velocity_error=" << error << '\n';
        EXPECT_LT(error, 3e-6);
        EXPECT_LT(error, .6 * previous);
        previous = error;
    }
}

TEST(DiskPhysics, MagneticShearSign)
{
    Grid2D g(8, 32, -.5, .5, -2, 2);
    DiskConfig d;
    StateField u(g.get_size_x(), g.get_size_y()), r(u.nx, u.ny);
    DiskWorkspace w(g);
    initialize_disk(u, g, d);
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            int k = u.index(i, j);
            u.bx[k] = .01;
            u.energy[k] += .5 * .01 * .01;
        }
    disk_rhs(u, r, g, d, w, 2.);
    // d B_z(solver)/dt = +q Ω B_x. Avoid the vertical reflecting walls.
    for (int i = g.i_begin(); i < g.i_end(); ++i)
        EXPECT_NEAR(r.bz[u.index(i, g.ng + g.ny / 2)], .015, 1e-12);
}

TEST(DPDMExport, NonzeroCurrentAndElectricField)
{
    Grid2D g(8, 16, -.5, .5, -1, 1);
    DiskConfig d;
    d.physics.nonideal = NonIdealConfig::with_ohmic(.3);
    StateField u(g.get_size_x(), g.get_size_y());
    initialize_disk(u, g, d);
    // Bz = a*y: Jx=a; nonzero E and current must receive distinct CGS factors.
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            int k = u.index(i, j);
            u.bz[k] = .2 * g.get_y(j);
            u.energy[k] += .5 * u.bz[k] * u.bz[k];
        }
    DPDMUnits units{1e13, 1e-10, 1e5, 2.34};
    std::ostringstream csv, meta;
    export_dpdm(csv, meta, u, g, d, units, 0);
    std::istringstream lines(csv.str());
    std::string line;
    // Skip header and first two interior rows (adjacent to vertical BC).
    for (int n = 0; n <= 2 * g.nx; ++n)
        std::getline(lines, line);
    std::getline(lines, line);
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    std::vector<double> a;
    double v;
    while (row >> v)
        a.push_back(v);
    ASSERT_EQ(a.size(), 19u);
    EXPECT_NEAR(a[13] / units.current_statA_cm2(), .2, 1e-14);
    EXPECT_NEAR(a[16] / units.electric_statV_cm(), .06, 1e-14);
    EXPECT_NEAR(a[11] / units.magnetic_gauss(), -.2 * g.get_y(g.ng + 2), 1e-14);
}

TEST(PhysicalNonideal, CoupledFluidDecayConverges)
{
    for (bool ad : {false, true}) {
        double previous = 1;
        for (int n : {32, 64}) {
            Grid2D g(n, 4, 0, 1, 0, 1);
            StateField u(g.get_size_x(), g.get_size_y());
            TimeIntegratorWorkspace w(g);
            for (int j = g.j_begin(); j < g.j_end(); ++j)
                for (int i = g.i_begin(); i < g.i_end(); ++i)
                    u.set_state(i, j,
                                to_conservative({1, 0, 0, 0, 1, 0, 0,
                                                 .01 + 1e-3 * std::sin(2 * pi * g.get_x(i)), 0},
                                                5. / 3.));
            SolveParams p;
            p.t_end = .05;
            p.cfl = .3;
            p.limiter = SlopeLimiter::MC;
            p.nonideal = ad ? NonIdealConfig::with_ambipolar(.1) : NonIdealConfig::with_ohmic(.1);
            solve(u, w, g,
                  BoundaryConditions(BoundaryConditionType::Periodic,
                                     BoundaryConditionType::Periodic),
                  p);
            double amp = 0;
            for (int j = g.j_begin(); j < g.j_end(); ++j)
                for (int i = g.i_begin(); i < g.i_end(); ++i)
                    amp += 2 * u.bz[u.index(i, j)] * std::sin(2 * pi * g.get_x(i)) / (g.nx * g.ny);
            double error = std::abs(amp - 1e-3 * std::exp(-.1 * 4 * pi * pi * .05));
            EXPECT_LT(error, 5e-6);
            EXPECT_LT(error, .65 * previous);
            previous = error;
        }
    }
}

TEST(DiskPhysics, ClosedWallsConservePerturbedMass)
{
    Grid2D g(8, 32, -.5, .5, -2, 2);
    DiskConfig d;
    StateField u(g.get_size_x(), g.get_size_y()), r(u.nx, u.ny);
    DiskWorkspace w(g);
    initialize_disk(u, g, d);
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            auto a = to_primitive(u.get_state(i, j), d.physics.gamma);
            a.rho *= 1 + .01 * std::sin(2 * g.get_y(j));
            a.pressure *= 1 + .02 * std::cos(g.get_y(j));
            a.vy = .003;
            u.set_state(i, j, to_conservative(a, d.physics.gamma));
        }
    for (bool balanced : {false, true}) {
        d.well_balanced = balanced;
        disk_rhs(u, r, g, d, w, 2.);
        double rate = 0;
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i)
                rate += r.rho[r.index(i, j)] * g.dx * g.dy;
        EXPECT_NEAR(rate, 0, 1e-13);
    }
}
