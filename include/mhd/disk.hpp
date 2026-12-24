#pragma once

#include "mhd/hll.hpp"
#include "mhd/mhd_physics.hpp"
#include "mhd/reconstruction.hpp"
#include "mhd/time_integrator.hpp"

// CPU fp64 axisymmetric shearing box. Right-handed solver axes:
// (x,y,z) = (radial, vertical, minus azimuth); rotation vector = (0,Omega,0).
// Velocities are TOTAL rotating-frame velocities, including vz = q Omega x.
struct DiskConfig {
    MHDConfig physics;
    double rho_mid = 1.0;
    double cs2 = 1.0; // isothermal INITIAL equilibrium; evolution is adiabatic
    double B_vertical = 0.1;
    bool well_balanced = true;

    DiskConfig()
    {
        physics.Omega = 1.0;
        physics.q = 1.5;
    }

    void validate(const Grid2D& g) const
    {
        if (g.ng < 2 || g.nx < g.ng || g.ny < g.ng || !(g.dx > 0) || !(g.dy > 0) ||
            !std::isfinite(g.dx) || !std::isfinite(g.dy) || !std::isfinite(g.x_min) ||
            !std::isfinite(g.y_min) || !(physics.Omega > 0) || !std::isfinite(physics.Omega) ||
            !std::isfinite(physics.q) || !(physics.gamma > 1) || !std::isfinite(physics.gamma) ||
            !(rho_mid > 0) || !std::isfinite(rho_mid) || !(cs2 > 0) || !std::isfinite(cs2) ||
            !std::isfinite(B_vertical))
            throw std::invalid_argument("Invalid disk configuration/grid");
        const auto& n = physics.nonideal;
        if (!std::isfinite(n.eta_ohm) || !std::isfinite(n.eta_hall) ||
            !std::isfinite(n.eta_ambipolar) || n.eta_ohm < 0 || n.eta_ambipolar < 0)
            throw std::invalid_argument("Disk diffusivities must be finite; Ohmic/AD >= 0");
    }

    MHDPrimitive equilibrium(double x, double height) const
    {
        MHDPrimitive w{};
        w.rho = rho_mid * std::exp(-0.5 * physics.Omega * physics.Omega * height * height / cs2);
        w.pressure = cs2 * w.rho;
        w.vz = physics.q * physics.Omega * x;
        w.by = B_vertical;
        return w;
    }
};

inline void initialize_disk(StateField& u, const Grid2D& g, const DiskConfig& d)
{
    d.validate(g);
    if (u.nx != g.get_size_x() || u.ny != g.get_size_y())
        throw std::invalid_argument("Disk state/grid mismatch");
    for (int j = 0; j < u.ny; ++j)
        for (int i = 0; i < u.nx; ++i) {
            const auto w = d.equilibrium(g.get_x(i), g.get_y(j));
            if (!(w.rho > 0))
                throw std::invalid_argument("Disk atmosphere underflow");
            u.set_state(i, j, to_conservative(w, d.physics.gamma));
        }
}

// Radial periodic perturbations with shear offset (axisymmetry removes azimuthal remap).
// Vertical closed, hydrostatic reflecting walls: rho/rho_eq and p/p_eq even,
// vy, Bx, Bz, psi odd; vx,vz,By even. No imposed vertical mass flux.
// These are equilibrium-test boundaries, NOT wind-launching boundaries.
inline void apply_disk_boundaries(StateField& u, const Grid2D& g, const DiskConfig& d)
{
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = 0; i < u.nx; ++i) {
            if (i >= g.i_begin() && i < g.i_end())
                continue;
            const int src = g.ng + ((i - g.ng) % g.nx + g.nx) % g.nx;
            auto w = to_primitive(u.get_state(src, j), d.physics.gamma);
            w.vz += d.physics.q * d.physics.Omega * (g.get_x(i) - g.get_x(src));
            u.set_state(i, j, to_conservative(w, d.physics.gamma));
        }
    for (int j = 0; j < u.ny; ++j) {
        if (j >= g.j_begin() && j < g.j_end())
            continue;
        const int src = j < g.ng ? 2 * g.ng - 1 - j : 2 * g.j_end() - 1 - j;
        for (int i = 0; i < u.nx; ++i) {
            auto w = to_primitive(u.get_state(i, src), d.physics.gamma);
            const auto a = d.equilibrium(g.get_x(i), g.get_y(j));
            const auto b = d.equilibrium(g.get_x(i), g.get_y(src));
            w.rho *= a.rho / b.rho;
            w.pressure *= a.pressure / b.pressure;
            w.vy = -w.vy;
            w.bx = -w.bx;
            w.bz = -w.bz;
            w.psi = -w.psi;
            u.set_state(i, j, to_conservative(w, d.physics.gamma));
        }
    }
}

inline void add_disk_sources(const StateField& u, StateField& r, const Grid2D& g,
                             const DiskConfig& d)
{
    const double o = d.physics.Omega;
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            const int k = u.index(i, j);
            const double ax = 2 * d.physics.q * o * o * g.get_x(i);
            const double ay = -o * o * g.get_y(j);
            r.mx[k] += -2 * o * u.mz[k] + u.rho[k] * ax;
            r.my[k] += u.rho[k] * ay;
            r.mz[k] += 2 * o * u.mx[k];
            // Coriolis does no work. E excludes tidal/gravitational potential.
            r.energy[k] += u.mx[k] * ax + u.my[k] * ay;
        }
}

// Hydrostatic ghost density differs across a wall, so HLL alone would leak
// mass through its numerical diffusion. Replace the boundary flux explicitly.
inline void enforce_disk_wall_fluxes(StateField& r, const Grid2D& g, const DiskConfig& d,
                                     const RHSWorkspace& w, double ch)
{
    const auto& p = w.prim;
    auto out = detail::state_ptrs(r);
    for (int jf : {g.j_begin(), g.j_end()}) {
        const int jc = jf == g.j_begin() ? jf : jf - 1;
        const double sign = jf == g.j_begin() ? 1.0 / g.dy : -1.0 / g.dy;
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            MHDPrimitive lo, hi;
            muscl_interface_y(p.get(i, jf - 2), p.get(i, jf - 1), p.get(i, jf), p.get(i, jf + 1),
                              SlopeLimiter::MC, lo, hi);
            auto old = hll_flux_y(lo, hi, d.physics.gamma, ch);
            MHDPrimitive face{};
            face.rho = .5 * (lo.rho + hi.rho);
            face.pressure = .5 * (lo.pressure + hi.pressure);
            face.vx = .5 * (lo.vx + hi.vx);
            face.vz = .5 * (lo.vz + hi.vz);
            face.by = .5 * (lo.by + hi.by);
            auto wall = physical_flux_y(face, d.physics.gamma, ch);
            if (d.physics.nonideal.any()) {
                const int l = p.index(i, jf - 1), h = p.index(i, jf);
                const auto J = avg3(w.Jx[l], w.Jy[l], w.Jz[l], w.Jx[h], w.Jy[h], w.Jz[h]);
                const auto B = avg3(p.bx[l], p.by[l], p.bz[l], p.bx[h], p.by[h], p.bz[h]);
                const auto E = nonideal_electric_field(J, B, d.physics.nonideal);
                old.bx += E.z;
                old.bz -= E.x;
                old.energy += E.z * B.x - E.x * B.z;
                const auto Ew = nonideal_electric_field(J, {0, face.by, 0}, d.physics.nonideal);
                wall.bx += Ew.z;
                wall.bz -= Ew.x;
                // Wall normal Poynting flux is zero because tangential B=0.
            }
            const std::array<double, 9> before{old.rho, old.mx, old.my, old.mz, old.energy,
                                               old.bx,  old.by, old.bz, old.psi};
            const std::array<double, 9> after{wall.rho, wall.mx, wall.my, wall.mz, wall.energy,
                                              wall.bx,  wall.by, wall.bz, wall.psi};
            for (int c = 0; c < 9; ++c)
                out[c][r.index(i, jc)] += sign * (after[c] - before[c]);
        }
    }
}

struct DiskWorkspace {
    TimeIntegratorWorkspace rk;
    StateField equilibrium, equilibrium_rhs;
    explicit DiskWorkspace(const Grid2D& g)
        : rk(g), equilibrium(g.get_size_x(), g.get_size_y()),
          equilibrium_rhs(g.get_size_x(), g.get_size_y())
    {
    }
};

inline void disk_rhs(StateField& u, StateField& r, const Grid2D& g, const DiskConfig& d,
                     DiskWorkspace& w, double ch)
{
    apply_disk_boundaries(u, g, d);
    compute_rhs(u, r, g, w.rk.rhs_work, d.physics.gamma, ch, 0.1, SlopeLimiter::MC,
                d.physics.nonideal);
    enforce_disk_wall_fluxes(r, g, d, w.rk.rhs_work, ch);
    add_disk_sources(u, r, g, d);
    if (d.well_balanced) {
        // Equilibrium residual subtraction: L_h(U)-L_h(Ueq). The subtracted
        // truncation error vanishes on refinement. This is not a velocity reset.
        initialize_disk(w.equilibrium, g, d);
        apply_disk_boundaries(w.equilibrium, g, d);
        compute_rhs(w.equilibrium, w.equilibrium_rhs, g, w.rk.rhs_work, d.physics.gamma, ch, 0.1,
                    SlopeLimiter::MC, d.physics.nonideal);
        enforce_disk_wall_fluxes(w.equilibrium_rhs, g, d, w.rk.rhs_work, ch);
        add_disk_sources(w.equilibrium, w.equilibrium_rhs, g, d);
        auto out = detail::state_ptrs(r);
        auto eq = detail::state_ptrs(w.equilibrium_rhs);
        for (int j = g.j_begin(); j < g.j_end(); ++j)
            for (int i = g.i_begin(); i < g.i_end(); ++i)
                for (int c = 0; c < 9; ++c)
                    out[c][u.index(i, j)] -= eq[c][u.index(i, j)];
    }
}

inline void disk_step(StateField& u, const Grid2D& g, const DiskConfig& d, DiskWorkspace& w,
                      double dt, double ch)
{
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("Invalid disk dt");
    disk_rhs(u, w.rk.rhs, g, d, w, ch);
    field_xpay(w.rk.U_star, u, dt, w.rk.rhs);
    disk_rhs(w.rk.U_star, w.rk.rhs, g, d, w, ch);
    field_ssp_rk2_combine(u, w.rk.U_star, w.rk.rhs, dt);
    apply_disk_boundaries(u, g, d);
}

inline SolveResult solve_disk(StateField& u, const Grid2D& g, const DiskConfig& d, DiskWorkspace& w,
                              double t_end, double cfl = 0.3)
{
    d.validate(g);
    if (!(t_end >= 0) || !std::isfinite(t_end) || !(cfl > 0 && cfl <= 0.5))
        throw std::invalid_argument("Invalid disk duration/CFL");
    for (const auto* state : {&u, &w.rk.U_star, &w.rk.rhs, &w.equilibrium, &w.equilibrium_rhs})
        if (state->nx != g.get_size_x() || state->ny != g.get_size_y())
            throw std::invalid_argument("Disk state/workspace mismatch");
    apply_disk_boundaries(u, g, d);
    SolveResult result{};
    while (result.t < t_end) {
        const auto c = compute_cfl_dt(u, g, d.physics.gamma, cfl, d.physics.nonideal);
        // Resolve rotation explicitly as well as magnetosonic/diffusive CFL.
        const double dt = std::min({c.dt, 0.05 / d.physics.Omega, t_end - result.t});
        if (!(dt > 0) || !std::isfinite(dt) || result.t + dt == result.t)
            throw std::runtime_error("Disk timestep invalid/stalled");
        disk_step(u, g, d, w, dt, c.c_h);
        result.t += dt;
        result.c_h = c.c_h;
        ++result.steps;
    }
    return result;
}
