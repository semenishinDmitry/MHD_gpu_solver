#pragma once

#include "mhd/disk.hpp"
#include <iomanip>
#include <numbers>
#include <ostream>

// Gaussian CGS. These scales must be supplied by the DPDM application;
// they are not inferred from dimensionless MHD variables.
struct DPDMUnits {
    double length_cm;
    double density_g_cm3;
    double velocity_cm_s;
    double mean_molecular_weight;

    void validate() const
    {
        for (double x : {length_cm, density_g_cm3, velocity_cm_s, mean_molecular_weight})
            if (!(x > 0) || !std::isfinite(x))
                throw std::invalid_argument("Invalid CGS normalization");
    }
    double time_s() const
    {
        return length_cm / velocity_cm_s;
    }
    double pressure() const
    {
        return density_g_cm3 * velocity_cm_s * velocity_cm_s;
    }
    double magnetic_gauss() const
    {
        return std::sqrt(4 * std::numbers::pi * pressure());
    }
    double current_statA_cm2() const
    {
        return 2.99792458e10 * magnetic_gauss() / (4 * std::numbers::pi * length_cm);
    }
    double electric_statV_cm() const
    {
        return velocity_cm_s * magnetic_gauss() / 2.99792458e10;
    }
};

// CSV contains physical disk components (R,phi,Z), not solver components.
// Local rotating-frame velocities include Keplerian shear, not orbital Ω R0.
// This exports E_ni only; total E = -v×B/c + E_ni in Gaussian CGS.
// Caller provides separate streams for CSV and its JSON sidecar.
inline void export_dpdm(std::ostream& csv, std::ostream& metadata, const StateField& state,
                        const Grid2D& g, const DiskConfig& d, const DPDMUnits& units,
                        double time_code)
{
    units.validate();
    d.validate(g);
    if (!std::isfinite(time_code) || time_code < 0 || state.nx != g.get_size_x() ||
        state.ny != g.get_size_y())
        throw std::invalid_argument("Invalid DPDM state/time");
    auto u = state;
    apply_disk_boundaries(u, g, d);
    RHSWorkspace w(u.nx, u.ny);
    fill_primitives(u, w.prim, d.physics.gamma);
    compute_current(w.prim, g, w.Jx.data(), w.Jy.data(), w.Jz.data());
    const double L = units.length_cm, V = units.velocity_cm_s, D = units.density_g_cm3;
    const double P = units.pressure(), B = units.magnetic_gauss();
    const double J = units.current_statA_cm2(), E = units.electric_statV_cm();
    constexpr double mH = 1.6735575e-24, kB = 1.380649e-16;
    csv << std::setprecision(17)
        << "x_R_cm,x_phi_cm,x_Z_cm,time_s,rho_g_cm3,p_dyn_cm2,T_K,v_R_cm_s,v_phi_cm_s,v_Z_cm_s,B_R_"
           "G,B_phi_G,B_Z_G,J_R_statA_cm2,J_phi_statA_cm2,J_Z_statA_cm2,Eni_R_statV_cm,Eni_phi_"
           "statV_cm,Eni_Z_statV_cm\n";
    for (int j = g.j_begin(); j < g.j_end(); ++j)
        for (int i = g.i_begin(); i < g.i_end(); ++i) {
            const auto a = w.prim.get(i, j);
            if (!(a.rho > 0) || !(a.pressure > 0) || !std::isfinite(a.rho) ||
                !std::isfinite(a.pressure))
                throw std::runtime_error("Nonphysical DPDM thermodynamic state");
            const int k = u.index(i, j);
            const Vec3 current{w.Jx[k], w.Jy[k], w.Jz[k]};
            const auto e = nonideal_electric_field(current, {a.bx, a.by, a.bz}, d.physics.nonideal);
            const double T = (a.pressure / a.rho) * V * V * units.mean_molecular_weight * mH / kB;
            csv << g.get_x(i) * L << ",0," << g.get_y(j) * L << ',' << time_code * units.time_s()
                << ',' << a.rho * D << ',' << a.pressure * P << ',' << T << ',' << a.vx * V << ','
                << -a.vz * V << ',' << a.vy * V << ',' << a.bx * B << ',' << -a.bz * B << ','
                << a.by * B << ',' << current.x * J << ',' << -current.z * J << ',' << current.y * J
                << ',' << e.x * E << ',' << -e.z * E << ',' << e.y * E << '\n';
        }
    const auto& n = d.physics.nonideal;
    metadata << std::setprecision(17) << std::boolalpha << "{\n  \"schema\":\"mhd-dpdm-cgs-v1\",\n"
             << "  \"unit_system\":\"Gaussian CGS\",\n"
             << "  \"solver_axes\":[\"radial\",\"vertical\",\"minus_azimuth\"],\n"
             << "  \"export_axes\":[\"radial\",\"azimuth\",\"vertical\"],\n"
             << "  \"vector_map\":\"(a_x,-a_z,a_y), determinant +1\",\n"
             << "  \"invariant_axis\":\"azimuth; x_phi=0 is representative plane\",\n"
             << "  \"position_frame\":\"offsets from box centre; no global R0 supplied\",\n"
             << "  \"velocity_frame\":\"local rotating frame, total shear included; no orbital "
                "boost\",\n"
             << "  \"electric_field\":\"nonideal only, Gaussian statV/cm\",\n"
             << "  \"current\":\"physical c curl(B)/(4 pi), statA/cm^2\",\n"
             << "  \"temperature\":\"ideal gas, mu in hydrogen-atom masses\",\n"
             << "  \"eos\":\"adiabatic evolution; initially isothermal\",\n"
             << "  \"boundaries\":\"radial shear-periodic; vertical hydrostatic reflecting\",\n"
             << "  \"length_cm\":" << L << ",\n  \"density_g_cm3\":" << D
             << ",\n  \"velocity_cm_s\":" << V << ",\n  \"time_unit_s\":" << units.time_s()
             << ",\n  \"pressure_unit_dyn_cm2\":" << P << ",\n  \"magnetic_unit_G\":" << B
             << ",\n  \"current_unit_statA_cm2\":" << J << ",\n  \"electric_unit_statV_cm\":" << E
             << ",\n  \"diffusivity_unit_cm2_s\":" << L * V
             << ",\n  \"mu\":" << units.mean_molecular_weight
             << ",\n  \"code_mu0\":1,\n  \"time_code\":" << time_code
             << ",\n  \"gamma\":" << d.physics.gamma << ",\n  \"Omega_code\":" << d.physics.Omega
             << ",\n  \"Omega_s_inverse\":" << d.physics.Omega / units.time_s()
             << ",\n  \"q\":" << d.physics.q << ",\n  \"rho_mid_code\":" << d.rho_mid
             << ",\n  \"cs2_code\":" << d.cs2 << ",\n  \"B_vertical_code\":" << d.B_vertical
             << ",\n  \"well_balanced\":" << d.well_balanced << ",\n  \"ohmic_enabled\":" << n.ohmic
             << ",\n  \"hall_enabled\":" << n.hall << ",\n  \"ambipolar_enabled\":" << n.ambipolar
             << ",\n  \"eta_ohmic_code\":" << n.eta_ohm << ",\n  \"eta_hall_code\":" << n.eta_hall
             << ",\n  \"eta_ambipolar_code\":" << n.eta_ambipolar << ",\n  \"nx\":" << g.nx
             << ",\n  \"ny\":" << g.ny << ",\n  \"x_bounds_code\":[" << g.x_min << ',' << g.x_max
             << "],\n  \"height_bounds_code\":[" << g.y_min << ',' << g.y_max << "]\n}\n";
    if (!csv || !metadata)
        throw std::runtime_error("DPDM export write failed");
}
