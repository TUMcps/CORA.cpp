// power_system - power grids as differential-algebraic systems, read from MATPOWER case files
//
// A grid is its buses (generators, loads, buses that are inputs), the admittance matrix Y = G + jB
// and the loads; generators follow the one-axis model with a turbine governor.
// load_power_system_case reads a MATPOWER case file (mpc.baseMVA, mpc.bus, mpc.branch) with fixed
// generator parameters; power_system2cora returns the NonlinDASys: states (delta, omega, P_m) of
// every generator, algebraic variables (E, the voltages of the load buses, the phases but that of
// the slack bus), inputs (the power set points P_c, the voltages and phases of the input buses, a
// disturbance of the active power of every bus).
//
// Syntax:
//           PowerSystemCase grid = load_power_system_case("case14.m");
//           NonlinDASys sys = power_system2cora(grid);
//
// See also: nonlin_das_sys.h
//
// References:
//    [1] R. Zimmerman et al. "MATPOWER: Steady-state operations, planning, and analysis tools for
//        power systems research and education", IEEE Transactions on Power Systems 26(1), 2011.
//    [2] P. Sauer, M. Pai. "Power System Dynamics and Stability", Prentice Hall, 1998.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: converter/powerSystem2cora/loadPowerSystemCase.m
// CORA: converter/powerSystem2cora/powerSystem2cora.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The parameters of the generators, one value per generator (omega_s: one for the grid).
struct GeneratorParameters {
    double omega_s = 0;        ///< the synchronous speed
    std::vector<double> D;     ///< the damping of each generator
    std::vector<double> M;     ///< the inertia of each generator
    std::vector<double> R_d;   ///< the droop of each governor
    std::vector<double> T_sv;  ///< the time constant of each governor
    std::vector<double> Y_m;   ///< the magnitude of each internal admittance
    std::vector<double> Psi_g; ///< the angle of each internal admittance
};

/// A power grid; bus numbers are positions in Pd (0-based).
struct PowerSystemCase {
    std::string name;               ///< the name of the grid
    std::vector<int64_t> generator; ///< the generator buses, the slack bus first
    std::vector<int64_t> load;      ///< the load buses
    std::vector<int64_t> input;     ///< the buses whose voltage and phase are inputs
    std::vector<int64_t> slack;     ///< the slack bus (at most one), a generator bus
    std::vector<int64_t> fault;     ///< generator buses that are short-circuited
    Tensor G;                       ///< the real part of the admittance Y (N, N)
    Tensor B;                       ///< the imaginary part of the admittance Y (N, N)
    std::vector<double> Pd;         ///< the active loads in p.u. (N)
    std::vector<double> Qd;         ///< the reactive loads in p.u. (N)
    std::vector<double> VM;         ///< the voltage magnitudes of the case (N)
    GeneratorParameters parameters; ///< the generators, in the order of `generator`
};

/// The grid of a MATPOWER case file (.m) with fixed generator parameters; the name defaults to
/// that of the file.
PowerSystemCase load_power_system_case(const std::string &file, const std::string &name = "");

/// The differential-algebraic system of the grid.
NonlinDASys power_system2cora(const PowerSystemCase &grid);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
