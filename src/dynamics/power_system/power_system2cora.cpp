// power_system2cora - the differential-algebraic system of a power grid
//
// The buses are reordered as generators, loads and inputs. States: the rotor angles delta, the
// speeds omega and the mechanical powers P_m of the generators. Algebraic variables y: the internal
// voltages E of the generators, the voltages of the load buses and the phases of all buses but the
// first generator when there is a slack bus (its phase is 0). Inputs u: the set points P_c, the
// voltages and phases of the input buses, and a disturbance P_w of the active power of every other
// bus. The constraints are the balances of active and reactive power; with a slack bus its two
// balances are added to one. A short-circuited generator bus has the voltage as its algebraic
// variable in place of E, and no admittance to the generator. Raises Error::wrong_value for a grid
// whose lists, loads or matrices do not fit, Error::not_supported for a fault at a bus without a
// generator.
//
// Syntax:
//           NonlinDASys sys = power_system2cora(grid);
//
// Inputs:
//           grid - the buses, admittances, loads and generator parameters
//
// Outputs:
//           sys - the system with 3 n_g states, the constraints and n_g + 2 n_i + n_bus inputs
//
// See also: load_power_system_case
//
// References:
//    [1] P. Sauer, M. Pai. "Power System Dynamics and Stability", Prentice Hall, 1998.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: converter/powerSystem2cora/powerSystem2cora.m
// CORA: converter/powerSystem2cora/private/priv_reorderBuses.m
// CORA: converter/powerSystem2cora/private/priv_symPowerVariables.m
// CORA: converter/powerSystem2cora/private/priv_generateConstraintEquations.m
// CORA: converter/powerSystem2cora/private/priv_generateDynamicEquations.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/power_system/power_system.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using tensor::Expr;
using Exprs = std::vector<Expr>;


// The Grid ----------------------------------------------------------------------------------------

/// Raises if the lists, loads or matrices of the grid do not fit each other.
void aux_check_inputs(const PowerSystemCase &grid) {
    // every bus has one role
    const std::size_t N = grid.Pd.size();
    const auto fail = [](const std::string &why) { CORA_FAIL(Error::wrong_value, why); };
    std::vector<int> seen(N, 0);
    for (const auto *list : {&grid.generator, &grid.load, &grid.input}) {
        for (const int64_t i : *list) {
            if (i < 0 || std::size_t(i) >= N || ++seen[std::size_t(i)] > 1) {
                fail("the generator, load and input buses must be distinct bus numbers");
            }
        }
    }
    if (std::count(seen.begin(), seen.end(), 1) != std::ptrdiff_t(N) || N == 0) {
        fail("every bus must be a generator, a load or an input bus");
    }
    const Shape square{int64_t(N), int64_t(N)};
    if (grid.Qd.size() != N || grid.VM.size() != N || grid.G.shape() != square ||
        grid.B.shape() != square) {
        fail("Pd, Qd, VM, G and B must have the number of buses");
    }
    // one parameter per generator, the slack first, faults at generators
    const GeneratorParameters &p = grid.parameters;
    for (const auto *v : {&p.D, &p.M, &p.R_d, &p.T_sv, &p.Y_m, &p.Psi_g}) {
        if (v->size() != grid.generator.size()) {
            fail("the parameters must have one value per generator");
        }
    }
    if (grid.slack.size() > 1 || (grid.slack.size() == 1 &&
                                  (grid.generator.empty() || grid.slack[0] != grid.generator[0]))) {
        fail("the slack bus must be the first generator bus");
    }
    for (const int64_t i : grid.fault) {
        if (std::find(grid.generator.begin(), grid.generator.end(), i) == grid.generator.end()) {
            CORA_FAIL(Error::not_supported, std::string("a fault is at a generator bus"));
        }
    }
}

/// The sizes of the grid and its buses in the order of the system.
struct Grid {
    std::size_t ng, ni, nt; ///< generators, inputs, buses that are no input
    bool slack;
    std::vector<std::size_t> order; ///< the bus of each position
    std::vector<double> G, B, Pd, Qd, VM, Y_m;
    // a short-circuited generator has no admittance
    std::vector<char> fault;
    GeneratorParameters p;

    // the sizes of the system
    std::size_t states() const { return 3 * ng; }
    std::size_t inputs() const { return ng + 2 * ni + nt; }
    std::size_t constraints() const { return 2 * nt - (slack ? 1 : 0); }
};

Grid aux_grid(const PowerSystemCase &c) {
    // the parameters and matrices, then the buses in order of their roles
    Grid g{c.generator.size(),
           c.input.size(),
           c.generator.size() + c.load.size(),
           !c.slack.empty(),
           {},
           c.G.data(),
           c.B.data(),
           c.Pd,
           c.Qd,
           c.VM,
           c.parameters.Y_m,
           std::vector<char>(c.generator.size(), 0),
           c.parameters};
    // generators first, then loads, then inputs
    for (const auto *list : {&c.generator, &c.load, &c.input}) {
        for (const int64_t i : *list) {
            g.order.push_back(std::size_t(i));
        }
    }
    for (std::size_t i = 0; i < g.ng; ++i) {
        if (std::find(c.fault.begin(), c.fault.end(), c.generator[i]) != c.fault.end()) {
            g.fault[i] = 1;
            g.Y_m[i] = 0;
        }
    }
    return g;
}


// The Equations -----------------------------------------------------------------------------------

/// The internal voltages, the voltages and phases of the buses in the order of the system.
struct Variables {
    Exprs E, V, Theta;
};

Variables aux_variables(const Grid &g, const Exprs &y, const Exprs &u) {
    Variables v;
    for (std::size_t i = 0; i < g.ng; ++i) {
        v.E.push_back(g.fault[i] ? Expr(0.0) : y[i]);
        v.V.push_back(g.fault[i] ? y[i] : Expr(g.VM[g.order[i]]));
    }
    for (std::size_t i = g.ng; i < g.nt; ++i) {
        v.V.push_back(y[i]);
    }
    for (std::size_t i = 0; i < g.ni; ++i) {
        v.V.push_back(u[g.ng + i]);
    }
    // the phases follow the voltages in y; that of the slack bus is 0
    std::size_t next = g.nt;
    for (std::size_t i = 0; i < g.nt; ++i) {
        v.Theta.push_back(g.slack && i == 0 ? Expr(0.0) : y[next++]);
    }
    for (std::size_t i = 0; i < g.ni; ++i) {
        v.Theta.push_back(u[g.ng + g.ni + i]);
    }
    return v;
}


// The Powers --------------------------------------------------------------------------------------

/// The angle delta - Theta of generator i, shifted by Psi_g + pi/2.
Expr aux_angle(const Grid &g, const Variables &v, const Exprs &x, std::size_t i) {
    return g.p.Psi_g[i] + std::acos(-1.0) / 2 + x[i] - v.Theta[i];
}

/// The active power of generator i (p.u.); Psi_g = -pi/2 gives Y_m E V sin(delta - Theta).
Expr aux_active(const Grid &g, const Variables &v, const Exprs &x, std::size_t i) {
    const Expr a = g.Y_m[i] * v.E[i] * v.V[i];
    if (g.p.Psi_g[i] == -std::acos(-1.0) / 2) {
        return a * sin(x[i] - v.Theta[i]);
    }
    return a * sin(aux_angle(g, v, x, i)) - g.Y_m[i] * v.V[i] * v.V[i] * std::cos(g.p.Psi_g[i]);
}

/// The reactive power of generator i.
Expr aux_reactive(const Grid &g, const Variables &v, const Exprs &x, std::size_t i) {
    const Expr a = g.Y_m[i] * v.E[i] * v.V[i];
    if (g.p.Psi_g[i] == -std::acos(-1.0) / 2) {
        return a * cos(x[i] - v.Theta[i]) - g.Y_m[i] * v.V[i] * v.V[i];
    }
    return a * cos(aux_angle(g, v, x, i)) + g.Y_m[i] * v.V[i] * v.V[i] * std::sin(g.p.Psi_g[i]);
}

/// The balances of active power, then of reactive power, of every bus that is no input.
Exprs aux_balances(const Grid &g, const Exprs &x, const Exprs &y, const Exprs &u) {
    const Variables v = aux_variables(g, y, u);
    const std::size_t N = g.order.size();
    // the power each bus injects: generator, load and disturbance
    Exprs P(g.nt, Expr(0.0)), Q(g.nt, Expr(0.0));
    for (std::size_t i = 0; i < g.nt; ++i) {
        const std::size_t bus = g.order[i];
        const Expr &Pw = u[g.ng + 2 * g.ni + i];
        Expr gen_P = Expr(0.0), gen_Q = Expr(0.0);
        if (i < g.ng) {
            gen_P = aux_active(g, v, x, i);
            gen_Q = aux_reactive(g, v, x, i);
        }
        P[i] = gen_P - g.Pd[bus] + Pw;
        Q[i] = gen_Q - g.Qd[bus];
    }
    // the power flows through the lines minus the injections
    Exprs out(2 * g.nt, Expr(0.0));
    for (std::size_t i = 0; i < g.nt; ++i) {
        Expr flow_P = Expr(0.0), flow_Q = Expr(0.0);
        for (std::size_t n = 0; n < N; ++n) {
            const std::size_t k = g.order[i] * N + g.order[n];
            const double Y = std::hypot(g.G[k], g.B[k]);
            if (Y == 0.0) {
                continue;
            }
            const Expr a = std::atan2(g.B[k], g.G[k]) + v.Theta[n] - v.Theta[i];
            flow_P = flow_P + v.V[i] * v.V[n] * Y * cos(a);
            flow_Q = flow_Q - v.V[i] * v.V[n] * Y * sin(a);
        }
        out[i] = flow_P - P[i];
        out[g.nt + i] = flow_Q - Q[i];
    }
    // the slack bus: its phase is fixed, so its two balances become one
    if (g.slack) {
        out[0] = out[g.nt] + out[0];
        out.erase(out.begin() + std::ptrdiff_t(g.nt));
    }
    return out;
}

/// The swing equations and the governors of the generators.
Exprs aux_dynamics(const Grid &g, const Exprs &x, const Exprs &y, const Exprs &u) {
    const Variables v = aux_variables(g, y, u);
    const double ws = g.p.omega_s;
    Exprs f;
    for (std::size_t i = 0; i < g.ng; ++i) {
        f.push_back(x[g.ng + i] - ws);
    }
    for (std::size_t i = 0; i < g.ng; ++i) {
        const double M = g.p.M[i];
        f.push_back(-g.p.D[i] / M * (x[g.ng + i] - ws) + 1 / M * x[2 * g.ng + i] -
                    1 / M * aux_active(g, v, x, i));
    }
    for (std::size_t i = 0; i < g.ng; ++i) {
        const double T = g.p.T_sv[i];
        f.push_back(-1 / (T * g.p.R_d[i]) * (x[g.ng + i] - ws) - 1 / T * x[2 * g.ng + i] +
                    1 / T * u[i]);
    }
    return f;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinDASys power_system2cora(const PowerSystemCase &grid) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(grid);
    }
    // 1. the buses in the order generators, loads, inputs
    const Grid g = aux_grid(grid);
    // 2. the system of the dynamics of the generators and the balances of the buses
    return NonlinDASys(
        [&g](const Exprs &x, const Exprs &y, const Exprs &u) { return aux_dynamics(g, x, y, u); },
        [&g](const Exprs &x, const Exprs &y, const Exprs &u) { return aux_balances(g, x, y, u); },
        int64_t(g.states()), int64_t(g.inputs()), int64_t(g.constraints()));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
