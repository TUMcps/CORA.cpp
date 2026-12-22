// nncs_reach_poly_testing - the ARCH-COMP loops of NeurNetContrSys::reach on polynomial zonotopes
//
// The instances of ARCH-COMP with their plants, networks, initial sets and options as the
// benchmark programs of examples/cpp/benchmarks take them, and their comparison with the oracle's
// neurNetContrSys.reachPoly, bit for bit at nearest: per control period the network with its
// errors as independent generators, the joint set of state and output, the steps of alg lin on the
// plant extended by the output (tensor order 2 or 3) and the projection to the plant's states,
// compared at every step. The sets CORA.cpp reaches are those of the public path
// (NeurNetContrSys::reach on a PolyZonotope with the default error_bound, which the closed loop
// takes as loop).
//
// Syntax:
//           test::nncs::aux_compare(instance);
//
// Inputs:
//           instance - the loop, its start box and options, and how far it is compared
//
// See also: test_lean_nncs_reach_poly.cpp, test_lean_nncs_reach_poly_large.cpp,
//           test_lean_nncs_reach_poly_airplane.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include "benchmark_neur_net.h"
#include "benchmark_neur_net_double_pendulum.h"
#include "benchmark_neur_net_tora.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace test::nncs {

using cora::dynamics::ClosedLoopOptions;
using cora::dynamics::NeurNetContrSys;
using cora::dynamics::NonlinearSys;
using cora::dynamics::ReachSet;
using cora::nn::Activation;
using cora::nn::NeuralNetwork;
using cora::nn::PolyMethod;
using cora::sets::PolyZonotope;
using cora::tensor::Expr;

namespace lean = cora::lean;
namespace oracle = test::oracle;

using Vars = std::vector<Expr>;


// The plants that the benchmark programs keep for themselves --------------------------------------

/// Both cars with the air drag on the velocity.
inline NonlinearSys acc() {
    constexpr double u_f = 0.0001, a_lead = -2;
    return {[=](const Vars &x, const Vars &u) {
                return Vars{x[1], x[2], -2.0 * x[2] + 2.0 * a_lead - u_f * pow(x[1], 2),
                            x[4], x[5], -2.0 * x[5] + 2.0 * u[0] - u_f * pow(x[3], 2)};
            },
            6, 1};
}

inline Vars matvec(const std::vector<Vars> &A, const Vars &v) {
    Vars out;
    for (const Vars &row : A) {
        out.push_back(row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
    }
    return out;
}

/// The rigid body of the airplane, 12 states and 6 inputs.
inline NonlinearSys airplane() {
    constexpr double m = 1, g = 1, Ix = 1, Iy = 1, Iz = 1, Ixz = 0;
    // the positions (f1), velocities (f2), angles (f3) and rotation rates (f4)
    return {[=](const Vars &x, const Vars &u) {
                const Expr c9 = cos(x[8]), s9 = sin(x[8]), c8 = cos(x[7]), s8 = sin(x[7]),
                           c7 = cos(x[6]), s7 = sin(x[6]);
                const Expr zero(0.0), one(1.0);
                // the positions: the rotation of the body velocities
                const Vars f1 =
                    matvec({{c9, -1.0 * s9, zero}, {s9, c9, zero}, {zero, zero, one}},
                           matvec({{c8, zero, s8}, {zero, one, zero}, {-1.0 * s8, zero, c8}},
                                  matvec({{one, zero, zero}, {zero, c7, -1.0 * s7}, {zero, s7, c7}},
                                         {x[3], x[4], x[5]})));
                // the velocities
                const Vars f2{-g * sin(x[7]) + u[0] / m - x[11] * x[5] + x[9] * x[4],
                              g * cos(x[7]) * sin(x[6]) + u[1] / m - x[9] * x[3] + x[10] * x[5],
                              g * cos(x[7]) * cos(x[6]) + u[2] / m - x[10] * x[4] + x[11] * x[3]};
                // the angles and the rotation rates
                const Vars f3 = matvec({{one, tan(x[7]) * sin(x[6]), tan(x[7]) * cos(x[6])},
                                        {zero, c7, -1.0 * s7},
                                        {zero, s7 / c8, c7 / c8}},
                                       {x[10], x[11], x[9]});
                // the rotation rates, with M = [Ixz/a -Ix/a 0; -Iz/a Ixz/a 0; 0 0 Iy], a = -1
                constexpr double a = 1 / (Ixz * Ixz - Ix * Iz);
                const Vars v{u[3] - (Iz - Iy) * x[11] * x[9] - Ixz * x[10] * x[11],
                             u[5] - (Iy - Ix) * x[11] * x[10] - Ixz * x[9] * x[11],
                             u[4] - Ixz * (pow(x[9], 2) - pow(x[10], 2)) -
                                 (Ix - Iz) * x[10] * x[9]};
                // f4 = M v, then the four parts in a row
                const Vars f4 = matvec({{Expr(Ixz / a) * one, Expr(-Ix / a) * one, zero},
                                        {Expr(-Iz / a) * one, Expr(Ixz / a) * one, zero},
                                        {zero, zero, Expr(Iy) * one}},
                                       v);
                Vars f;
                for (const Vars *part : {&f1, &f2, &f3, &f4}) {
                    f.insert(f.end(), part->begin(), part->end());
                }
                return f;
            },
            12, 6};
}

/// The attitude of a rigid body, 6 states and 3 torques.
inline NonlinearSys attitude() {
    return {[](const Vars &x, const Vars &u) {
                const Expr &w1 = x[0], &w2 = x[1], &w3 = x[2], &p1 = x[3], &p2 = x[4], &p3 = x[5];
                const Expr p = pow(p1, 2) + pow(p2, 2) + pow(p3, 2);
                return Vars{0.25 * (u[0] + w2 * w3),
                            0.5 * (u[1] - 3.0 * w1 * w3),
                            u[2] + 2.0 * w1 * w2,
                            0.5 * (w2 * (p - p3) + w3 * (p + p2) + w1 * (p + 1.0)),
                            0.5 * (w1 * (p + p3) + w3 * (p - p1) + w2 * (p + 1.0)),
                            0.5 * (w1 * (p - p2) + w2 * (p + p1) + w3 * (p + 1.0))};
            },
            6, 3};
}

/// The cart pole, the force the input.
inline NonlinearSys cart_pole() {
    return {[](const Vars &x, const Vars &u) {
                return Vars{
                    x[1] + 0.0 * x[0], 2.0 * u[0], x[3] + 0.0 * x[0],
                    (0.08 * 0.41 * (9.8 * sin(x[2]) - 2.0 * u[0] * cos(x[2])) - 0.0021 * x[3]) /
                        0.0105};
            },
            4, 1};
}

/// The quadrotor, 12 states and 3 inputs (the report's equations).
inline NonlinearSys quad() {
    // the positions, velocities, angles and rates
    return {
        [](const Vars &x, const Vars &u) {
            constexpr double g = 9.81, m = 1.4, Jx = 0.054, Jy = 0.054, Jz = 0.104;
            const Expr s7 = sin(x[6]), c7 = cos(x[6]), s8 = sin(x[7]), c8 = cos(x[7]),
                       s9 = sin(x[8]), c9 = cos(x[8]);
            // the state derivative
            return Vars{
                c8 * c9 * x[3] + (s7 * s8 * c9 - c7 * s9) * x[4] + (c7 * s8 * c9 + s7 * s9) * x[5],
                c8 * s9 * x[3] + (s7 * s8 * s9 + c7 * c9) * x[4] + (c7 * s8 * s9 - s7 * c9) * x[5],
                s8 * x[3] - s7 * c8 * x[4] - c7 * c8 * x[5], x[11] * x[4] - x[10] * x[5] - g * s8,
                x[9] * x[5] - x[11] * x[3] + g * c8 * s7,
                x[10] * x[3] - x[9] * x[4] + g * c8 * c7 - g - u[0] / m,
                // the angles, then the rates
                x[9] + s7 * tan(x[7]) * x[10] + c7 * tan(x[7]) * x[11], c7 * x[10] - s7 * x[11],
                s7 / c8 * x[10] - c7 / c8 * x[11], (Jy - Jz) / Jx * x[10] * x[11] + u[1] / Jx,
                (Jz - Jx) / Jy * x[9] * x[11] + u[2] / Jy,
                (Jx - Jy) / Jz * x[9] * x[10] + 0.0 / Jz};
        },
        12, 3};
}

/// The single pendulum, the torque the input.
inline NonlinearSys single_pendulum() {
    constexpr double m = 0.5, L = 0.5, c = 0, g = 1;
    return {[=](const Vars &x, const Vars &u) {
                return Vars{x[1], g / L * sin(x[0]) + 1 / (m * L * L) * (u[0] - c * x[1])};
            },
            2, 1};
}

/// The Clohessy-Wiltshire equations of the docking.
inline NonlinearSys docking() {
    return {[](const Vars &x, const Vars &u) {
                constexpr double m = 12, n = 0.001027;
                return Vars{x[2] + 0.0 * x[0], x[3] + 0.0 * x[0],
                            3 * n * n * x[0] + 2 * n * x[3] + u[0] / m, -2 * n * x[2] + u[1] / m};
            },
            4, 2};
}


// The comparison ----------------------------------------------------------------------------------

/// The layers of a network as the oracle's: a linear layer, then its activation unless identity.
inline std::vector<lean::NnLayer> aux_layers(const NeuralNetwork &nn) {
    std::vector<lean::NnLayer> layers;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        layers.push_back(lean::NnLayer::linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b));
        const Activation a = nn.pairs().activations[k];
        if (a == Activation::relu) {
            layers.push_back(lean::NnLayer::relu());
        } else if (a == Activation::sigmoid) {
            layers.push_back(lean::NnLayer::sigmoid());
        } else if (a == Activation::tanh) {
            layers.push_back(lean::NnLayer::tanh());
        }
    }
    return layers;
}

/// An instance: the closed loop, the start box and the options of its benchmark program, and the
/// number of its periods and of the steps of a period that are compared (all if 0).
struct Instance {
    std::string name, net;
    NonlinearSys plant;
    double dt;
    std::vector<double> lo, hi;
    ClosedLoopOptions options;
    int periods;
    int steps = 0;
};

/// The options of loop_options (benchmark_neur_net.h), without its overrides from the
/// environment, and with the default error_bound of the options.
inline ClosedLoopOptions aux_options(double time_step, int tensor, int taylor, int zonotope,
                                     int error = 0, int intermediate = 0,
                                     PolyMethod method = PolyMethod::singh) {
    ClosedLoopOptions o;
    o.plant = {.time_step = time_step,
               .taylor_terms = taylor,
               .zonotope_order = zonotope,
               .tensor_order = tensor,
               .error_order = error,
               .intermediate_order = intermediate};
    o.nn.poly_method = method;
    return o;
}

/// The sets of every compared step, CORA.cpp's and the oracle's.
inline void aux_compare(const Instance &in) {
    const NeuralNetwork net = cora::bench::load_network(in.net);
    const NeurNetContrSys sys(in.plant, net, in.dt);
    const double h = in.options.plant.time_step;
    // the step sizes of a period as the closed loop takes them, cut to the compared steps
    std::vector<double> sizes;
    for (double t = 0; in.dt - t > 1e-10; t += h) {
        sizes.push_back(in.dt - t > h * (1 + 1e-10) ? h : in.dt - t);
    }
    for (double &size : sizes) {
        size = std::abs(size - h) <= 1e-10 * h ? h : size;
    }
    // the horizon: whole periods, or the first steps of one
    double t_final = in.periods * in.dt;
    if (in.steps > 0 && std::size_t(in.steps) < sizes.size()) {
        sizes.resize(std::size_t(in.steps));
        t_final = in.steps * h;
    }
    const PolyZonotope X0 = cora::bench::box_poly(in.lo, in.hi);
    const ReachSet<PolyZonotope> mine = sys.reach(X0, std::nullopt, t_final, in.options);
    const std::optional<lean::ClosedLoopPolyReach> theirs =
        lean::NeurNetContrSys(in.plant, aux_layers(net), in.plant.input_dim(), in.dt)
            .reach_poly(lean::PolyZonotope(X0), std::nullopt, sizes, in.periods, in.options.plant,
                        in.options.nn.poly_method == PolyMethod::regression ? "regression"
                                                                            : "singh",
                        in.options.nn.poly_method == PolyMethod::regression ? "extremum" : "");
    // both ran, over the same steps
    test::check(theirs.has_value(), in.name + ": the oracle's run");
    if (!theirs) {
        return;
    }
    test::check(mine.completed && theirs->time_interval.size() == mine.time_interval.size() &&
                    theirs->time_point.size() + 1 == mine.time_point.size(),
                in.name + ": the run and its steps");
    for (std::size_t k = 0; k < std::min(theirs->time_interval.size(), mine.time_interval.size());
         ++k) {
        const std::string step = in.name + " step " + std::to_string(k + 1);
        oracle::check_renamed(step + " over the step", mine.time_interval[k],
                              theirs->time_interval[k]);
        oracle::check_renamed(step + " at its end", mine.time_point[k + 1], theirs->time_point[k]);
    }
}

} // namespace test::nncs

// ---------------------------------------  END OF CODE  ---------------------------------------- //
