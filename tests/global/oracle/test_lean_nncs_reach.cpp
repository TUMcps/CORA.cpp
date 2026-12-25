// test_lean_nncs_reach - NeurNetContrSys::reach on a nonlinear plant against the CORALean oracle
//
// The oracle's neurNetContrSys.reach, bit for bit: per control period the network's image appended
// to the state set (aux_appendU2X), the steps of alg lin with its error loop on the plant extended
// by the network's output (initReach, then post, the error handed on inside the period), every set
// reduced, and the projection to the plant's states, compared at every step. Hand-made loops with
// the networks of sigmoid, tanh and relu at poly_method singh and regression (CORALean's bracket
// error), with an external input, with two steps per period and on NAV's plant, two periods each (a
// prefix of the horizon: the error hand-over between periods is what the second one checks), and
// grids whose steps divide neither the period nor the horizon (every step its own size, the last
// period cut at the horizon). The
// instances' networks are not run: the oracle needs minutes for one. The oracle takes the horizon
// and the period as exact ratios of the doubles. The oracle's joint set drops the zero generators
// of the state set as CORA.cpp's evaluate_with_input does.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/reach.m
// ORACLE: coracpp/neurNetContrSys/time_grid
// ORACLE: contDynamics/@nonlinearSys/initReach.m
// ORACLE: contDynamics/@nonlinearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "nncs_times_testing.h"
#include "oracle_testing.h"
#include "testing.h"

// the folder of the instance data, set before the benchmark header is read
#define CORACPP_BENCHMARK_DATA "."
#include "../../../examples/cpp/benchmarks/benchmark_neur_net.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A network of the sizes: a linear layer and then `act` after each but the last.
struct Net {
    std::vector<Layer> layers;
    std::vector<Activation> activations;
    std::vector<lean::NnLayer> lean_layers;

    Net &add(const Tensor &W, const Tensor &b, Activation a) {
        layers.push_back({W, b});
        activations.push_back(a);
        lean_layers.push_back(lean::NnLayer::linear(W, b));
        if (a == Activation::sigmoid) {
            lean_layers.push_back(lean::NnLayer::sigmoid());
        }
        if (a == Activation::tanh) {
            lean_layers.push_back(lean::NnLayer::tanh());
        }
        if (a == Activation::relu) {
            lean_layers.push_back(lean::NnLayer::relu());
        }
        return *this;
    }
    NeuralNetwork network() const { return {cora::nn::detail::Pairs{}, layers, activations}; }

    /// The layers of a network as the oracle's: a linear layer, then its activation unless
    /// identity.
    static Net of(const NeuralNetwork &nn) {
        Net net;
        for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
            net.add(nn.pairs().layers[k].W, nn.pairs().layers[k].b, nn.pairs().activations[k]);
        }
        return net;
    }
};

/// The 2-3-1 network of the pendulum loops with `act` hidden.
Net pendulum_net(Activation act) {
    Net net;
    net.add(Tensor({{1.0, -0.5}, {0.5, 1.0}, {-1.0, 0.25}}), Tensor({0.0, 0.25, -0.25}), act);
    net.add(Tensor({{-1.0, 0.5, 0.5}}), Tensor({0.0}), Activation::identity);
    return net;
}

/// The pendulum x1' = -sin(x0) - x1/8 + u0 (+ u1 for an external input).
NonlinearSys pendulum(bool external) {
    return NonlinearSys(
        [external](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            Expr f = -sin(x[0]) - 0.125 * x[1] + u[0];
            if (external) {
                f = -x[0] + u[0] + u[1];
            }
            return std::vector<Expr>{x[1], f};
        },
        2, external ? 2 : 1);
}

Zonotope pendulum_X0() {
    return Zonotope(Tensor({1.0, 0.5}), Tensor({{0.125, 0.0}, {0.0625, 0.0625}, {0.0, 0.125}}));
}

/// A run that explodes: CORA.cpp says so where the oracle gives no sets.
void aux_exploding(const Net &net) {
    const NonlinearSys square(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] * x[0] + u[0]};
        },
        1, 1);
    const Zonotope X0(Tensor({4.0}), Tensor({{1.0}}));
    ClosedLoopOptions options;
    options.plant = {.time_step = 0.25, .tensor_order = 2, .error_bound = alg::ErrorBound::loop};
    const ReachSet<Zonotope> mine =
        NeurNetContrSys(square, net.network(), 0.25).reach(X0, std::nullopt, 2.0, options);
    test::check(mine.exploded && !mine.completed, "exploding: CORA.cpp says so");
    test::check(!lean::NeurNetContrSys(square, net.lean_layers, 1, 0.25)
                     .reach(X0, std::nullopt, 2.0, options.plant, "singh"),
                "exploding: the oracle has no sets");
}

/// The state sets of every step and period, CORA.cpp's and the oracle's.
void aux_compare(const std::string &name, const NonlinearSys &plant, const Net &net,
                 int64_t controls, const Zonotope &X0, const std::optional<Zonotope> &U, double dt,
                 double time_step, double t_final, bool regression = false, int taylor_terms = 4,
                 int order = 10, alg::LinearStep linear = alg::LinearStep::coralean) {
    ClosedLoopOptions options;
    options.plant = {.time_step = time_step,
                     .taylor_terms = taylor_terms,
                     .zonotope_order = order,
                     .tensor_order = 2,
                     .linear_step = linear,
                     .error_bound = alg::ErrorBound::loop};
    options.nn.poly_method = regression ? PolyMethod::regression : PolyMethod::singh;
    options.nn.regression_error = RegressionError::bracket;
    // both implementations on the same problem
    const NeurNetContrSys sys(plant, net.network(), dt);
    const ReachSet<Zonotope> mine = sys.reach(X0, U, t_final, options);
    const std::optional<lean::ClosedLoopReach> theirs =
        lean::NeurNetContrSys(plant, net.lean_layers, controls, dt)
            .reach(X0, U, t_final, options.plant, regression ? "regression" : "singh");
    test::check(theirs.has_value() && mine.completed, name + ": the run");
    if (!theirs || !mine.completed) {
        return;
    }
    test::nncs::check_times(name, mine.time, dt, t_final, time_step);
    // the grid of the simulated runs, t0 + i h with the horizon last
    const std::vector<double> samples = dynamics::priv_time_grid(0.0, t_final, time_step);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        test::check(samples[i] == (i + 1 < samples.size() ? double(i) * time_step : t_final),
                    name + ": the grid of the runs");
    }
    test::check(samples.size() >= 2 && double(samples.size() - 2) * time_step < t_final &&
                    t_final <= double(samples.size() - 1) * time_step * (1 + 1e-9),
                name + ": the number of grid points");
    // every step, then the sets at the ends of the periods
    const dynamics::PeriodSteps grid = dynamics::priv_period_steps(dt, t_final, time_step);
    test::check(theirs->time_point.size() ==
                        std::size_t(grid.whole) + (grid.rest.empty() ? 0 : 1) &&
                    theirs->time_point.size() * grid.step.size() + 1 >= mine.time_point.size() &&
                    theirs->time_interval.size() == mine.time_interval.size() &&
                    theirs->step_point.size() == mine.time_interval.size(),
                name + ": the periods and steps");
    for (std::size_t k = 0; k < theirs->time_interval.size(); ++k) {
        const std::string step = name + " step " + std::to_string(k + 1);
        oracle::check(step + " over the step", mine.time_interval[k], theirs->time_interval[k]);
        oracle::check(step + " at its end", mine.time_point[k + 1], theirs->step_point[k]);
    }
    for (std::size_t p = 0; p < theirs->time_point.size(); ++p) {
        const std::size_t end = std::min((p + 1) * grid.step.size(), mine.time_point.size() - 1);
        oracle::check(name + " period " + std::to_string(p + 1), mine.time_point[end],
                      theirs->time_point[p]);
    }
}


} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // hand-made plants and networks, one control and two
    oracle::run("neurNetContrSys.reach", [&](oracle::Random &) {
        const NonlinearSys decay(
            [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                return std::vector<Expr>{-x[0] + u[0]};
            },
            1, 1);
        Net net1;
        net1.add(Tensor({{1.0}, {-0.5}}), Tensor({0.0, 0.25}), Activation::tanh);
        net1.add(Tensor({{0.5, 0.25}}), Tensor({0.0}), Activation::identity);
        const Zonotope X1(Tensor({0.5}), Tensor({{0.125}}));
        aux_exploding(net1);
        aux_compare("decay, tanh", decay, net1, 1, X1, std::nullopt, 0.125, 0.125, 0.25);
        aux_compare("decay, two steps per period", decay, net1, 1, X1, std::nullopt, 0.125, 0.0625,
                    0.25);
        // steps that divide neither period nor horizon: own sizes, the last period cut
        aux_compare("decay, uneven grid", decay, net1, 1, X1, std::nullopt, 0.1, 0.03, 0.25);
        aux_compare("decay, a tiny rest", decay, net1, 1, X1, std::nullopt, 0.02, 0.02, 0.1);
        // the pendulum with each activation and both relaxations
        const Zonotope X2 = pendulum_X0();
        for (const bool regression : {false, true}) {
            aux_compare(std::string("pendulum, sigmoid") + (regression ? ", regression" : ""),
                        pendulum(false), pendulum_net(Activation::sigmoid), 1, X2, std::nullopt,
                        0.125, 0.125, 0.25, regression);
        }
        aux_compare("pendulum, tanh", pendulum(false), pendulum_net(Activation::tanh), 1, X2,
                    std::nullopt, 0.125, 0.125, 0.25);
        aux_compare("pendulum, relu", pendulum(false), pendulum_net(Activation::relu), 1, X2,
                    std::nullopt, 0.125, 0.125, 0.25);
        // the linear step of the benchmarks' settings, the default of alg lin
        aux_compare("decay, closed form", decay, net1, 1, X1, std::nullopt, 0.125, 0.125, 0.25,
                    false, 4, 10, alg::LinearStep::closed_form);
        // NAV's networks are ReLU at poly_method regression
        aux_compare("pendulum, relu, regression", pendulum(false), pendulum_net(Activation::relu),
                    1, X2, std::nullopt, 0.125, 0.125, 0.25, true);
        aux_compare("pendulum, two steps per period", pendulum(false),
                    pendulum_net(Activation::sigmoid), 1, X2, std::nullopt, 0.25, 0.125, 0.5);
        // the plant of NAV (cos and sin of a state) with a hand-made network of two controls
        const NonlinearSys nav(
            [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                return std::vector<Expr>{x[2] * cos(x[3]), x[2] * sin(x[3]), u[0] + 0.0 * x[0],
                                         u[1] + 0.0 * x[0]};
            },
            4, 2);
        Net net_nav;
        net_nav.add(
            Tensor({{0.5, -0.25, 0.125, 0.0}, {-0.5, 0.25, 0.0, 0.25}, {0.25, 0.5, -0.125, 0.5}}),
            Tensor({0.0, 0.125, -0.125}), Activation::tanh);
        net_nav.add(Tensor({{-0.5, 0.25, 0.5}, {0.25, -0.5, 0.125}}), Tensor({0.0, 0.0}),
                    Activation::identity);
        aux_compare("NAV plant, hand-made network, regression", nav, net_nav, 2,
                    cora::bench::box_zonotope({2.9, 2.9, 0, 0}, {3.1, 3.1, 0, 0}), std::nullopt,
                    0.25, 0.125, 0.5, true, 1, 10);
        // an external input, and the period of two steps
        aux_compare("pendulum, external input", pendulum(true), pendulum_net(Activation::sigmoid),
                    1, X2, Zonotope(Tensor({0.0}), Tensor({{0.0625}})), 0.125, 0.125, 0.25);
    });
    return test::finish("lean neurNetContrSys reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
