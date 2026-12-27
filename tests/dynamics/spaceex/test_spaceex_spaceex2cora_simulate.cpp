// test_spaceex_spaceex2cora_simulate - converted models move as the systems written by hand
//
// The bouncing ball, the van der Pol oscillator, a linear system and the network with a purely
// discrete component, whose reachable set CORA's test computes by hand.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Farah Atour, Mark Wetzlinger, Maximilian Perschl
// CORA: converter/spaceex2cora/spaceex2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_zonotope.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/message.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spaceex_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bouncing ball x'' = -9.81 that keeps 3/4 of its speed.
void bouncing_ball() {
    const LinearReset reset(Tensor::from_data({0, 0, 0, -0.75}, {2, 2}));
    const Polytope inv(Tensor::from_data({-1, 0}, {1, 2}), vec({0}));
    const Polytope guard(Tensor::from_data({-1, 0, 0, 1}, {2, 2}), vec({0, 0}),
                         Tensor::from_data({1, 0}, {1, 2}), vec({0}));
    const HybridAutomaton by_hand(
        "ball", {Location("fall", inv, {Transition(guard, reset, 0)},
                          LinearSys(Tensor::from_data({0, 1, 0, 0}, {2, 2})), vec({0, -9.81}))});
    const HybridSimulationProblem problem{.initial_state = vec({1, 0}), .t_final = 1.7};
    const Tensor x = *by_hand.simulate(problem).x();
    const Tensor y =
        *std::get<HybridAutomaton>(test::load("hybrid_bball").system).simulate(problem).x();
    check(close(x, y, 1e-9), "the bouncing ball");
}

/// x' = -x + 1 from [0, 0.1]: the reachable set of the system as returned holds the solutions
/// 1 + (x0 - 1) e^-t, which a set without the offset (e^-t x0) does not.
void offset() {
    const test::TempFile file(
        "offset.xml", "<sspaceex><component id=\"c\"><param name=\"x\" type=\"real\" "
                      "local=\"false\"/><location id=\"1\"><flow>x' == -x + 1</flow></location>"
                      "</component></sspaceex>");
    const SpaceExModel model = spaceex2cora(file.path());
    const auto &system = std::get<HybridAutomaton>(model.system);
    const Zonotope X0(vec({0.05}), Tensor::from_data({0.05}, {1, 1}));
    alg::HybridStandard settings;
    settings.time_step = {0.1};
    const HybridReachSet R = system.reach({.initial_set = X0, .t_final = 2}, settings);
    const std::vector<Set> &sets = R.branches.at(0).time_interval;
    check(R.branches.size() == 1 && sets.size() == 20, "one stay over the horizon");
    for (std::size_t k = 0; k < sets.size(); ++k) {
        for (const double x0 : {0.0, 0.1}) {
            const double t = 0.1 * (double(k) + 0.5);
            check(sets[k].as<Zonotope>().contains(vec({1 + (x0 - 1) * std::exp(-t)})).all(),
                  "the solution");
        }
        check(sets[k].as<Zonotope>().interval().sup().data()[0] < 1.01, "a tight set");
    }
}

/// A forbidden set of a model with an output y = 10 x is checked on the state x.
void forbidden_states_with_output() {
    const test::TempFile xml(
        "output.xml", "<sspaceex><component id=\"c\"><param name=\"x\" type=\"real\" "
                      "local=\"false\"/><param name=\"y\" type=\"real\" local=\"false\"/>"
                      "<location id=\"1\"><invariant>y == 10*x</invariant><flow>x' == -x</flow>"
                      "</location></component></sspaceex>");
    const test::TempFile cfg("output.cfg", "initially = \"0.9 <= x <= 1\"\nforbidden = "
                                           "\"x >= 1.5\"\ntime-horizon = 1\n");
    const SpaceExModel model = spaceex2cora(xml.path(), true, "", cfg.path());
    const auto &system = std::get<LinearSys>(model.system);
    check(!system.C() && model.output.size() == 1 && close(model.output[0].eval({2}), 20.0),
          "the output stands beside the system");
    const ReachProblem<Zonotope> problem{.initial_set = Zonotope(*model.initial_set),
                                         .input_set = Zonotope(vec({0}), Tensor::zeros({0, 1})),
                                         .t_final = *model.t_final};
    const std::vector<specification::Specification> specs = {model.specs[0].spec};
    check(system.verify(problem, specs, alg::ReachAvoidZonotope{}).verified,
          "x stays below 1.5, y does not");
}

/// The van der Pol oscillator with an input, through a file of its own.
void van_der_pol() {
    const test::TempFile file(
        "vdp.xml",
        "<sspaceex><component id=\"vdp\"><param name=\"x\" type=\"real\" local=\"false\"/>"
        "<param name=\"y\" type=\"real\" local=\"false\"/><param name=\"mu\" "
        "type=\"real\" local=\"false\"/><location id=\"1\"><flow>x' == y &amp; "
        "y' == mu*(1 - x^2)*y - x</flow></location></component><component id=\"sys\">"
        "<param name=\"x\" type=\"real\" local=\"false\"/><param name=\"y\" type=\"real\" "
        "local=\"false\"/><bind component=\"vdp\" as=\"v\"><map key=\"x\">x</map>"
        "<map key=\"y\">y</map><map key=\"mu\">1.5</map></bind></component></sspaceex>");
    const NonlinearSys by_hand(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{x[1], 1.5 * (1.0 - pow(x[0], 2)) * x[1] - x[0]};
        },
        2);
    const SimulationProblem problem{.initial_state = Tensor({{1.4, 2.4}}), .t_final = 3};
    check(close(*std::get<NonlinearSys>(spaceex2cora(file.path()).system).simulate(problem).x(),
                *by_hand.simulate(problem).x(), 1e-9),
          "the van der Pol oscillator");
}

/// A linear system with an input.
void linear_system() {
    const LinearSys by_hand(Tensor::from_data({2, 1, 4, -3}, {2, 2}),
                            Tensor::from_data({0.5, -0.25}, {2, 1}));
    const SimulationProblem problem{
        .initial_state = Tensor({{1, -1}}), .input = vec({0.7}), .t_final = 1};
    check(close(*std::get<LinearSys>(test::load("test_linear2").system).simulate(problem).x(),
                *by_hand.simulate(problem).x(), 1e-12),
          "test_linear2");
}

/// CORA's test_spaceex2cora_hybrid_parallel_01_emptycomp: [-2, -3] is [2, -3] after 20 s and four
/// jumps, reached by the parallel automaton and by its product.
void network_with_discrete_component() {
    const Tensor x0 = vec({-2, -3});
    const auto parallel =
        std::get<ParallelHybridAutomaton>(test::load("test_hybrid_parallel_emptycomp").system);
    const Trajectory run =
        parallel.simulate({.initial_state = x0, .start_locations = {0, 0}, .t_final = 19.9});
    const auto flat =
        std::get<HybridAutomaton>(test::load("test_hybrid_parallel_emptycomp", false).system);
    const Trajectory same = flat.simulate({.initial_state = x0, .t_final = 19.9});
    const std::vector<double> x = run.x()->data(), y = same.x()->data();
    check(test::same_numbers(x, y), "the network and its product");
    check(close(x[x.size() - 2], 2, 1e-6) && close(x.back(), -3.1, 1e-6), "the end by hand");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    set_warning_handler([](const Message &) {});
    bouncing_ball();
    van_der_pol();
    linear_system();
    offset();
    forbidden_states_with_output();
    network_with_discrete_component();
    return test::finish("spaceex2cora: simulation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
