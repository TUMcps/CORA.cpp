// test_spaceex_cora2spaceex - systems written as SpaceEx files and read again
//
// The three tests of CORA, random systems of every class there and back, the models of the test
// data there and back with their names, and what cannot be written.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Farah Atour, Niklas Kochdumper
// CORA: converter/cora2spaceex/cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_assignment_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_flow_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_guard_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_headline_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_hybrid_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_invariant_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_levelSet_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_location_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_parameter_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_polytope_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_transition_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_assignment_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_flow_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_guard_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_headline_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_hybrid_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_invariant_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_levelSet_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_location_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_parameter_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_polytope_cora2spaceex.m
// PROPERTY: converter/cora2spaceex/private/priv_transition_cora2spaceex.m
// PROPERTY: converter/spaceex2cora/spaceex2cora.m
// PROPERTY: converter/spaceex2cora/phase1/SX2structHA.m
// PROPERTY: converter/spaceex2cora/phase1/step1/xml2struct.m
// PROPERTY: converter/spaceex2cora/phase1/step2/ParseTemplates.m
// PROPERTY: converter/spaceex2cora/phase1/step2/ComputeBaseComponent.m
// PROPERTY: converter/spaceex2cora/phase1/step2/ComputeNetworkComponent.m
// PROPERTY: converter/spaceex2cora/phase1/step2/CollectVariables.m
// PROPERTY: converter/spaceex2cora/phase1/step2/AssignTemplate.m
// PROPERTY: converter/spaceex2cora/phase1/step2/parseCondition.m
// PROPERTY: converter/spaceex2cora/phase1/auxiliary/parseAssignment.m
// PROPERTY: converter/spaceex2cora/phase1/auxiliary/splitByAmpersand.m
// PROPERTY: converter/spaceex2cora/phase1/auxiliary/str2symbolic.m
// PROPERTY: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
// PROPERTY: converter/spaceex2cora/phase1/step3/InstantiateBC.m
// PROPERTY: converter/spaceex2cora/phase1/step3/InstantiateNC.m
// PROPERTY: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
// PROPERTY: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
// PROPERTY: converter/spaceex2cora/phase1/step3/applyRenames.m
// PROPERTY: converter/spaceex2cora/phase1/step3/resolveBinds.m
// PROPERTY: converter/spaceex2cora/phase1/step4/createBClist.m
// PROPERTY: converter/spaceex2cora/phase1/step4/ProductMerge.m
// PROPERTY: converter/spaceex2cora/phase1/step4/automatonProduct.m
// PROPERTY: converter/spaceex2cora/phase1/step5/classifyVariablesFlat.m
// PROPERTY: converter/spaceex2cora/phase1/step5/classifyVariablesParallel.m
// PROPERTY: converter/spaceex2cora/phase1/step5/applySymMapping.m
// PROPERTY: converter/spaceex2cora/phase1/step5/eq2linSys.m
// PROPERTY: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m
// PROPERTY: converter/spaceex2cora/phase1/step5/eq2set.m
// PROPERTY: converter/spaceex2cora/phase1/step5/outputMatrices.m
// PROPERTY: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m
// PROPERTY: converter/spaceex2cora/phase1/step5/FormalizeBaseComponent.m
// PROPERTY: converter/spaceex2cora/phase2/StructHA2file.m
// PROPERTY: converter/spaceex2cora/phase2/data2NonLinSys.m
// PROPERTY: converter/spaceex2cora/phase2/data2ParallelHA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "spaceex_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Random parts ------------------------------------------------------------------------------------

/// A random matrix with entries of many digits and some zeros.
Tensor matrix(Rng &rng, int64_t rows, int64_t cols) {
    std::vector<double> data;
    for (int64_t i = 0; i < rows * cols; ++i) {
        const double x = rng.uniform(-2, 2);
        data.push_back(rng.uniform(0, 1) < 0.2 ? 0.0 : x);
    }
    return Tensor::from_data(data, {rows, cols});
}

/// A random vector.
Tensor vector(Rng &rng, int64_t n) { return Tensor::from_data(matrix(rng, n, 1).data(), {n}); }

/// A random nonlinear flow of n states and m inputs.
NonlinearSys nonlinear(Rng &rng, int64_t n, int64_t m) {
    std::vector<double> w;
    w.reserve(std::size_t(3 * n));
    for (int64_t i = 0; i < 3 * n; ++i) {
        w.push_back(rng.uniform(-3, 3));
    }
    return NonlinearSys(
        [&](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            std::vector<Expr> f;
            for (std::size_t i = 0; i < x.size(); ++i) {
                const Expr &y = x[(i + 1) % x.size()];
                f.push_back(w[3 * i] * sin(x[i]) * y - pow(y, 2) / (w[3 * i + 1] - exp(-x[i])) +
                            (u.empty() ? Expr(1.0) : -(u[0] - w[3 * i + 2])));
            }
            return f;
        },
        n, m);
}

/// A random polytope of two halfspaces and, for a guard, one hyperplane.
Polytope polytope(Rng &rng, int64_t n, bool guard) {
    const Tensor A = matrix(rng, 2, n), b = test::vec({rng.uniform(1, 2), rng.uniform(1, 2)});
    return guard ? Polytope(A, b, matrix(rng, 1, n), test::vec({rng.uniform(-0.1, 0.1)}))
                 : Polytope(A, b);
}

/// A random location; its guards lie in its invariant, as SpaceEx reads them.
Location location(Rng &rng, const std::string &name, int64_t n, int64_t m,
                  const std::vector<std::string> &labels, int64_t target, bool linear) {
    const Polytope inv = polytope(rng, n, false);
    std::vector<Transition> jumps;
    for (const std::string &label : labels) {
        const Polytope g = polytope(rng, n, true);
        std::vector<double> A = g.A().data(), b = g.b().data();
        const std::vector<double> more_A = inv.A().data(), more_b = inv.b().data();
        A.insert(A.end(), more_A.begin(), more_A.end());
        b.insert(b.end(), more_b.begin(), more_b.end());
        const Polytope guard(Tensor::from_data(A, {4, n}), Tensor::from_data(b, {4}), g.Ae(),
                             g.be());
        jumps.emplace_back(guard, LinearReset(matrix(rng, n, n), matrix(rng, n, m), vector(rng, n)),
                           target, label);
    }
    if (!linear) {
        return Location(name, inv, jumps, nonlinear(rng, n, m));
    }
    return Location(name, inv, jumps, LinearSys(matrix(rng, n, n), matrix(rng, n, m)),
                    vector(rng, n));
}


// There and back ----------------------------------------------------------------------------------

/// The system read from the file that is written from it.
SpaceExModel again(const SpaceExModel &model) {
    const test::TempFile file("again.xml");
    cora2spaceex(model, file.path());
    return spaceex2cora(file.path());
}

/// Checks that the system comes back the same.
void returns(const SpaceExModel &model, const std::string &what) {
    const SpaceExModel back = again(model);
    check(test::same_system(model, back), what + " there and back");
}

/// CORA's test_cora2spaceex_linear, and linear systems without inputs or with outputs.
void linear_systems() {
    Rng rng(4);
    for (int k = 0; k < 10; ++k) {
        const int64_t n = 1 + k % 4, m = k % 3;
        const Tensor A = matrix(rng, n, n);
        const LinearSys sys = m == 0 ? LinearSys(A) : LinearSys(A, matrix(rng, n, m));
        returns({.name = "model", .system = sys}, "a linear system");
        // with an offset, which a location holds; without one, or with an invariant, it stays one
        for (const Tensor &c : {vector(rng, n), Tensor::zeros({n})}) {
            const Location whole("a", Polytope::inf(n), {}, sys, c);
            const Location bounded("a", polytope(rng, n, false), {}, sys, c);
            returns({.name = "model", .system = HybridAutomaton("model", {whole})}, "one location");
            returns({.name = "model", .system = HybridAutomaton("model", {bounded})},
                    "one location with an invariant");
        }
        const test::TempFile file("plain.xml");
        cora2spaceex(sys, file.path());
        const auto back = std::get<LinearSys>(spaceex2cora(file.path()).system);
        check(back.A().data() == A.data(), "A digit for digit");
    }
    // every term that a file can hold is a term of the system that comes back
    const LinearSys full(matrix(rng, 2, 2), matrix(rng, 2, 1), vector(rng, 2), matrix(rng, 1, 2),
                         matrix(rng, 1, 1), vector(rng, 1));
    const test::TempFile file("full.xml");
    cora2spaceex(full, file.path());
    check(std::get<LinearSys>(spaceex2cora(file.path()).system) == full, "c, C, D and k");
    const Tensor A = Tensor::eye(1);
    const LinearSys disturbed(A, A, std::nullopt, std::nullopt, std::nullopt, std::nullopt, A);
    check(
        test::raises([&] { cora2spaceex(disturbed, file.path()); }, Error::not_supported, "[B E]"),
        "a disturbance has no place in a file");
    // y = C x + D u + k stands in the field output
    SpaceExModel model{.name = "model", .system = LinearSys(matrix(rng, 2, 2), matrix(rng, 2, 1))};
    model.output = {Expr::var(0) * 2.5 - Expr::var(2) + 0.1, Expr::var(1)};
    returns(model, "outputs of a linear system");
}

/// CORA's test_cora2spaceex_nonlinear: the double pendulum; and random systems.
void nonlinear_systems() {
    const NonlinearSys pendulum(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            const Expr c = cos(x[0] - x[1]), s = sin(x[0] - x[1]);
            const Expr det = 1.5 - pow(c, 2) / 2.0;
            return std::vector<Expr>{
                x[2], x[3],
                (u[0] - 0.5 * s * pow(x[3], 2) + 9.81 * sin(x[0]) - c * (u[1] + 0.5 * s * x[2])) /
                    det,
                (u[1] + 0.5 * s * pow(x[2], 2) + sqrt(1.0 + pow(x[1], 2))) / det};
        },
        4, 2);
    returns({.name = "model", .system = pendulum}, "the double pendulum");
    Rng rng(4);
    for (int k = 0; k < 10; ++k) {
        returns({.name = "model", .system = nonlinear(rng, 1 + k % 3, k % 2)},
                "a nonlinear system");
    }
}

/// CORA's test_cora2spaceex_hybrid with resets that read an input and labels, which CORA drops.
void hybrid_automata() {
    Rng rng(4);
    for (int k = 0; k < 10; ++k) {
        const int64_t n = 1 + k % 3, m = 1 + k % 2;
        const HybridAutomaton HA("model", {location(rng, "a & b", n, m, {"", "go"}, 1, true),
                                           location(rng, "<two>", n, m, {"stop"}, 0, k % 2 == 0)});
        returns({.name = "model", .system = HA}, "a hybrid automaton");
    }
    // the whole space, an instant jump, a level set and a nonlinear reset
    const LevelSet disc(pow(Expr::var(0), 2) - 4.0, 1, CompOp::le);
    const LevelSet edge(pow(Expr::var(0), 2) - 4.0, 1, CompOp::eq);
    const LinearSys flow(Tensor::from_data({-1}, {1, 1}));
    const HybridAutomaton HA(
        "model", {Location("all", Polytope::inf(1),
                           {Transition(Polytope::inf(1), LinearReset::eye(1, 0), 1)}, flow),
                  Location("disc", disc,
                           {Transition(LevelSet({edge.equations()[0], disc.equations()[0]}, 1,
                                                {CompOp::eq, CompOp::le}),
                                       NonlinearReset({pow(Expr::var(0), 3) / 3.0}, 1, 0), 0)},
                           flow)});
    returns({.name = "model", .system = HA}, "whole spaces, level sets, a nonlinear reset");
}

/// Networks: outputs that are states, matrices, or functions of states and inputs.
void parallel_automata() {
    Rng rng(4);
    for (int k = 0; k < 10; ++k) {
        const auto component = [&](const std::string &name, int64_t n, bool matrix_output) {
            std::vector<Location> locations;
            const Tensor C = matrix(rng, 2, n);
            for (const char *l : {"l1", "l2"}) {
                const Location loc = location(rng, l, n, 2, {"", "go"}, l[1] == '1' ? 1 : 0, true);
                const auto &sys = std::get<LinearSys>(loc.flow());
                const Location with_C(l, loc.invariant(), loc.transitions(),
                                      LinearSys(sys.A(), sys.B(), sys.c(), C));
                locations.push_back(matrix_output ? with_C
                                                  : loc.with_output({sin(Expr::var(0)) + 0.5,
                                                                     Expr::var(int(n) - 1) * 3.0}));
            }
            return HybridAutomaton(name, locations);
        };
        const ParallelHybridAutomaton PHA(
            "model", {component("a", 2, true), component("b", 1, k % 2 == 0)},
            {{InputBind{1, 1}, InputBind{-1, 0}}, {InputBind{0, 0}, InputBind{0, 1}}});
        const SpaceExModel model{.name = "model", .system = PHA};
        // the binds and the outputs show in the merged flows and resets
        returns(model, "a parallel hybrid automaton");
    }
}

/// The models of the test data keep their names.
void models_keep_names() {
    for (const char *name :
         {"test_linear2", "test_nonlinear2", "test_hybrid_flat_fourloc", "test_hybrid_flat_twoloc2",
          "test_hybrid_parallel_emptycomp", "test_hybrid_parallel_twocomp1",
          "test_hybrid_parallel_twocomp2", "test_hybrid_parallel_threecomp", "lowpass_parallel"}) {
        const SpaceExModel model = test::load(name), back = again(model);
        check(test::same_system(model, back), std::string(name) + " there and back");
        bool same = model.states == back.states && model.inputs == back.inputs;
        for (std::size_t i = 0; same && i < model.components.size(); ++i) {
            const SpaceExComponent &a = model.components[i], &b = back.components[i];
            same = a.states == b.states && a.inputs == b.inputs && a.outputs == b.outputs &&
                   a.locations == b.locations && (model.components.size() == 1 || a.name == b.name);
        }
        check(same, std::string(name) + " keeps its names");
    }
}

/// What has no form in SpaceEx, and names that a formula cannot hold.
void refused() {
    const LinearSys sys(Tensor::from_data({-1}, {1, 1}));
    const test::TempFile file("refused.xml");
    check(test::raises([&] { cora2spaceex(sys, "/no/such/folder/a.xml"); }, Error::config_file,
                       "/no/such/folder/a.xml"),
          "a file that cannot be written");
    const Tensor one = Tensor::from_data({1}, {1, 1}), zero = Tensor::zeros({1, 1});
    const LinParamSys param(Zonotope::matrix(one, Tensor::zeros({0, 1, 1})));
    const HybridAutomaton HA("p", {Location("l", Polytope::inf(1), {}, param)});
    check(test::raises([&] { cora2spaceex(HA, file.path()); }, Error::not_supported,
                       "no linear parametric flow"),
          "a parametric flow");
    // such names are replaced by x1
    SpaceExModel model{.name = "model", .system = sys, .states = {"sin"}};
    model.components = {{.name = "c", .states = {"sin"}}};
    check(again(model).states == std::vector<std::string>{"x1"}, "a name that is a function");
}

/// A valid call without the checks writes the same file.
void checks_off() {
    const LinearSys sys(Tensor::from_data({-1}, {1, 1}));
    const test::TempFile a("on.xml"), b("off.xml");
    cora2spaceex(sys, a.path());
    ChecksScope off(false);
    cora2spaceex(sys, b.path());
    check(test::read_text(a.path()) == test::read_text(b.path()), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    set_warning_handler([](const Message &) {});
    linear_systems();
    nonlinear_systems();
    hybrid_automata();
    parallel_automata();
    models_keep_names();
    refused();
    checks_off();
    return test::finish("cora2spaceex: there and back");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
