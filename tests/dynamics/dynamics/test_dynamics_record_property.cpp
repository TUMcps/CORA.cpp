// test_dynamics_record_property - the texts of random systems hold the data they were built from

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@contDynamics/display.m
// PROPERTY: contDynamics/@contDynamics/display.m
// PROPERTY: contDynamics/@contDynamics/printSystem.m
// PROPERTY: contDynamics/@contDynamics/getPrintSystemInfo.m
// PROPERTY: contDynamics/@linParamSys/display.m
// PROPERTY: contDynamics/@linParamSys/getPrintSystemInfo.m
// PROPERTY: contDynamics/@linearARX/display.m
// PROPERTY: contDynamics/@linearARX/getPrintSystemInfo.m
// PROPERTY: contDynamics/@linearSys/display.m
// PROPERTY: contDynamics/@linearSys/getPrintSystemInfo.m
// PROPERTY: contDynamics/@linearSysDT/display.m
// PROPERTY: contDynamics/@linearSysDT/getPrintSystemInfo.m
// PROPERTY: contDynamics/@neurNetContrSys/display.m
// PROPERTY: contDynamics/@nonlinDASys/display.m
// PROPERTY: contDynamics/@nonlinearARX/display.m
// PROPERTY: contDynamics/@nonlinearSys/display.m
// PROPERTY: contDynamics/@nonlinearSysDT/display.m
// PROPERTY: hybridDynamics/@hybridAutomaton/display.m
// PROPERTY: hybridDynamics/@location/display.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/display.m
// PROPERTY: hybridDynamics/@transition/display.m
// PROPERTY: discrDynamics/@partition/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/display.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "record_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using cora::tensor::Expr;
using test::check;
using test::record::check_texts;
using test::record::field;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The systems of matrices: linear, discrete, parametric and autoregressive.
void matrix_systems(Rng &rng, const std::string &b) {
    const int64_t n = 2 + int64_t(rng.uniform(0.0, 2.0)), m = 1 + int64_t(rng.uniform(0.0, 2.0));
    const Tensor A = random(rng, {n, n}), B = random(rng, {n, m}), C = random(rng, {2, n});
    check_texts(LinearSys(A, B, C).record(), {field("A", A), field("B", B), field("C", C)},
                "linearSys", b + ": linearSys");
    const Tensor c = random(rng, {n}), D = random(rng, {2, m}), k = random(rng, {2}),
                 E = random(rng, {n, 2}), F = random(rng, {2, 3});
    const double dt = rng.uniform(1.0, 9.0);
    check_texts(LinearSysDT(A, B, c, C, D, k, E, F, dt).record(),
                {field("A", A),
                 field("B", B),
                 field("c", c),
                 field("C", C),
                 field("D", D),
                 field("k", k),
                 field("E", E),
                 field("F", F),
                 {"time_step", {dt}}},
                "linearSysDT", b + ": linearSysDT");
    // a matrix zonotope of systems, and the coefficient tensors of an autoregressive model
    const Tensor center = random(rng, {n, n}), G = random(rng, {2, n, n});
    check_texts(LinParamSys(Zonotope::matrix(center, G), B, c).record(),
                {field("A/center", center), field("A/generators", G), field("B", B), field("c", c)},
                "", b + ": linParamSys");
    const Tensor A_bar = random(rng, {2, 2, 2}), B_bar = random(rng, {3, 2, m});
    check_texts(LinearARX(A_bar, B_bar, dt).record(),
                {field("A_bar", A_bar), field("B_bar", B_bar), {"time_step", {dt}}}, "",
                b + ": linearARX");
}

/// The text shows the coefficient of every equation, in the order of the equations.
void equations(const cora::Record &record, const std::vector<double> &a,
               const std::vector<std::string> &names, const std::string &what) {
    const Json json = Json::parse(to_json(record));
    for (std::size_t i = 0; i < names.size(); ++i) {
        const Json *f = test::record::member(json, names[i]);
        check(f != nullptr && test::record::holds_all(test::record::numbers(f->text), {a[i]}),
              what + ": the equation " + names[i] + " of the JSON object");
    }
    const std::string block = display(record, terminal::Style{0, true, false});
    check(test::record::holds_in_order(test::record::numbers(block), a),
          what + ": the block shows the equations in their order: " + block);
}

/// Systems of functions: the coefficients are drawn, the text holds them.
void function_systems(Rng &rng, const std::string &b) {
    const std::vector<double> a = rng.uniform(2, 1.5, 9.0);
    const auto f = [a](const Vars &x, const Vars &u) {
        return Vars{Expr(a[0]) * x[1], Expr(a[1]) * x[0] + u[0]};
    };
    equations(NonlinearSys(f, 2, 1).record(), a, {"x1'", "x2'"}, b + ": nonlinearSys");
    equations(NonlinearSysDT(f, 2, 1, 0.1).record(), a, {"x1(k+1)", "x2(k+1)"},
              b + ": nonlinearSysDT");
    const NonlinDASys dae(
        [a](const Vars &x, const Vars &y, const Vars &) { return Vars{Expr(a[0]) * x[0] + y[0]}; },
        [a](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{y[0] - Expr(a[1]) * x[0] - u[0]};
        },
        1, 1, 1);
    equations(dae.record(), a, {"x1'", "g1"}, b + ": nonlinDASys");
    const NonlinearARX arx(
        [a](const Vars &y, const Vars &u) {
            return Vars{Expr(a[0]) * y[0] + u[0], Expr(a[1]) * y[1] + u[0]};
        },
        2, 1, 1, 0.5);
    equations(arx.record(), a, {"y1(k)", "y2(k)"}, b + ": nonlinearARX");
}

/// Hybrid automata of one location with one transition, alone and in parallel.
void hybrid(Rng &rng, const std::string &b) {
    const Tensor A = random(rng, {3, 2}), rhs = random(rng, {3}), Ag = random(rng, {2, 2}),
                 g = random(rng, {2}), R = random(rng, {2, 2}), r = random(rng, {2}),
                 F = random(rng, {2, 2}), c = random(rng, {2});
    const Transition jump(Polytope(Ag, g), LinearReset(R, std::nullopt, r), 0, "up");
    const Location loc("l", Polytope(A, rhs), {jump}, LinearSys(F), c);
    const std::vector<test::record::Field> of_jump = {field("guard/A", Ag),
                                                      field("guard/b", g),
                                                      field("reset/A", R),
                                                      field("reset/c", r),
                                                      {"target", {0}}};
    check_texts(jump.record(), of_jump, "", b + ": transition");
    // the location and what holds it show its data under their own path
    const auto at = [&](const std::string &p) {
        return std::vector<test::record::Field>{field(p + "invariant/A", A),
                                                field(p + "invariant/b", rhs),
                                                field(p + "dynamics/A", F),
                                                field(p + "c", c),
                                                field(p + "transition 0/guard/A", Ag),
                                                field(p + "transition 0/reset/c", r)};
    };
    check_texts(loc.record(), at(""), "", b + ": location");
    const HybridAutomaton automaton("ha", {loc});
    check_texts(automaton.record(), at("location 0/"), "", b + ": hybridAutomaton");
    const ParallelHybridAutomaton parallel("pha", {automaton, automaton}, {{}, {}});
    std::vector<test::record::Field> both = at("component 0/location 0/");
    for (const test::record::Field &f : at("component 1/location 0/")) {
        both.push_back(f);
    }
    check_texts(parallel.record(), both, "", b + ": parallelHybridAutomaton");
}

/// A controlled system, and a partition of a box.
void controlled_and_partition(Rng &rng, const std::string &b) {
    const double a = rng.uniform(1.5, 9.0), dt = rng.uniform(1.5, 9.0);
    const NonlinearSys plant(
        [a](const Vars &x, const Vars &u) { return Vars{Expr(a) * x[0] + u[0]}; }, 1, 1);
    const nn::NeuralNetwork net({nn::Linear(random(rng, {1, 1}), random(rng, {1}))});
    const Record record = NeurNetContrSys(plant, net, dt).record();
    check_texts(record, {{"dt", {dt}}}, "", b + ": neurNetContrSys");
    equations(*std::get<std::shared_ptr<const Record>>(record.fields.front().value), {a}, {"x1'"},
              b + ": neurNetContrSys, the plant");
    const Tensor inf = random(rng, {2}), sup = inf + random(rng, {2}).abs();
    check_texts(Partition(Interval(inf, sup), {3, 4}).record(),
                {field("inf", inf), field("sup", sup), {"nr_of_segments", {3, 4}}}, "",
                b + ": partition");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(12);
        for (int k = 0; k < 3; ++k) {
            matrix_systems(rng, b);
            function_systems(rng, b);
            hybrid(rng, b);
            controlled_and_partition(rng, b);
        }
    });
    return test::finish("dynamics record property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
