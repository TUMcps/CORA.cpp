// test_parallel_hybrid_automaton_merge_flows - the flow of a location tuple
//
// CORA's unit test mergeFlows_01: two linear components that read each other's outputs C x. A
// nonlinear component makes the merged flow nonlinear, the bound output substituted; a linear
// parametric flow is refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's mergeFlows_01: the blocks A_i and the couplings B_i C_j.
void cora_merge_flows() {
    const Tensor A11 = Tensor::from_data({0, -1, 1, 0}, {2, 2}), B11 = Tensor::eye(2);
    const Tensor C11 = Tensor::from_data({0.05, 0.05}, {1, 2});
    const Tensor A21 = Tensor::from_data({0, 1, -1, 1, 0, 0, 0, 1, 0}, {3, 3});
    const Tensor B21 = Tensor::from_data({0, -1, 0}, {3, 1});
    const Tensor C21 = Tensor::from_data({0, 0, 0.05, 0.05, 0.05, 0}, {2, 3});
    const HybridAutomaton H1("H1",
                             {Location("l", test::half({1, 1}, 0), {}, LinearSys(A11, B11, C11))});
    const HybridAutomaton H2(
        "H2", {Location("l", test::half({1, 1, 1}, 1), {}, LinearSys(A21, B21, C21))});
    const ParallelHybridAutomaton P("p", {H1, H2},
                                    {{InputBind{1, 0}, InputBind{1, 1}}, {InputBind{0, 0}}});
    const Flow f = P.merge_flows({0, 0});
    const Tensor top = Tensor::concat({A11, B11.matmul(C21)}, 1);
    const Tensor bottom = Tensor::concat({B21.matmul(C11), A21}, 1);
    check(close(std::get<LinearSys>(f).A(), Tensor::concat({top, bottom}, 0), 1e-15) &&
              P.input_dim() == 0,
          "mergeFlows: CORA's unit test 01");
}

/// x' = -x^2 + u (u global), y' = -y + x (x the output of the first): one nonlinear flow.
void nonlinear_merge() {
    using tensor::Expr;
    const NonlinearSys nl(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{Expr(-1.0) * x[0] * x[0] + u[0]};
        },
        1, 1);
    const HybridAutomaton H1("H1", {Location("l", test::half({1}, 5), {}, nl)});
    const HybridAutomaton H2(
        "H2", {Location("l", test::half({1}, 5), {}, LinearSys(test::m1(-1), test::m1(1)))});
    const ParallelHybridAutomaton P("p", {H1, H2}, {{InputBind{-1, 0}}, {InputBind{0, 0}}});
    const Flow f = P.merge_flows({0, 0});
    const auto &sys = std::get<NonlinearSys>(f);
    Rng rng(4);
    bool same = true;
    // random states and inputs: x' = -x^2 + u, y' = -y + x
    for (int k = 0; k < 10; ++k) {
        const std::vector<double> x = rng.uniform(2, -2.0, 2.0), u = rng.uniform(1, -1.0, 1.0);
        const Tensor dx = sys.dynamics(vec({x[0], x[1]}), vec({u[0]}));
        same = same && close(dx, vec({-x[0] * x[0] + u[0], -x[1] + x[0]}), 1e-14);
    }
    check(same, "mergeFlows: a nonlinear flow substituted");
    // without global inputs: a system of the states alone
    const ParallelHybridAutomaton Q("q", {H2}, {{InputBind{-1, 0}}});
    const HybridAutomaton H3("H3", {Location("l", test::half({1}, 5), {},
                                             NonlinearSys(
                                                 [](const std::vector<Expr> &x) {
                                                     return std::vector<Expr>{Expr(-1.0) * x[0]};
                                                 },
                                                 1))});
    const Flow g = ParallelHybridAutomaton("r", {H3}, {{}}).merge_flows({0});
    check(close(std::get<NonlinearSys>(g).dynamics(vec({2.0})), vec({-2.0}), 0) &&
              Q.input_dim() == 1,
          "mergeFlows: a nonlinear flow without inputs");
}

/// A linear parametric flow is refused.
void parametric_refused() {
    const Zonotope A = Zonotope::matrix(test::m1(-1), test::m1(0.1).expand_dims(0));
    const HybridAutomaton H(
        "H", {Location("l", test::half({1}, 5), {}, LinParamSys(A, Tensor::zeros({1, 1})))});
    check(test::raises(
              [&] { ParallelHybridAutomaton("p", {H}, {{InputBind{-1, 0}}}).merge_flows({0}); },
              Error::not_supported),
          "mergeFlows: a linear parametric flow is refused");
}


/// With the checks off a valid tuple gives the same flow.
void checks_off() {
    const ParallelHybridAutomaton P = test::thermostats();
    const Tensor A = std::get<LinearSys>(P.merge_flows({0, 1})).A();
    ChecksScope off(false);
    check(close(std::get<LinearSys>(P.merge_flows({0, 1})).A(), A, 0),
          "mergeFlows: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    cora_merge_flows();
    nonlinear_merge();
    parametric_refused();
    checks_off();
    return test::finish("parallel hybrid automaton: mergeFlows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
