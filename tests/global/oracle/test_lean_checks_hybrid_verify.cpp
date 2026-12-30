// test_lean_checks_hybrid_verify - the verdicts of verify on hybrid automata
//
// HybridAutomaton::verify answers from CORA.cpp's reachable sets and a model check of the formula.
// The oracle computes the branches of CORALean's proven hybrid reach for the same problem, at the
// directed rounding of binary64, and accepts the verdict `true` of an invariant if none of their
// sets meets its complement; on a bound that does not hold both say no.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@hybridDynamics/verify.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A clock x1' = 1 up to x1 = 1, then x2 := x2 + 10 into a location where x2' = -x2 / 2.
HybridAutomaton aux_automaton() {
    const Tensor still = Tensor::zeros({2, 2}), B = Tensor::zeros({2, 1});
    const Tensor A = Tensor({{0.0, 0.0}, {0.0, -0.5}}), I = Tensor::eye(2);
    const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}),
                         Tensor({1.0}));
    const LinearReset jump(I, std::nullopt, Tensor({0.0, 10.0}));
    return HybridAutomaton(
        "verdict", {Location("a", Polytope(Tensor({{1.0, 0.0}}), Tensor({1.0})),
                             {Transition(guard, jump, 1)}, LinearSys(still, B), Tensor({1.0, 0.0})),
                    Location("b", Polytope::inf(2), {}, LinearSys(A, B), Tensor({1.0, 0.0}))});
}

/// verify of globally x2 < bound against the proven reach.
void aux_verdict(double bound, bool expected) {
    const HybridAutomaton HA = aux_automaton();
    const HybridReachProblem problem{
        .initial_set = Zonotope(Tensor({0.0, 0.0}), Tensor({{0.125, 0.0}, {0.0, 0.125}})),
        .t_final = 2.0};
    const alg::HybridStandard alg{
        .time_step = {0.125},
        .flow = {alg::Standard{.zonotope_order = 10}},
        .guard_intersect = alg::NondetGuard{{alg::Enclose::box}, alg::CutBox::fm, 4}};
    const Stl below = Stl::compare(StlCmp::lt, StlExpr::variables("x", 2)[1], StlExpr(bound))
                          .globally(StlInterval(0.0, 2.0));
    const std::string what = "verify x2 < " + std::to_string(bound);
    // the verdict of CORA.cpp
    const bool verified = HA.verify(problem, below, alg);
    // the unsafe set x2 >= bound for the oracle
    const std::vector<HybridSpecification> specs{{Specification::unsafe_set(
        Polytope(Tensor({{0.0, -1.0}}), Tensor({-bound})))}};
    const lean::DTypeScope directed("binary64");
    const bool proven = lean::HybridAutomaton::verified_sound(HA, problem, alg, specs);
    test::check(!verified || proven, what + ": the oracle refuses the verdict of verify");
    test::check(verified == expected && proven == expected, what + ": the expected verdicts");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("hybridAutomaton.reachSound")) {
        return test::finish("lean checks of hybrid verdicts");
    }
    oracle::run("hybridAutomaton.reachSound", [](oracle::Random &) {
        aux_verdict(20.0, true);
        aux_verdict(5.0, false);
    });
    return test::finish("lean checks of hybrid verdicts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
