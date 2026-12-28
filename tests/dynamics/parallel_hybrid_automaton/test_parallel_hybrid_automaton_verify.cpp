// test_parallel_hybrid_automaton_verify - verify of a bouncing ball as a parallel automaton
//
// The ball as the one component of a parallel automaton: a formula that every run satisfies holds,
// one that runs violate is not shown; final_locations are refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: hybridDynamics/@hybridDynamics/verify.m
// PROPERTY: hybridDynamics/@hybridDynamics/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::tensor;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ball on the floor x >= 0 with the restitution 0.75.
HybridAutomaton aux_ball() {
    const Polytope floor(Tensor({{-1.0, 0.0}}), vec({0.0}));
    const Polytope guard(Tensor({{0.0, 1.0}}), vec({0.0}), Tensor({{1.0, 0.0}}), vec({0.0}));
    const LinearReset bounce(Tensor({{1.0, 0.0}, {0.0, -0.75}}));
    const std::vector<Transition> trans{Transition(guard, bounce, 0)};
    const Tensor A({{0.0, 1.0}, {0.0, 0.0}});
    const Location fall("fall", floor, trans, LinearSys(A, Tensor::zeros({2, 1})),
                        vec({0.0, -9.81}));
    return HybridAutomaton("ball", {fall});
}

/// The ball dropped from heights in [1, 1.2] at rest, up to 1.5 s.
HybridReachProblem aux_drop() {
    HybridReachProblem p;
    p.initial_set = Interval(vec({1.0, 0.0}), vec({1.2, 0.0})).zonotope();
    p.t_final = 1.5;
    return p;
}

/// The step 0.02.
alg::HybridStandard aux_alg() {
    alg::HybridStandard a;
    a.time_step = {0.02};
    return a;
}

/// The ball as the one component of a parallel automaton, and the refused final_locations.
void parallel_verdicts() {
    const auto x = StlExpr::variables("x", 2);
    const ParallelHybridAutomaton PHA("balls", {aux_ball()}, {{InputBind{-1, 0}}});
    ParallelReachProblem p;
    p.initial_set = aux_drop().initial_set;
    p.start_locations = {0};
    p.input_set = Zonotope(vec({0.0}), Tensor::zeros({0, 1}));
    p.t_final = 1.5;
    check(PHA.verify(p, (x[0] < 1.3).globally(StlInterval(0, 1.4)), aux_alg()),
          "parallel: the ball stays below 1.3");
    check(!PHA.verify(p, (x[0] < 0.5).globally(StlInterval(0, 1.4)), aux_alg()),
          "parallel: the ball does not stay below 0.5");
    // random bounds on the height: the verdict is that of the automaton alone
    Rng rng(4);
    const HybridReachProblem single = aux_drop();
    for (int i = 0; i < 4; ++i) {
        const double h = rng.uniform(1, 0.9, 1.6)[0];
        const auto phi = (x[0] < h).globally(StlInterval(0, 1.4));
        check(PHA.verify(p, phi, aux_alg()) == aux_ball().verify(single, phi, aux_alg()),
              "the verdict of the automaton alone");
    }
    p.final_locations = {{0}};
    check(test::raises(
              [&] { (void)PHA.verify(p, (x[0] < 1.3).globally(StlInterval(0, 1.4)), aux_alg()); },
              Error::not_supported),
          "final_locations");
    ChecksScope off(false);
    p.final_locations = {};
    check(PHA.verify(p, (x[0] < 1.3).globally(StlInterval(0, 1.4)), aux_alg()), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    parallel_verdicts();
    return test::finish("parallelHybridAutomaton verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
