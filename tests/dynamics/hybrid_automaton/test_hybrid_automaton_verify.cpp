// test_hybrid_automaton_verify - verify of a bouncing ball
//
// The ball dropped from [1, 1.2] with the restitution 0.75: formulas that every run satisfies hold,
// ones that runs violate are not shown; 20 simulated runs (fixed seed) stay below the bound that is
// shown. final_locations and another method are refused.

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
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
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

/// The verdicts, and the runs satisfy the formula that holds.
void verdicts() {
    const auto x = StlExpr::variables("x", 2);
    const Stl below = (x[0] < 1.3).globally(StlInterval(0, 1.4));
    const Stl low = (x[0] < 0.5).globally(StlInterval(0, 1.4));
    const HybridAutomaton HA = aux_ball();
    check(HA.verify(aux_drop(), below, aux_alg()), "the ball stays below 1.3");
    check(!HA.verify(aux_drop(), low, aux_alg()), "the ball does not stay below 0.5");
    Rng rng(3);
    const Trajectory T = HA.simulate_random(aux_drop(), 20, rng);
    bool all = true;
    for (const Tensor &p : T.points()) {
        all = all && p.slice(1, 0, 1).max().item() < 1.3;
    }
    check(all, "the runs stay below 1.3");
}

/// final_locations and an unknown method are refused.
void refusals() {
    {
        ChecksScope off(false);
        const auto y = StlExpr::variables("x", 2);
        check(aux_ball().verify(aux_drop(), (y[0] < 1.3).globally(StlInterval(0, 1.4)), aux_alg()),
              "the checks off");
    }
    const auto x = StlExpr::variables("x", 2);
    const Stl below = (x[0] < 1.3).globally(StlInterval(0, 1.4));
    HybridReachProblem p = aux_drop();
    check(test::raises([&] { (void)aux_ball().verify(p, below, aux_alg(), "exact"); },
                       Error::wrong_value),
          "an unknown method");
    p.final_locations = {0};
    check(test::raises([&] { (void)aux_ball().verify(p, below, aux_alg()); }, Error::not_supported),
          "final_locations");
}

/// A bound that a coarse step does not show and the halved steps do.
void refinement() {
    const HybridAutomaton ball = aux_ball();
    const std::vector<StlExpr> x = StlExpr::variables("x", 2);
    const Stl below = (x[0] < 1.3).globally(StlInterval(0, 0.6));
    HybridReachProblem drop = aux_drop();
    drop.t_final = 0.6;
    alg::HybridStandard coarse;
    coarse.time_step = {0.2};
    check(!ball.verify(drop, below, coarse, "signals", 0), "the coarse step alone");
    check(ball.verify(drop, below, coarse, "signals", 2), "refined, the bound is shown");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    refinement();
    verdicts();
    refusals();
    return test::finish("hybridAutomaton verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
