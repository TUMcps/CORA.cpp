// test_lean_location_instant_reset - the instant jump of a location against CORALean
//
// The set after an instant jump, in a reach with the float steps, is transition.jump of the set
// before it, bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/instantReset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/float_steps_flow.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An instant jump: the set of the next branch is transition.jump of the instant branch's set.
void aux_instant(test::oracle::Random &rnd) {
    const Tensor W = rnd.matrix(2, 2), w = rnd.point(2);
    const Polytope box(Interval(Tensor::from_data({-4, -4}, {2}), Tensor::from_data({4, 4}, {2})));
    const HybridAutomaton H(
        "H",
        {Location("jump", box, {Transition(Polytope::inf(2), LinearReset(W, std::nullopt, w), 1)},
                  LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})),
                  Tensor::from_data({0.0, 0.0}, {2})),
         Location("stay", Polytope::inf(2), {},
                  LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})),
                  Tensor::from_data({0.0, 0.0}, {2}))});
    const Zonotope X(rnd.point(2), rnd.matrix(3, 2));
    // the float steps, which the lean backend computes
    alg::HybridStandard alg = test::float_steps({.time_step = {0.25}});
    alg.guard_intersect = alg::ZonoGirard{};
    const HybridReachSet R = H.reach({.initial_set = X, .t_final = 0.5}, alg);
    test::check(R.branches.size() >= 2 && R.branches[0].algorithm == "instant",
                "instantReset: an instant branch, then the reset set");
    const Zonotope &before = R.branches[0].time_point.front().as<Zonotope>();
    const Zonotope &after = R.branches[1].time_point.front().as<Zonotope>();
    const lean::Zonotope jump = lean::Transition::jump(W, w.expand_dims(-1), before);
    const Tensor jg = jump.generators().gather();
    test::oracle::check("instantReset.c", after.center().expand_dims(-1), jump.center().gather());
    test::oracle::check("instantReset.G", after.generators().matrix_transpose(),
                        jg.slice(-1, 0, after.nr_generators()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("transition.jump", aux_instant);
    return test::finish("lean location instant_reset");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
