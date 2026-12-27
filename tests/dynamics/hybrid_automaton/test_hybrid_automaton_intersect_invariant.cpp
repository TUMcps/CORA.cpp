// test_hybrid_automaton_intersect_invariant - the option intersect_invariant of the hybrid reach
//
//   HAND       x1' = 1 up to x1 = 1: with the option no set over a step goes beyond 1, without it
//   one
//              does; the jump and its time stay the same
//   STATED PROPERTY  the states of the runs before the guard stay in the sets
//   ERROR      an invariant that is a level set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/potOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x' = (1, 0) in the invariant, which a run leaves at x1 = 1.
HybridAutomaton aux_automaton(const Region &invariant) {
    const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}),
                         vec({1.0}));
    const Location before("before", invariant,
                          {Transition(guard, LinearReset(Tensor({{1.0, 0.0}, {0.0, 1.0}})), 1)},
                          LinearSys(Tensor({{0.0, 0.0}, {0.0, 0.0}})), vec({1.0, 0.0}));
    const Location after("after", Polytope(Tensor({{0.0, 0.0}}), vec({1.0})), {},
                         LinearSys(Tensor({{0.0, 0.0}, {0.0, 0.0}})));
    return HybridAutomaton("line", {before, after});
}

/// The reach from the box [0.0, 0.2] x [-0.1, 0.1] with steps of 0.15.
HybridReachSet aux_reach(const HybridAutomaton &HA, bool cut) {
    return HA.reach({.initial_set = Zonotope(vec({0.1, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}})),
                     .t_final = 1.2},
                    alg::HybridStandard{.time_step = {0.15}, .intersect_invariant = cut});
}

/// The largest x1 of the sets over the steps in the first location.
double aux_top(const HybridReachSet &R) {
    double top = 0;
    for (const Set &S : R.branches.at(0).time_interval) {
        top = std::max(top, S->interval().sup().data()[0]);
    }
    return top;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const HybridAutomaton HA = aux_automaton(Polytope(Tensor({{1.0, 0.0}}), vec({1.0})));
    const HybridReachSet plain = aux_reach(HA, false), cut = aux_reach(HA, true);
    check(aux_top(plain) > 1.05 && aux_top(cut) <= 1 + 1e-9, "no set beyond the invariant");
    check(!cut.proven && cut.branches.size() == plain.branches.size(), "the same jumps");
    // the points of the runs before the guard are in the sets: x1 = 0.02 + t and 0.18 + t
    const ReachSet<Set> &R = cut.branches[0];
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        const double t = (R.time_interval_times[k][0] + R.time_interval_times[k][1]) / 2;
        for (const double start : {0.02, 0.18}) {
            check(start + t > 1 || R.time_interval[k]->contains(vec({start + t, 0.05})),
                  "a run in the location is in its set");
        }
    }
    // a level set invariant
    const std::vector<tensor::Expr> x{tensor::Expr::var(0), tensor::Expr::var(1)};
    const LevelSet bent(x[0] - 1.0 + 0.0 * x[1] * x[1], 2, CompOp::le);
    check(test::raises([&] { aux_reach(aux_automaton(bent), true); }, Error::not_supported),
          "refused: a level set");
    ChecksScope off(false);
    check(aux_top(aux_reach(HA, true)) <= 1 + 1e-9, "valid with checks off");
    return test::finish("hybrid automaton intersect_invariant");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
