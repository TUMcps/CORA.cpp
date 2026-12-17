// test_transition_compose - Transition: labels, instant guards, lift and synchronize
//
// On random points (fixed seeds): a lifted guard holds a point iff the guard holds its block, and
// the lifted reset maps the block; the guard of synchronized transitions holds a point iff every
// guard does, and their resets add up (nonlinear if one is); a guard without constraints is
// instant.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Johann Schoepfer, Mark Wetzlinger
// CORA: hybridDynamics/@transition/lift.m
// CORA: hybridDynamics/@transition/synchronize.m
// PROPERTY: hybridDynamics/@transition/lift.m
// PROPERTY: hybridDynamics/@transition/synchronize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <optional>
#include <variant>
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

/// Whether a polytope guard holds the point.
bool aux_holds(const Transition &t, const Tensor &p) {
    return bool(std::get<Polytope>(t.guard()).contains(p));
}

/// The label, the instant guard and the reset of either kind.
void label_and_instant() {
    const Transition t(Interval(vec({0.0}), vec({1.0})), LinearReset(Tensor::eye(1)), 0, "go");
    check(t.label() == "go" && !t.is_instant(), "transition: the label, not instant");
    const Transition i(Polytope::inf(2), LinearReset(Tensor::eye(2)), 1);
    check(i.label().empty() && i.is_instant(), "transition: a guard of the whole space is instant");
    const Transition n(Polytope::inf(1), NonlinearReset({Expr::var(0) * Expr::var(0)}, 1, 0), 0);
    check(std::holds_alternative<NonlinearReset>(n.reset()) && reset_post_state_dim(n.reset()) == 1,
          "transition: a nonlinear reset");
    const LevelSet L(Expr::var(0) * Expr::var(0) - Expr(1.0), 1, CompOp::le);
    const Transition l(L, LinearReset(Tensor::eye(1)), 0);
    const Transition ll = l.lift(3, 0, {2}, {}, true);
    check(std::get<LevelSet>(ll.guard()).dim() == 3 &&
              bool(std::get<LevelSet>(ll.guard()).contains(vec({5.0, 5.0, 0.5}))) &&
              !bool(std::get<LevelSet>(ll.guard()).contains(vec({0.0, 0.0, 2.0}))),
          "lift: a level set guard on its state");
}

/// lift: the guard on the block, the reset on the block, target and label kept.
void lift_on_the_block() {
    Rng rng(21);
    const Transition t(
        Interval(vec({0.0, -1.0}), vec({1.0, 1.0})),
        LinearReset(Tensor::from_data({0, 1, 1, 0}, {2, 2}), std::nullopt, vec({1.0, 2.0})), 3,
        "sync");
    const Transition L = t.lift(4, 0, {3, 1}, {}, true);
    check(L.target() == 3 && L.label() == "sync", "lift: target and label kept");
    for (int k = 0; k < 50; ++k) {
        const Tensor p = Tensor::from_data(rng.uniform(4, -1.5, 1.5), {4});
        const std::vector<double> v = p.data();
        check(aux_holds(L, p) == aux_holds(t, vec({v[3], v[1]})), "lift: the guard on the block");
        check(close(reset_evaluate(L.reset(), p), {v[0], v[3] + 2.0, v[2], v[1] + 1.0}, 1e-14),
              "lift: the reset on the block, the rest kept");
    }
}

/// synchronize: the intersection of the guards, the resets added.
void synchronize_jumps_together() {
    Rng rng(22);
    const Transition a(Interval(vec({0.0}), vec({1.0})), LinearReset(Tensor::eye(1) * 2.0), 1, "s");
    const Transition b(Interval(vec({-1.0}), vec({0.5})),
                       NonlinearReset({Expr::var(0) * Expr::var(0)}, 1, 0), 0, "s");
    const Transition j = Transition::synchronize(
        {a.lift(3, 0, {0}, {}, false), b.lift(3, 0, {2}, {}, false)}, {1}, 7);
    check(j.target() == 7 && j.label() == "s" && std::holds_alternative<NonlinearReset>(j.reset()),
          "synchronize: the target, the label, nonlinear if one reset is");
    for (int k = 0; k < 50; ++k) {
        const Tensor p = Tensor::from_data(rng.uniform(3, -1.5, 1.5), {3});
        const std::vector<double> v = p.data();
        check(aux_holds(j, p) == (aux_holds(a, vec({v[0]})) && aux_holds(b, vec({v[2]}))),
              "synchronize: the intersection of the guards");
        check(close(reset_evaluate(j.reset(), p), {2 * v[0], v[1], v[2] * v[2]}, 1e-14),
              "synchronize: the resets of the blocks, the identity state kept");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    label_and_instant();
    lift_on_the_block();
    synchronize_jumps_together();
    return test::finish("transition: lift and synchronize");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
