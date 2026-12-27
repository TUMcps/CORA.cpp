// test_location_with_output - components that read y = g(x, u) of another location
//
// A linear component whose output has an offset and a feedthrough keeps the merged flow linear, a
// nonlinear output makes it nonlinear; a reset reads the output too. Checked by hand.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeTransitionSets.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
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

/// The location x' = -x + u of one state and one input.
Location stable() {
    const Tensor A = Tensor::from_data({-1}, {1, 1}), B = Tensor::from_data({1}, {1, 1});
    return Location("a", Polytope::inf(1), {}, LinearSys(A, B));
}

/// Component a with the output g, read by z' = 2 y + 1 whose jump sets z to 3 y.
ParallelHybridAutomaton network(const std::vector<Expr> &g, const InputBind &input = {-1, 0}) {
    const Tensor zero = Tensor::zeros({1, 1});
    const Transition jump(Polytope::inf(1), LinearReset(zero, Tensor::from_data({3}, {1, 1})), 0);
    const Location reader("b", Polytope::inf(1), {jump},
                          LinearSys(zero, Tensor::from_data({2}, {1, 1})), vec({1}));
    return ParallelHybridAutomaton("net",
                                   {HybridAutomaton("a", {stable().with_output(g)}),
                                    HybridAutomaton("b", {reader.with_output({Expr::var(1)})})},
                                   {{input}, {InputBind{0, 0}}});
}

/// y = 4 x + 5 u + 6: z' = 8 x + 10 u + 13 stays linear.
void affine_output() {
    const MergedFlow f =
        network({Expr::var(0) * 4.0 + Expr::var(1) * 5.0 + 6.0}).merge_flows({0, 0});
    const auto &sys = std::get<LinearSys>(f.flow);
    check(close(sys.A(), {-1, 0, 8, 0}) && close(*sys.B(), {1, 10}) && close(*f.c, {0, 13}),
          "an affine output");
}

/// y = sin(x): z' = 2 sin(x) + 1, and the jump z := 3 sin(x) keeps x.
void nonlinear_output() {
    const Location joint = network({sin(Expr::var(0))}).location_product({0, 0});
    const auto &f = std::get<NonlinearSys>(joint.flow()).expressions();
    check(close(f[1].eval({0.3, 9, 0.5}), 2 * std::sin(0.3) + 1) &&
              close(f[0].eval({0.3, 9, 0.5}), 0.2),
          "a nonlinear output");
    const auto &reset = std::get<NonlinearReset>(joint.transitions()[0].reset());
    check(close(reset.evaluate(vec({0.3, 9}), vec({0.5})), {0.3, 3 * std::sin(0.3)}),
          "a reset that reads it");
}

/// What with_output and the network refuse.
void refused() {
    check(test::raises([] { stable().with_output({}); }, Error::wrong_value, "at least one output"),
          "no output");
    check(test::raises([] { stable().with_output({Expr::var(2)}); }, Error::wrong_value,
                       "the variable 2"),
          "a variable that is no state or input");
    // a reads the output of b, which is its input, which is the output of a
    const ParallelHybridAutomaton loop = network({Expr::var(1)}, {1, 0});
    check(test::raises([&] { loop.merge_flows({0, 0}); }, Error::not_supported,
                       "depend on themselves"),
          "an algebraic loop");
}

/// A valid call without the checks gives the same.
void checks_off() {
    ChecksScope off(false);
    check(stable().with_output({Expr::var(0)}).output().size() == 1 && stable().output().empty(),
          "the outputs with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    affine_output();
    nonlinear_output();
    refused();
    checks_off();
    return test::finish("location: with_output");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
