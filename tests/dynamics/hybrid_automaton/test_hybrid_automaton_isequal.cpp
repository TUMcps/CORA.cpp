// test_hybrid_automaton_isequal - isequal, ==, != and display of the hybrid classes
//
// Resets, transitions, locations and automata compared with copies and with changed ones (a
// matrix, a guard, a target, the order of the transitions), and the fields that display shows.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: hybridDynamics/@linearReset/isequal.m
// CORA: hybridDynamics/@linearReset/eq.m
// CORA: hybridDynamics/@linearReset/ne.m
// CORA: hybridDynamics/@nonlinearReset/isequal.m
// CORA: hybridDynamics/@nonlinearReset/eq.m
// CORA: hybridDynamics/@nonlinearReset/ne.m
// CORA: hybridDynamics/@transition/isequal.m
// CORA: hybridDynamics/@transition/eq.m
// CORA: hybridDynamics/@transition/ne.m
// CORA: hybridDynamics/@location/isequal.m
// CORA: hybridDynamics/@location/eq.m
// CORA: hybridDynamics/@location/ne.m
// CORA: hybridDynamics/@hybridAutomaton/isequal.m
// CORA: hybridDynamics/@hybridAutomaton/eq.m
// CORA: hybridDynamics/@hybridAutomaton/ne.m
// CORA: hybridDynamics/@transition/display.m
// CORA: hybridDynamics/@location/display.m
// CORA: hybridDynamics/@hybridAutomaton/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using tensor::Expr;

/// The x-component a x + u of a reset of one state and one input.
NonlinearReset nonlinear(double a) {
    return {[a](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                return std::vector<Expr>{Expr(a) * x[0] + u[0]};
            },
            1, 1, 1};
}

/// Linear and nonlinear resets, also against each other.
void resets() {
    const LinearReset R(Tensor({{2.0}}), Tensor({{1.0}}));
    const LinearReset zero_offset(Tensor({{2.0}}), Tensor({{1.0}}), Tensor({0.0}));
    check(R == zero_offset && !(R != zero_offset), "linear reset: an absent c is zero");
    check(R != LinearReset(Tensor({{2.5}}), Tensor({{1.0}})), "linear reset: another A");
    check(R != LinearReset(Tensor({{2.0}})), "linear reset: another number of inputs");
    check(R.isequal(LinearReset(Tensor({{2.5}}), Tensor({{1.0}})), 1.0), "linear reset: tol");
    check(nonlinear(2) == nonlinear(2) && nonlinear(2) != nonlinear(3), "nonlinear reset");
    check(nonlinear(2).isequal(R) && R.isequal(nonlinear(2)), "reset: linear as a function");
    check(!nonlinear(3).isequal(R), "reset: another function");
    check(test::raises([&] { (void)R.isequal(R, -1.0); }, Error::wrong_value),
          "linear reset: a negative tol");
    check(display(R).find('A') != std::string::npos, "linear reset: display shows A");
    check(display(nonlinear(2)).find("x1+") != std::string::npos,
          "nonlinear reset: display shows the equation");
}

/// The guard x <= b.
Polytope guard(double b) { return Polytope(Tensor({{1.0}}), Tensor({b})); }

/// A transition to `target` at x <= b.
Transition jump(double b, int64_t target, const std::string &label = "") {
    return {guard(b), LinearReset(Tensor({{1.0}})), target, label};
}

/// A location x' = a x with the given transitions.
Location loc(double a, std::vector<Transition> transitions, const std::string &name = "l") {
    return {name, guard(10), std::move(transitions), LinearSys(Tensor({{a}}))};
}

/// Transitions, locations and automata.
void automata() {
    check(jump(1, 0) == jump(1, 0), "transition: a copy");
    check(jump(1, 0) != jump(2, 0) && jump(1, 0) != jump(1, 1) && jump(1, 0) != jump(1, 0, "a"),
          "transition: guard, target and label count");
    const Location a = loc(-1, {jump(1, 0), jump(2, 1)});
    check(a == loc(-1, {jump(2, 1), jump(1, 0)}, "other"),
          "location: the order of the transitions and the name do not count");
    check(a != loc(-2, {jump(1, 0), jump(2, 1)}), "location: another flow");
    check(a != loc(-1, {jump(1, 0), jump(1, 0)}), "location: every transition once");
    check(a != loc(-1, {jump(1, 0)}), "location: another number of transitions");
    const HybridAutomaton A("a", {loc(-1, {jump(1, 0)})});
    check(A == HybridAutomaton("b", {loc(-1, {jump(1, 0)})}), "automaton: a copy, another name");
    check(A != HybridAutomaton("a", {loc(-1, {jump(3, 0)})}), "automaton: another guard");
    check(A != HybridAutomaton("a", {loc(-1, {jump(1, 1)}), loc(-1, {})}),
          "automaton: another number of locations");
    std::ostringstream out;
    // the displays hold the labels and the invariants
    out << a.record().summary << display(a) << display(A) << display(jump(1, 1, "go"));
    check(out.str().find("go") != std::string::npos &&
              out.str().find("invariant") != std::string::npos,
          "display: the label of the transition and the invariant of the location");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        resets();
        automata();
    });
    ChecksScope off(false);
    check(jump(1, 0) == jump(1, 0), "isequal with the checks off");
    return test::finish("hybrid automaton isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
