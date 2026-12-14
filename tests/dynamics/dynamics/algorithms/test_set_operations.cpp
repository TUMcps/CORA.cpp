// test_set_operations - the operations of a step and the dispatch on the class of the initial set
//
// The constraint of each step holds for the zonotope and the polynomial zonotope and names the
// first operation another class lacks; dispatch_set calls the function once with the set in its
// class and refuses any other class with Error::not_supported, naming the lacking operation.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Linear = alg::StandardOperations;
using Discrete = alg::DiscreteLinearizationOperations;

// the classes the steps are instantiated for have their operations
static_assert(Linear::all<Zonotope> && Linear::all<PolyZonotope>);
static_assert(Discrete::all<Zonotope> && Discrete::all<PolyZonotope>);
static_assert(alg::DiscreteStandardOperations::all<PolyZonotope>);
static_assert(!Linear::all<Interval> && !Linear::all<Ellipsoid>);

/// The first operation a class lacks, and none for a class that has them all.
void the_lacking_operation() {
    check(Linear::lacking<Zonotope>() == nullptr, "lacking: a zonotope has every operation");
    check(std::string(Linear::lacking<Ellipsoid>()) == "linear_map with an interval matrix",
          "lacking: the first one of an ellipsoid");
    check(Linear::names().find("reduce") != std::string::npos, "names: the operations listed");
}

/// The set reaches f in its class; any other class is refused with the operation it lacks.
void the_dispatch(const std::string &b) {
    const Zonotope Z(test::vec({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    const auto kind = [&](const Set &X) {
        return alg::dispatch_set<Linear, Zonotope, PolyZonotope>(
            X, "its steps", [](const auto &S) { return S.class_name(); });
    };
    check(kind(Set(Z)) == "Zonotope" && kind(Set(PolyZonotope(Z))) == "PolyZonotope",
          b + ": the set in its class");
    const Interval I(test::vec({0.0, 0.0}), test::vec({1.0, 1.0}));
    check(test::raises([&] { kind(Set(I)); }, Error::not_supported,
                       "an Interval has no linear_map with an interval matrix"),
          b + ": an interval is refused with the operation it lacks");
    check(test::raises([&] { kind(Set(Ellipsoid(I))); }, Error::not_supported,
                       "its steps propagate a Zonotope or a PolyZonotope"),
          b + ": the message names the classes");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_lacking_operation();
    test::for_each_backend([](const std::string &b) { the_dispatch(b); });
    return test::finish("set operations");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
