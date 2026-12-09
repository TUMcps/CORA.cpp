// test_specification_inverse_classes - the safe set of a specification may be a set of any class
//
// A specification works on the halfspaces of its set: the set of a class with a polytope form is
// converted to it, and a class without one is refused.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's specification takes a polytope or a set that converts to one by MATLAB.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unsafe polytope of a safe set: the inverse of the specification of that set.
Polytope unsafe_of(const Set &S) {
    return inverse({Specification::safe_set(S)})[0].set().as<Polytope>();
}

/// A set of every class that converts to a polytope keeps its interval; the others are refused.
void every_class_with_a_polytope_form(const std::string &b) {
    const Zonotope Z(vec({1.0, -1.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}}));
    const std::vector<std::pair<std::string, Set>> exact = {
        {"Interval", Set(Interval(vec({0.0, 0.0}), vec({1.0, 2.0})))},
        {"Zonotope", Set(Z)},
        {"ConZonotope", Set(ConZonotope(Z))},
        {"ZonoBundle", Set(ZonoBundle::from(Z))},
        {"Polytope", Set(Polytope(Interval(vec({0.0, 0.0}), vec({1.0, 2.0}))))},
    };
    for (const auto &[name, S] : exact) {
        const Interval box = unsafe_of(S).interval();
        check(test::close(box.inf(), S->interval().inf(), 1e-9) &&
                  test::close(box.sup(), S->interval().sup(), 1e-9),
              b + ": " + name + " keeps its interval");
    }
    check(unsafe_of(Set(EmptySet::empty(2))).dim() == 2, b + ": EmptySet becomes a polytope");
    check(unsafe_of(Set(Fullspace::inf(2))).dim() == 2, b + ": Fullspace becomes a polytope");
    // a capsule and a polynomial zonotope convert to a polytope only by an approximation
    check(test::throws(
              [&] { (void)unsafe_of(Set(Capsule(vec({1.0, -1.0}), vec({1.0, 0.0}), 0.5))); }),
          b + ": Capsule is refused");
    check(test::throws([&] { (void)unsafe_of(Set(PolyZonotope(Z))); }),
          b + ": PolyZonotope is refused");
}

/// An ellipsoid has no polytope form.
void a_class_without_one_is_refused() {
    const Set E(Ellipsoid(vec({1.0, -1.0}), Tensor::eye(2)));
    check(test::raises([&] { (void)unsafe_of(E); }, Error::noops), "an ellipsoid is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { every_class_with_a_polytope_form(b); });
    a_class_without_one_is_refused();
    return test::finish("specification inverse classes");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
