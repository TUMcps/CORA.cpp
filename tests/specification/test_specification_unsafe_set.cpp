// test_specification_unsafe_set - specification unsafe_set: a halfspace the set must not touch

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/specification.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval `[1, 3] x [0, 2]` as a zonotope.
Zonotope box() { return {Tensor({2.0, 1.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})}; }

/// The unsafe halfspace {x | a'x <= b}.
Specification halfspace(double a1, double a2, double offset) {
    return Specification::unsafe_set(Polytope(Tensor({{a1, a2}}), vec({offset})));
}

/// The unsafe halfspace must not touch the set.
void unsafe_set(const std::string &b) {
    const Zonotope Z = box();
    check(halfspace(1.0, 0.0, 0.5).check(Z), b + ": x1 <= 0.5 is clear");
    check(!halfspace(1.0, 0.0, 1.0).check(Z), b + ": touching counts");
    check(!halfspace(1.0, 0.0, 2.0).check(Z), b + ": overlapping");
    check(!halfspace(1.0, 0.0, 9.0).check(Z), b + ": containing");
    check(halfspace(0.0, -1.0, -2.5).check(Z), b + ": x2 >= 2.5 is clear");
    check(halfspace(1.0, 0.0, 0.5).type() == SpecType::unsafe_set, b + ": the type");
    // any set class the polytope can intersect
    check(halfspace(1.0, 0.0, 0.5).check(Interval(test::vec({1.0, 0.0}), test::vec({3.0, 2.0}))),
          b + ": an interval");
    check(!halfspace(1.0, 0.0, 1.5).check(ConZonotope(Z)), b + ": a constrained zonotope");
    check(halfspace(1.0, 0.0, 0.5).check(ZonoBundle({Z, Z})), b + ": a bundle");
    // no intersection test between a polytope and an ellipsoid: refused, not guessed
    check(test::raises(
              [&] { halfspace(1.0, 0.0, 0.5).check(Ellipsoid(Tensor({{1.0, 0.0}, {0.0, 1.0}}))); },
              Error::noops),
          b + ": an ellipsoid has no intersection test");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { unsafe_set(b); });
    return test::finish("specification unsafe_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
