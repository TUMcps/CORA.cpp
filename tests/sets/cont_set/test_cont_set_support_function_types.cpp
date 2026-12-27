// test_cont_set_support_function_types - the least value and the range of a linear function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff, Tobias Ladner
// CORA: contSet/@contSet/supportFunc.m
// CORA: contSet/@contSet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One set of every class that has a support function: the box [0, 2] x [-1, 1] in the classes that
/// hold it.
std::vector<Set> sets_of_the_plane() {
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    const Zonotope Z(box);
    return {box,
            Z,
            Polytope(box),
            ConZonotope(Z),
            ZonoBundle({Z, Z}),
            PolyZonotope(Z),
            ConPolyZono(Z),
            Polygon(box)};
}

/// By hand on the box: the least value, the range, and that both follow the largest value.
void by_hand(const std::string &b) {
    const Tensor d = vec({1.0, 2.0});
    for (const Set &S : sets_of_the_plane()) {
        const std::string name = b + ": " + S.class_name();
        check(test::close(S->support_function(d).item(), 4.0), name + ": upper");
        check(test::close(S->support_function(d, "upper").item(), 4.0), name + ": \"upper\"");
        check(test::close(S->support_function(d, "lower").item(), -2.0), name + ": \"lower\"");
        const Interval I = S->support_function_range(d);
        check(I.dim() == 1 && test::close(I.inf().item(), -2.0) && test::close(I.sup().item(), 4.0),
              name + ": the range");
    }
    // the ball of radius 2 around (1, 0), and the capsule of radius 1 along x
    const Ellipsoid E(vec({1.0, 0.0}), Tensor({{4.0, 0.0}, {0.0, 4.0}}));
    const Capsule C(vec({1.0, 0.0}), vec({1.0, 0.0}), 1.0);
    for (const ContSet *S : std::vector<const ContSet *>{&E, &C}) {
        check(test::close(S->support_function(vec({1.0, 0.0}), "lower").item(), -1.0) &&
                  test::close(S->support_function_range(vec({1.0, 0.0})).sup().item(), 3.0),
              b + ": " + S->class_name());
    }
}

/// The empty set has the least value Inf and the empty range, the whole space every value.
void empty_and_unbounded() {
    const double inf = std::numeric_limits<double>::infinity();
    const EmptySet O(2);
    const Fullspace F(2);
    const Tensor d = vec({1.0, 0.0});
    check(O.support_function(d, "lower").item() == inf, "empty: the least value");
    check(O.support_function_range(d).is_empty(), "empty: the range");
    check(ConZonotope::empty(2).support_function(d, "lower").item() == inf, "empty conZonotope");
    const Interval I = F.support_function_range(d);
    check(I.inf().item() == -inf && I.sup().item() == inf, "the whole space");
}

/// A batch of directions gives a batch of values and of ranges.
void batches(const std::string &b) {
    const Zonotope Z(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const ContSet &S = Z;
    const Tensor D({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}});
    check(test::close(S.support_function(D, "lower"), {0.0, -1.0, -1.0}), b + ": three directions");
    const Interval I = S.support_function_range(D);
    check(I.inf().shape() == Shape{3, 1} && test::close(I.sup(), {2.0, 1.0, 3.0}),
          b + ": three ranges");
}

/// An unknown type, "range" with the name of its function, and a direction of another dimension.
void refusals() {
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    const Tensor d = vec({1.0, 0.0});
    check(test::raises([&] { box.support_function(d, "least"); }, Error::wrong_value), "a type");
    check(test::raises([&] { box.support_function(d, "range"); }, Error::wrong_value,
                       "support_function_range"),
          "range");
    check(test::raises([&] { box.support_function_range(vec({1.0})); }, Error::dimension_mismatch),
          "a direction");
    ChecksScope off(false);
    check(test::close(box.support_function(d, "lower").item(), 0.0), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        by_hand(b);
        batches(b);
    });
    empty_and_unbounded();
    refusals();
    return test::finish("cont_set support_function types");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
