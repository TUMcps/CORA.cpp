// test_cont_set_boundary_point - ContSet::boundary_point through the base class, on several classes
//
// The point where a random ray from the center of an interval and of a zonotope leaves it, and the
// refused arguments.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/boundaryPoint.m
// PROPERTY: contSet/@contSet/boundaryPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope of the plane with three generators that is not axis-aligned.
Zonotope plane_zonotope() {
    return Zonotope(vec({1.0, -0.5}), Tensor({{1.0, 0.4}, {0.2, 0.7}, {-0.3, 0.5}}));
}

/// boundary_point: the point lies on the ray, in the set, and a step beyond it is outside.
void boundary_point_of_interval_and_zonotope(const std::string &b) {
    Rng rng(4);
    const Interval box(vec({-1.0, 0.0}), vec({3.0, 2.0}));
    const ContSet &B = box;
    const Zonotope Z = plane_zonotope();
    for (const ContSet *S : std::vector<const ContSet *>{&box, &Z}) {
        const Tensor start = S->center();
        for (int k = 0; k < 10; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            const Tensor dir = vec(d);
            const Tensor x = S->boundary_point(dir);
            const Tensor beyond = start + (x - start) * 1.01;
            check(S->contains(x, "exact", 1e-9).all() && !S->contains(beyond).all(),
                  b + ": on the boundary of " + S->class_name());
            // the point is start + t dir for t >= 0
            const std::vector<double> r = (x - start).data();
            check(r[0] * d[1] - r[1] * d[0] < 1e-8 && r[0] * d[0] + r[1] * d[1] > 0,
                  b + ": on the ray of " + S->class_name());
        }
    }
    // the inputs: the direction, the start and the class
    check(test::raises([&] { B.boundary_point(vec({0.0, 0.0})); }, Error::wrong_value),
          b + ": a zero direction");
    check(test::raises([&] { B.boundary_point(vec({1.0, 0.0}), vec({10.0, 10.0})); },
                       Error::wrong_value),
          b + ": a start outside");
    check(test::raises([&] { B.boundary_point(vec({1.0, 0.0, 0.0})); }, Error::dimension_mismatch),
          b + ": a direction of another dimension");
    check(test::raises([&] { B.boundary_point(vec({1.0, 0.0}), vec({std::nan(""), 0.0})); },
                       Error::wrong_value),
          b + ": a NaN start");
    check(test::raises([&] { B.boundary_point(vec({1.0, 0.0}), vec({0.0, 0.0, 0.0})); },
                       Error::dimension_mismatch),
          b + ": a start of another dimension");
    check(test::raises([&] { Polytope(box).boundary_point(vec({1.0, 0.0})); }, Error::noops),
          b + ": a class without it");
    const ContSet &E = Interval::empty(2);
    check(E.boundary_point(vec({1.0, 0.0}), vec({0.0, 0.0})).shape() == Shape{2, 0},
          b + ": the empty set has no point");
    // with the checks off a valid ray gives the same point
    ChecksScope off(false);
    check(test::close(B.boundary_point(vec({1.0, 0.0})), vec({3.0, 1.0})), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(
        [](const std::string &b) { boundary_point_of_interval_and_zonotope(b); });
    return test::finish("cont_set boundary_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
