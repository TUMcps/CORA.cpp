// test_polytope_representsa - Polytope::representsa: whether the set is also a set of another type

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/representsa_.m
// PROPERTY: contSet/@polytope/representsa_.m
// PROPERTY: coracpp/polytope/representsa_by_test
// CORA: contSet/@polytope/isemptyobject.m
// CORA: contSet/@contSet/representsa_emptyObject.m
// CORA: contSet/@polytope/private/priv_representsa_emptySet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The types with a test of their own: origin, point, emptySet, fullspace.
void points_and_extremes(const std::string &b) {
    check(Polytope::origin(2).representsa("origin") && !test::square_h().representsa("origin"),
          b + ": origin");
    check(Polytope(Tensor({{1.0, 2.0}})).representsa("point") &&
              !test::square_v().representsa("point"),
          b + ": point");
    check(!Polytope::empty(2).representsa("point"), b + ": the empty set is no point");
    check(Polytope::empty(2).representsa("emptySet") && !test::square_h().representsa("emptySet"),
          b + ": emptySet");
    check(Polytope::inf(2).representsa("fullspace") && !test::square_h().representsa("fullspace"),
          b + ": fullspace");
    // a point in one dimension: one vertex
    check(Polytope(Tensor({{-1.0}, {1.0}}), vec({-2.0, 2.0})).representsa("point"),
          b + ": 1D point");
}

/// Intervals, halfspaces, hyperplanes and the types that ask for boundedness.
void shapes(const std::string &b) {
    check(test::square_h().representsa("interval") && !test::triangle_h().representsa("interval"),
          b + ": interval");
    // CORALean representsa_interval_cora_counterexample: x + y <= 0 leaves the point {0}
    const Tensor A({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}});
    check(Polytope(A, vec({2.0, 2.0, 0.0, 0.0, 0.0})).representsa("interval") &&
              !Polytope(A, vec({2.0, 2.0, 0.0, 0.0, 1.0})).representsa("interval"),
          b + ": interval: a row that cuts the box of the other rows");
    const Polytope halfspace(Tensor({{1.0, 1.0}}), vec({1.0}));
    const Polytope parallel(Tensor({{1.0, 0.0}, {2.0, 0.0}}), vec({1.0, 3.0}));
    check(halfspace.representsa("halfspace") && parallel.representsa("halfspace") &&
              !test::square_h().representsa("halfspace"),
          b + ": halfspace");
    const Polytope plane(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 1.0}}),
                         vec({1.0}));
    check(plane.representsa("hyperplane") && !halfspace.representsa("hyperplane"),
          b + ": hyperplane");
    check(plane.representsa("conHyperplane") && !test::square_h().representsa("conHyperplane"),
          b + ": conHyperplane");
    // one equality of zeros is no hyperplane: all of R^n, or nothing
    const Tensor open(Tensor::zeros({0, 2})), none(Tensor::zeros({0}));
    const Tensor zero(Tensor::zeros({1, 2}));
    check(!Polytope(open, none, zero, vec({0.0})).representsa("conHyperplane") &&
              !Polytope(open, none, zero, vec({1.0})).representsa("conHyperplane"),
          b + ": 0'x = b is no hyperplane");
    check(!Polytope(open, none, Tensor({{1.0, 0.0}, {1.0, 0.0}}), vec({0.0, 1.0}))
               .representsa("conHyperplane"),
          b + ": two equalities that contradict each other");
    check(Polytope(open, none, Tensor({{0.0, 0.0}, {1.0, 0.0}}), vec({0.0, 1.0}))
              .representsa("conHyperplane"),
          b + ": a row of zeros beside the equality says nothing");
    // the bounded sets are constrained zonotopes and bundles
    for (const char *type : {"conZonotope", "zonoBundle", "polyZonotope", "conPolyZono"}) {
        check(test::square_h().representsa(type) && !halfspace.representsa(type),
              b + ": bounded: " + std::string(type));
    }
    check(Polytope(Tensor({{-1.0}, {1.0}}), vec({0.0, 1.0})).representsa("capsule") &&
              !test::square_h().representsa("capsule"),
          b + ": capsule");
    check(Polytope(Tensor({{1.0, 1.0}})).representsa("ellipsoid") &&
              !test::square_h().representsa("ellipsoid"),
          b + ": ellipsoid");
    check(test::square_h().representsa("polytope") && test::square_h().representsa("convexSet") &&
              test::square_h().representsa("levelSet") &&
              !test::square_h().representsa("probZonotope"),
          b + ": the types that are always or never");
}

/// The tables for a set without constraints (CORA's empty object).
void empty_object(const std::string &b) {
    const Polytope R = Polytope::inf(2);
    check(R.representsa("polytope") && R.representsa("convexSet") && R.representsa("levelSet") &&
              R.representsa("interval"),
          b + ": R^n: always");
    // CORALean HPolytope.representsa_hyperplane_cora_counterexample: CORA calls R^n a hyperplane
    check(!R.representsa("origin") && !R.representsa("point") && !R.representsa("zonoBundle") &&
              !R.representsa("hyperplane"),
          b + ": R^n: never");
}

/// Random boxes, rotated boxes, halfspaces, points and empty sets: each answers for the type it was
/// built as.
void types_of_random_sets(const std::string &b) {
    Rng rng(19);
    bool box = true, rotated = true, halfspace = true, point = true, empty = true;
    for (int trial = 0; trial < 20; ++trial) {
        const double x = rng.uniform(-5.0, 5.0), y = rng.uniform(-5.0, 5.0),
                     w = rng.uniform(0.5, 2.0), h = rng.uniform(0.5, 2.0),
                     s = rng.uniform(0.5, 4.0);
        const Polytope axes(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, s}, {0.0, -s}}),
                            vec({x + w, w - x, s * (y + h), s * (h - y)}));
        box = box && axes.representsa("interval") && !axes.representsa("halfspace") &&
              !axes.representsa("emptySet") && !axes.representsa("fullspace");
        // the same box turned by an angle away from the axes
        const double t = rng.uniform(0.2, 1.3), c = std::cos(t), d = std::sin(t);
        const Polytope turned(Tensor({{c, d}, {-c, -d}, {-d, c}, {d, -c}}), vec({w, w, h, h}));
        rotated = rotated && !turned.representsa("interval") && turned.representsa("zonoBundle");
        // one row, then a positive multiple of it with a looser offset
        const Polytope half(Tensor({{c, d}, {s * c, s * d}}), vec({x, s * x + h}));
        halfspace = halfspace && half.representsa("halfspace") && !half.representsa("interval") &&
                    !half.representsa("conZonotope");
        point =
            point && Polytope(Tensor({{x, y}})).representsa("point") && !axes.representsa("point");
        // a box whose bounds cross
        const Polytope none(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}}), vec({x, -x - w, y}));
        empty = empty && none.representsa("emptySet");
    }
    check(box, b + ": random boxes are intervals");
    check(rotated, b + ": turned boxes are bounded and no intervals");
    check(halfspace, b + ": parallel rows are one halfspace");
    check(point, b + ": one vertex is a point");
    check(empty, b + ": crossing bounds are empty");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_and_extremes(b);
        types_of_random_sets(b);
        shapes(b);
        empty_object(b);
    });
    check(test::raises([] { test::square_h().representsa("zonotope"); }, Error::not_supported),
          "representsa: zonotope is not decided");
    check(test::raises([] { test::square_h().representsa("ball"); }, Error::wrong_value),
          "representsa: an unknown type");
    ChecksScope off(false);
    check(test::square_h().representsa("interval"), "representsa: the same with the checks off");
    return test::finish("polytope representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
