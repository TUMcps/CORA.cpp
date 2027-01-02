// test_con_zonotope_contains - ConZonotope::contains: points, zonotopes and intervals in the set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Matthias Althoff, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@conZonotope/contains_.m
// PROPERTY: contSet/@conZonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the segment x = xi, xi1 + xi2 = 1 holds its points and nothing else.
void contains_known(const std::string &b) {
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({1.0}));
    check(segment.contains(vec({0.5, 0.5})) && segment.contains(vec({0.0, 1.0})),
          b + ": points of the segment");
    check(!segment.contains(vec({0.5, 0.6})) && !segment.contains(vec({1.5, -0.5})),
          b + ": a point off the line, a point on the line beyond the unit box");
    check(segment.contains(Tensor({{0.5, 0.5}, {1.0, 0.0}})).all(), b + ": several points: all in");
    check(!segment.contains(Tensor({{0.5, 0.5}, {1.0, 1.0}})).all(),
          b + ": several points: one out");
    check(test::close(segment.contains(Tensor({{0.5, 0.5}, {1.0, 1.0}, {1.0, 0.0}})).tensor(),
                      {1.0, 0.0, 1.0}),
          b + ": several points: a flag each");
    // a tolerance, then zonotopes and intervals in the segment
    check(segment.contains(vec({0.5, 0.5 + 1e-9}), "exact", 1e-6),
          b + ": a tolerance admits a point off the line");
    check(segment.contains(Zonotope(vec({0.5, 0.5}), Tensor({{0.25, -0.25}}))),
          b + ": a zonotope on it");
    check(!segment.contains(Zonotope(vec({0.5, 0.5}), Tensor({{0.25, 0.25}}))),
          b + ": a zonotope across it");
    check(segment.contains(Interval(vec({0.5, 0.5}), vec({0.5, 0.5}))), b + ": a point interval");
    check(!segment.contains(Interval(vec({0.0, 0.0}), vec({1.0, 1.0}))),
          b + ": an interval is not in a segment");
    // the box [-1, 1]^2 as a constrained zonotope with a trivial constraint
    const ConZonotope square(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.0, 0.0}}),
                             Tensor({{0.0, 0.0, 1.0}}), vec({0.0}));
    check(square.contains(Interval(vec({-0.5, -0.5}), vec({0.5, 1.0}))),
          b + ": an interval in a square");
    check(!square.contains(Interval(vec({-0.5, -0.5}), vec({0.5, 1.5}))),
          b + ": an interval sticking out");
    check(square.contains(Zonotope(vec({0.0, 0.0}), Tensor({{0.5, 0.5}, {0.5, -0.5}}))),
          b + ": a zonotope in a square");
    check(square.contains(vec({1.0 + 1e-9, 0.0}), "exact", 1e-6), b + ": a tolerance admits it");
    check(!square.contains(vec({1.001, 0.0})), b + ": and the default tolerance does not");
    // a tolerance counts once: {x = beta, beta1 = beta2} is flat, and its row stays exact
    const ConZonotope diagonal(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                               Tensor({{1.0, -1.0}}), vec({0.0}));
    check(diagonal.contains(vec({0.08, -0.08}), "exact", 0.1) &&
              diagonal.contains(vec({1.08, 1.08}), "exact", 0.1),
          b + ": a flat set holds the points within tol");
    check(!diagonal.contains(vec({0.12, -0.12}), "exact", 0.1) &&
              !diagonal.contains(vec({1.12, 1.12}), "exact", 0.1),
          b + ": and no point farther out");
    // a set that is a point: the points within tol
    const ConZonotope point(vec({2.0, 3.0}), Tensor({{0.0, 0.0}}));
    check(point.contains(vec({2.0, 3.0 + 1e-10}), "exact", 1e-8) &&
              !point.contains(vec({2.0, 3.1})),
          b + ": a point holds the points within tol");
    // nothing is in the empty set but no point
    const ConZonotope none = ConZonotope::empty(2);
    check(!none.contains(vec({0.0, 0.0})) && none.contains(Tensor::zeros({0, 2})).all(),
          b + ": empty");
    const Set via_set(segment);
    check(contains(via_set, Set(Interval(vec({0.5, 0.5}), vec({0.5, 0.5})))),
          b + ": through the registry");
}

/// Stated property: the sampled points of a set are in it; the points of a bigger set mostly are
/// not.
void contains_property(const std::string &b) {
    cora::Rng rng(32);
    for (int k = 0; k < 4; ++k) {
        const ConZonotope A = test::random_con_zonotope(rng, 3, 5, 2);
        check(A.contains(test::sample_points(A, rng, 40).matrix_transpose(), "exact", 1e-7).all(),
              b + ": the sampled points");
        check(!A.contains(A.interval().sup() + Tensor::ones({3})), b + ": beyond the interval");
        // a small interval around the center, and its corners, are in a full-dimensional set
        const Tensor c = A.center();
        check(A.contains(Interval(c - 1e-6, c + 1e-6)), b + ": a tiny interval around the center");
    }
}

/// "exact:polymax", the other classes, and "sampling": never a wrong no.
void contains_other_methods_and_classes(const std::string &b) {
    // the square [-2, 2]^2 as a constrained zonotope, and the square [-3, 3]^2
    const ConZonotope small(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 2.0}}));
    const ConZonotope large(vec({0.0, 0.0}), Tensor({{3.0, 0.0}, {0.0, 3.0}}));
    check(small.contains(vec({1.5, -2.0}), "exact:polymax") &&
              !small.contains(vec({2.5, 0.0}), "exact:polymax"),
          b + ": polymax for points");
    const Zonotope z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
    check(large.contains(z, "exact:polymax") && large.contains(z, "approx:st") &&
              !ConZonotope(z).contains(large, "exact:polymax"),
          b + ": polymax and approx:st for sets");
    // an ellipsoid and a capsule by the halfspaces, a polytope and a bundle by their vertices
    const Ellipsoid ball(vec({0.0, 0.0}), Tensor::eye(2) * 3.9);
    check(small.contains(ball) && !small.contains(Ellipsoid(vec({0.0, 0.0}), Tensor::eye(2) * 4.1)),
          b + ": an ellipsoid");
    check(small.contains(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5)) &&
              !small.contains(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 1.5)),
          b + ": a capsule");
    check(small.contains(ball, "approx"), b + ": an ellipsoid by its box");
    const Polytope box(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                       vec({1.0, 1.0, 1.0, 1.0}));
    check(small.contains(box) && small.contains(box, "approx") &&
              small.contains(ZonoBundle(std::vector<Zonotope>{z}), "exact"),
          b + ": a polytope and a zonotope bundle");
    check(small.contains(EmptySet(2)) && !small.contains(Fullspace(2)), b + ": empty and R^n");
    check(test::raises([&] { small.contains(ball, "exact:venum"); }, Error::no_specific_alg),
          b + ": no vertices of an ellipsoid");
    // sampling: a set that is inside is never refuted, one that sticks out is found
    for (const char *method : {"sampling", "sampling:primal", "sampling:dual"}) {
        check(large.contains(small, method), b + ": " + method + " holds what is inside");
        check(!small.contains(large, method), b + ": " + method + " finds what sticks out");
        cora::Rng rng(7);
        check(large.contains(small, method, rng, 20) && !small.contains(large, method, rng, 20),
              b + ": " + method + " with given numbers");
    }
    check(
        test::raises([&] { large.contains(Zonotope(vec({0.0, 0.0}), Tensor::eye(2)), "sampling"); },
                     Error::no_specific_alg),
        b + ": sampling takes a constrained zonotope");
}

/// A batch, a wrong shape, an unknown or unported method are refused; the same valid call with the
/// checks off.
void checks_and_their_switch() {
    const ConZonotope A(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { A.contains(Tensor({{1.0, 2.0}, {1.0, 2.0}})); },
                       Error::dimension_mismatch),
          "contains: the points are (N, n)");
    check(test::raises([&] { A.contains(Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}))); },
                       Error::dimension_mismatch),
          "contains: another dimension");
    check(test::raises([&] { A.contains(vec({0.0}), "nothing"); }, Error::no_specific_alg),
          "contains: an unknown method");
    for (const char *method : {"approx:st", "sampling", "sampling:dual"}) {
        check(test::raises([&] { A.contains(vec({0.0}), method); }, Error::no_specific_alg),
              std::string("contains: ") + method + " does not take points");
    }
    check(test::raises([&] { A.contains(vec({0.0}), "exact", -1.0); }, Error::wrong_value),
          "contains: tol < 0");
    check(test::raises(
              [&] {
                  // a batch of sets is not supported
                  ConZonotope(Tensor::zeros({2, 1}), Tensor::ones({2, 1, 1}).matrix_transpose())
                      .contains(vec({0.0}));
              },
              Error::not_supported),
          "contains: a batch");
    check(test::raises([&] { A.contains(Zonotope(vec({0.0}), Tensor::ones({13, 1}))); },
                       Error::not_supported),
          "contains: too many corners");
    check(A.contains(vec({0.5})), "contains: the same call with the checks on");
    ChecksScope off(false);
    check(A.contains(vec({0.5})), "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        contains_known(b);
        contains_property(b);
        contains_other_methods_and_classes(b);
    });
    checks_and_their_switch();
    return test::finish("con_zonotope contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
