// test_polytope_center - Polytope::center: the Chebyshev center or the mean of the vertices
//
// Property: the Chebyshev center is the center of the largest ball (its distance to every facet
//           is the radius); 'avg' is the mean of the extreme vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/center.m
// PROPERTY: contSet/@polytope/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Both methods on the unit square and on a triangle.
void the_methods(const std::string &b) {
    const Polytope sq(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    check(close(sq.center("avg"), {0.5, 0.5}), b + ": avg: the square");
    check(close(sq.center("chebyshev"), {0.5, 0.5}), b + ": chebyshev: the square");
    check(close(sq.center(), {0.5, 0.5}), b + ": the default is chebyshev");
    // the mean counts the extreme vertices only; the middle of an edge is none
    const Polytope with_middle(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {0.5, 0.0}}));
    check(close(with_middle.center("avg"), {1.0 / 3.0, 1.0 / 3.0}),
          b + ": avg ignores inner points");
    const Polytope tri(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}), vec({0.0, 0.0, 2.0}));
    const double r = 2.0 / (2.0 + std::sqrt(2.0));
    check(close(tri.center("chebyshev"), {r, r}, 1e-8),
          b + ": chebyshev: the incircle of a triangle");
    check(close(tri.center("avg"), {2.0 / 3.0, 2.0 / 3.0}, 1e-9), b + ": avg of the halfspace set");
}

/// The special sets.
void special(const std::string &b) {
    check(close(Polytope::inf(2).center(), {0, 0}, 0), b + ": R^n: the origin");
    // the empty set has no center: NaN, as the empty interval's
    check(Polytope::empty(2).center().shape() == Shape{2} &&
              std::isnan(Polytope::empty(2).center().data()[0]),
          b + ": the empty set: no center");
    check(std::isnan(Polytope::empty(2).center("avg").data()[1]), b + ": avg: no center");
    check(close(Polytope(Tensor({{1.0, 2.0}})).center(), {1, 2}), b + ": a point");
    check(close(Polytope(Tensor({{1.0}, {3.0}})).center(), {2}), b + ": 1D");
    const Polytope eq(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                      vec({1.0, 2.0}));
    check(close(eq.center(), {1, 2}), b + ": only equalities: the point");
    const Polytope ineq(Tensor({{1.0, 1.0}, {-1.0, -1.0}}), vec({1.0, 1.0}), Tensor({{1.0, -1.0}}),
                        vec({0.0}));
    check(close(ineq.center(), {0, 0}, 1e-8), b + ": a segment given by rows");
    const Polytope conflict(Tensor::zeros({0, 1}), Tensor::zeros({0}), Tensor({{1.0}, {1.0}}),
                            vec({0.0, 1.0}));
    check(std::isnan(conflict.center().item()), b + ": contradicting equalities: empty");
    const Polytope consistent(Tensor::zeros({0, 2}), Tensor::zeros({0}),
                              Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}), vec({1.0, 2.0, 3.0}));
    check(close(consistent.center(), {1, 2}), b + ": more equalities than dimensions, consistent");
}

/// The method is checked; unbounded sets have no Chebyshev ball; checks off.
void refusals() {
    const Polytope P(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    check(test::raises([&] { P.center("mean"); }, Error::wrong_value), "center: an unknown method");
    ChecksScope off(false);
    check(close(P.center("avg"), {0.5, 0.5}), "center: the same with the checks off");
    check(test::raises([&] { Polytope(Tensor::ones({2, 1, 2}), Tensor::ones({2, 1})).center(); },
                       Error::not_supported),
          "center: a batch of halfspace polytopes");
}

/// The Chebyshev center is inside and has the largest distance to the facets among the samples;
/// the mean of the vertices is the mean of the extreme ones.
void properties(const std::string &b) {
    Rng rng(4);
    for (const int n : {2, 3}) {
        const Polytope Q = test::random_polytope(rng, n, 2 * n);
        const Tensor c = Q.center("chebyshev");
        check(Q.contains(c), b + ": the center is inside, " + std::to_string(n) + "D");
        // the ball about the center against the balls about the samples
        const Tensor norms = Q.A().square().sum(-1, true).sqrt();
        const double radius =
            (Q.b().expand_dims(-1) - Q.A().matmul(c.expand_dims(-1))).divide(norms).min().item();
        const Tensor samples = test::sample_points(Q, rng, 40);
        const double sampled = (Q.b().expand_dims(-1) - Q.A().matmul(samples.matrix_transpose()))
                                   .divide(norms)
                                   .min(0)
                                   .max()
                                   .item();
        check(radius >= sampled - 1e-9,
              b + ": no sample has a larger ball, " + std::to_string(n) + "D");
        const Tensor points = test::sphere_points(rng, n, n + 3);
        check(close(Polytope(points).center("avg"), points.mean(-2), 1e-12),
              b + ": avg: the mean of the vertices, " + std::to_string(n) + "D");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        properties(b);
        the_methods(b);
        special(b);
    });
    refusals();
    return test::finish("polytope center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
