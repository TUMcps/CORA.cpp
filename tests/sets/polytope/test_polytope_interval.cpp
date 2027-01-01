// test_polytope_interval - Polytope::interval: the tightest interval enclosure of the set
//
// Property: the interval enclosure of vertices is their coordinate-wise extremes; of halfspaces it
//           is the 2n linear programs, whose bounds are met by points of the set
// Regression: P = {3x <= 1, -x <= 0, 0 <= y <= 1} holds (1/3, 0); the solver's optimum of x is
//           1/3 - 2^-54/3, below it, and the proved bound (linprog) is not

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/interval.m
// PROPERTY: contSet/@polytope/interval.m
// CORA: contSet/@polytope/private/priv_box_H.m
// PROPERTY: contSet/@polytope/private/priv_box_H.m
// CORA: contSet/@polytope/private/priv_box_V.m
// PROPERTY: contSet/@polytope/private/priv_box_V.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "global/exact_rational.h"
#include "polytope_testing.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Vertices: the extremes; a batch works; the empty set is the empty interval.
void vertices(const std::string &b) {
    const Interval I =
        Polytope(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}})).interval();
    check(close(I.inf(), {0, 0}, 0) && close(I.sup(), {1, 1}, 0), b + ": the square");
    check(Polytope::empty(2).interval().is_empty(), b + ": the empty set");
    const Interval batch = Polytope(Tensor::ones({3, 4, 2})).interval();
    check(batch.inf().shape() == Shape{3, 2}, b + ": a batch of three");
}

/// Halfspaces: the linear programs; unbounded sides are infinite; an infeasible set is empty.
void halfspaces(const std::string &b) {
    const Polytope tri(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}), vec({0.0, 0.0, 2.0}));
    const Interval I = tri.interval();
    check(close(I.inf(), {0, 0}, 1e-9) && close(I.sup(), {2, 2}, 1e-9), b + ": a triangle");
    const double inf = std::numeric_limits<double>::infinity();
    const Interval half = Polytope(Tensor({{1.0, 0.0}}), vec({1.0})).interval();
    check(half.inf().data()[0] == -inf && half.sup().data()[0] == 1.0 &&
              half.sup().data()[1] == inf,
          b + ": a halfspace: unbounded sides");
    const Polytope none(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({0.0, -1.0}));
    check(none.interval().is_empty(), b + ": infeasible: the empty interval");
    check(Polytope::inf(2).interval().sup().min().item() == inf, b + ": R^2");
    const Polytope eq(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                      vec({2.0, 2.0, 2.0, 2.0}), Tensor({{1.0, 1.0}}), vec({1.0}));
    check(close(eq.interval().inf(), {-1, -1}, 1e-9) && close(eq.interval().sup(), {2, 2}, 1e-9),
          b + ": with an equality");
}

/// The largest x of P = {3x <= 1, -x <= 0, 0 <= y <= 1} is 1/3, which no double is: the interval
/// and the support function reach 1/3 or beyond, so the point (1/3, 0) of P is in its interval.
void third(const std::string &b) {
    // the proved bound: the check on, off the lean backend too
    const LinProgCheckScope on("on");
    const Polytope P(Tensor({{3.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                     vec({1.0, 0.0, 1.0, 0.0}));
    const ExactRational third(ExactInt(1), ExactInt(3));
    const double sup = P.interval().sup().data()[0];
    check(third <= ExactRational::from_double(sup), b + ": the interval holds x = 1/3");
    const double h = P.support_function(vec({1.0, 0.0})).item();
    check(third <= ExactRational::from_double(h), b + ": the support function reaches 1/3");
    check(sup - 1.0 / 3.0 <= 1e-15, b + ": and stays tight");
}

/// A checks-off call on a valid set.
void refusals() {
    const Polytope P(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    ChecksScope off(false);
    check(close(P.interval().sup(), {1, 1}, 0), "interval: the same with the checks off");
    check(test::raises([&] { Polytope(Tensor::ones({2, 1, 2}), Tensor::ones({2, 1})).interval(); },
                       Error::not_supported),
          "interval: a batch of halfspace polytopes");
}

/// A halfspace polytope built from random vertices has the interval enclosure of those vertices;
/// the samples of a random halfspace polytope lie in its interval.
void properties(const std::string &b) {
    Rng rng(4);
    for (const int n : {2, 3, 4}) {
        const Tensor points = test::sphere_points(rng, n, n + 4);
        const Interval box = Polytope(points).interval();
        check(close(box.inf(), points.min(-2), 0) && close(box.sup(), points.max(-2), 0),
              b + ": vertices: the extremes, " + std::to_string(n) + "D");
        const Polytope::Constraints C = Polytope(points).constraints();
        const Interval from_rows = Polytope(C.A, C.b).interval();
        check(close(from_rows.inf(), box.inf(), 1e-7) && close(from_rows.sup(), box.sup(), 1e-7),
              b + ": the programs of the rows give the interval enclosure of the vertices, " +
                  std::to_string(n) + "D");
        const Polytope Q = test::random_polytope(rng, n, 2 * n);
        const Interval hull = Q.interval();
        const Tensor samples = test::sample_points(Q, rng, 30);
        // samples lie in the interval
        check((samples - hull.inf()).min().item() >= -1e-9 &&
                  (hull.sup() - samples).min().item() >= -1e-9,
              b + ": samples lie in the interval, " + std::to_string(n) + "D");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        properties(b);
        vertices(b);
        halfspaces(b);
        third(b);
    });
    refusals();
    return test::finish("polytope interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
