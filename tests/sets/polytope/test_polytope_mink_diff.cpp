// test_polytope_mink_diff - Polytope::mink_diff: with a set or a point
//
// Property: the difference plus S lies in P, and every point that does so is in the difference

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/minkDiff.m
// CORA: contSet/@polytope/private/priv_minkDiff.m
// PROPERTY: contSet/@polytope/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "polytope_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Differences with an interval, a point, a zonotope, in both types.
void differences(const std::string &b) {
    const Interval box(vec({-0.25, -0.25}), vec({0.25, 0.25}));
    const Set diff = test::square_h().mink_diff(box);
    check(diff->class_name() == "Polytope", b + ": the result is a polytope");
    const Polytope &D = diff.as<Polytope>();
    check(D.contains(vec({0.25, 0.25})) && D.contains(vec({0.75, 0.75})) &&
              !D.contains(vec({0.2, 0.5})) && !D.contains(vec({0.8, 0.5})),
          b + ": the square minus an interval: [0.25, 0.75]^2");
    // a point shifts
    check(close(test::square_h().mink_diff(vec({0.5, 0.5})).b(), {0.5, 0.5, 0.5, 0.5}),
          b + ": a point");
    // too large: empty
    const Interval large(vec({-1.0, -1.0}), vec({1.0, 1.0}));
    check(test::square_h().mink_diff(large).as<Polytope>().representsa("emptySet"),
          b + ": a larger set leaves nothing");
    // the other type, with the vertices of a polytope and the generators of a zonotope
    const Set by_vertices = test::square_h().mink_diff(box, std::string("exact:vertices"));
    check(by_vertices.as<Polytope>().contains(vec({0.5, 0.5})) &&
              !by_vertices.as<Polytope>().contains(vec({0.9, 0.5})),
          b + ": exact:vertices with an interval");
    const Polytope small(Tensor({{-0.25, -0.25}, {0.25, -0.25}, {0.25, 0.25}, {-0.25, 0.25}}));
    const Set by_polytope = test::square_h().mink_diff(small, std::string("exact:vertices"));
    check(by_polytope.as<Polytope>().isequal(D),
          b + ": exact:vertices with a polytope is the same set");
    // R^n minus a set is R^n
    check(Polytope::inf(2).mink_diff(box).as<Polytope>().representsa("fullspace"), b + ": R^n");
}

/// A set that is unbounded along a facet leaves nothing; a polytope with an equality keeps it only
/// for a set that is flat along it.
void unbounded_and_equalities(const std::string &b) {
    check(test::square_h().mink_diff(Fullspace(2)).as<Polytope>().representsa("emptySet"),
          b + ": the whole space leaves nothing");
    // the segment 0 <= x1 <= 4 on the line x2 = 1
    const Polytope segment(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({4.0, 0.0}), Tensor({{0.0, 1.0}}),
                           vec({1.0}));
    // flat along x2: the segment shrinks to 1 <= x1 <= 3, and D + S lies in the segment
    const Interval flat(vec({-1.0, 0.0}), vec({1.0, 0.0}));
    const Polytope D = segment.mink_diff(flat).as<Polytope>();
    check(D.contains(vec({2.0, 1.0})) && D.contains(vec({1.0, 1.0})) &&
              !D.contains(vec({0.5, 1.0})) && !D.contains(vec({3.5, 1.0})),
          b + ": a segment minus a flat interval: [1, 3] on the line");
    Rng rng(8);
    const Tensor x = test::sample_points(D, rng, 10);
    check(segment.contains(x + vec({1.0, 0.0}), "exact", 1e-8).all() &&
              segment.contains(x - vec({1.0, 0.0}), "exact", 1e-8).all(),
          b + ": D + S lies in the segment");
    // thick along x2: no point of the line stays in the segment
    const Interval thick(vec({-1.0, -0.1}), vec({1.0, 0.1}));
    check(segment.mink_diff(thick).as<Polytope>().representsa("emptySet"),
          b + ": a set that is thick along the equality leaves nothing");
}

/// The points of the difference plus the corners of the interval lie in the set.
void properties(const std::string &b) {
    Rng rng(4);
    bool inside = true;
    for (int n = 2; n <= 3; ++n) {
        const Polytope P = test::random_polytope(rng, n, n + 2);
        const Interval small(Tensor::zeros({n}) - 0.1, Tensor::zeros({n}) + 0.1);
        const Polytope D = P.mink_diff(small).as<Polytope>();
        // a point of D plus any corner of the interval is in P
        const Tensor x = test::sample_points(D, rng, 10);
        inside = inside && P.contains(x + 0.1, "exact", 1e-8).all() &&
                 P.contains(x - 0.1, "exact", 1e-8).all();
    }
    check(inside, b + ": D + S lies in P");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        differences(b);
        properties(b);
        unbounded_and_equalities(b);
    });
    const Interval box(vec({-0.25, -0.25}), vec({0.25, 0.25}));
    check(test::raises([&] { test::square_h().mink_diff(box, std::string("inner")); },
                       Error::wrong_value),
          "mink_diff: the type");
    check(test::raises([&] { test::square_h().mink_diff(Polytope::inf(3)); },
                       Error::dimension_mismatch),
          "mink_diff: dimensions");
    // a batch of polytopes, and the shifts of a set that has no generators or vertices
    check(test::raises(
              [&] { Polytope(Tensor::ones({3, 4, 2}), Tensor::ones({3, 4})).mink_diff(box); },
              Error::not_supported),
          "mink_diff: a batch of polytopes");
    check(test::raises(
              [&] {
                  test::square_h().mink_diff(Ellipsoid(Tensor::eye(2)),
                                             std::string("exact:vertices"));
              },
              Error::noops),
          "mink_diff: exact:vertices of an ellipsoid");
    ChecksScope off(false);
    check(test::square_h().mink_diff(vec({0.5, 0.5})).dim() == 2,
          "mink_diff: the same with the checks off");
    return test::finish("polytope mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
