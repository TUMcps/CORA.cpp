// test_polytope_less_equal - Polytope::less_equal: whether a polytope is contained in a set
//
// Property: P <= S exactly if every vertex of P is in S

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev
// CORA: contSet/@polytope/le.m
// PROPERTY: contSet/@polytope/le.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Containment in polytopes, intervals, zonotopes and the special sets.
void containments(const std::string &b) {
    const Polytope big(Interval(vec({-1.0, -1.0}), vec({2.0, 2.0})));
    check(test::square_h().less_equal(big) && !big.less_equal(test::square_h()),
          b + ": a polytope");
    check(test::square_v().less_equal(Interval(vec({-1.0, -1.0}), vec({2.0, 2.0}))) &&
              !test::square_v().less_equal(Interval(vec({0.5, 0.0}), vec({2.0, 2.0}))),
          b + ": an interval");
    check(test::square_h().less_equal(Zonotope(vec({0.5, 0.5}), Tensor::eye(2))) &&
              !test::square_h().less_equal(Zonotope(vec({0.5, 0.5}), Tensor::eye(2) * 0.2)),
          b + ": a zonotope");
    // a constrained zonotope and a bundle give the answers of the zonotopes they are made of
    const Zonotope big_z(vec({0.5, 0.5}), Tensor::eye(2)),
        small_z(vec({0.5, 0.5}), Tensor::eye(2) * 0.2);
    check(test::square_h().less_equal(ConZonotope(big_z)) &&
              !test::square_h().less_equal(ConZonotope(small_z)),
          b + ": a constrained zonotope");
    check(test::square_h().less_equal(
              ZonoBundle({big_z, Zonotope(vec({0.5, 0.5}), Tensor::eye(2) * 2.0)})) &&
              !test::square_h().less_equal(ZonoBundle({big_z, small_z})),
          b + ": a bundle holds it if both zonotopes do");
    // no containment in an ellipsoid yet
    check(test::raises(
              [] {
                  (void)test::square_h().less_equal(
                      Ellipsoid(vec({0.5, 0.5}), Tensor::eye(2) * 4.0));
              },
              Error::not_supported),
          b + ": an ellipsoid");
    // the whole space holds all, the empty set only itself; an unbounded set is in no bounded set
    check(test::square_h().less_equal(Fullspace(2)) &&
              Polytope::empty(2).less_equal(test::square_h()) &&
              !test::square_h().less_equal(EmptySet(2)) &&
              Polytope::empty(2).less_equal(EmptySet(2)),
          b + ": R^n and the empty set");
    check(!Polytope(Tensor({{1.0, 0.0}}), vec({1.0}))
               .less_equal(Interval(vec({-9.0, -9.0}), vec({9.0, 9.0}))),
          b + ": an unbounded set");
}

/// P <= S exactly if the vertices of P are in S.
void properties(const std::string &b) {
    Rng rng(4);
    bool same = true;
    for (int k = 0; k < 6; ++k) {
        const Polytope P1(test::sphere_points(rng, 2, 5)), P2 = test::random_polytope(rng, 2, 3);
        bool vertices = true;
        for (int64_t c = 0; c < P1.V().size(-2); ++c) {
            vertices = vertices && P2.contains(P1.V().slice(-2, c, c + 1), "exact", 1e-9);
        }
        same = same && P1.less_equal(P2, 1e-9) == vertices;
    }
    check(same, b + ": P <= S exactly if the vertices of P are in S");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        containments(b);
        properties(b);
    });
    check(test::raises([] { test::square_h().less_equal(Polytope::inf(3)); },
                       Error::dimension_mismatch),
          "less_equal: dimensions");
    check(test::raises([] { test::square_h().less_equal(test::square_h(), -1.0); },
                       Error::wrong_value),
          "less_equal: tol >= 0");
    ChecksScope off(false);
    check(test::square_h().less_equal(test::square_h()),
          "less_equal: the same with the checks off");
    return test::finish("polytope less_equal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
