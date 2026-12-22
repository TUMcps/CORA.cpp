// test_polytope_is_intersecting - Polytope::is_intersecting: whether the set meets another
//
// Property: sets that share a sampled point meet; sets separated by a hyperplane do not;
// a halfspace written with several parallel rows decides as its tightest row

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@polytope/isIntersecting_.m
// PROPERTY: contSet/@polytope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Polytopes of the two forms, intervals, zonotopes, constrained zonotopes and bundles.
void aux_sets(const std::string &b) {
    const Polytope sq = test::square_h();
    const Polytope near = sq.plus(vec({0.5, 0.5})), far = sq.plus(vec({3.0, 3.0}));
    check(sq.is_intersecting(near) && !sq.is_intersecting(far), b + ": H and H");
    check(test::square_v().is_intersecting(near) && !test::square_v().is_intersecting(far) &&
              sq.is_intersecting(test::as_vertices(near)) &&
              !sq.is_intersecting(test::as_vertices(far)),
          b + ": V and H");
    check(test::square_v().is_intersecting(test::as_vertices(near)) &&
              !test::square_v().is_intersecting(test::as_vertices(far)),
          b + ": V and V");
    // an interval, a zonotope and a constrained zonotope, each meeting and missing
    check(sq.is_intersecting(Interval(vec({0.5, 0.5}), vec({2.0, 2.0}))) &&
              !sq.is_intersecting(Interval(vec({2.0, 2.0}), vec({3.0, 3.0}))),
          b + ": an interval");
    check(sq.is_intersecting(Zonotope(vec({1.0, 1.0}), Tensor::eye(2) * 0.6)) &&
              !sq.is_intersecting(Zonotope(vec({3.0, 3.0}), Tensor::eye(2) * 0.6)),
          b + ": a zonotope");
    check(sq.is_intersecting(ConZonotope(vec({1.0, 1.0}), Tensor::eye(2) * 0.6)) &&
              !sq.is_intersecting(ConZonotope(vec({3.0, 3.0}), Tensor::eye(2) * 0.6)),
          b + ": a constrained zonotope");
    // a bundle meets if all its zonotopes meet at one point
    const ZonoBundle meets({Zonotope(vec({1.0, 1.0}), Tensor::eye(2) * 0.6),
                            Zonotope(vec({0.8, 1.0}), Tensor::eye(2))});
    const ZonoBundle misses({Zonotope(vec({3.0, 3.0}), Tensor::eye(2) * 0.6),
                             Zonotope(vec({3.2, 3.0}), Tensor::eye(2))});
    check(sq.is_intersecting(meets) && !sq.is_intersecting(misses), b + ": a bundle");
    // points: one flag per point, as contains
    check(sq.is_intersecting(Tensor({{0.5, 0.5}, {0.2, 0.9}})).all() &&
              !sq.is_intersecting(Tensor({{0.5, 0.5}, {1.2, 0.9}})).all(),
          b + ": points");
    const Tensor many({{0.5, 0.5}, {1.2, 0.9}, {0.2, 0.9}});
    check(test::close(sq.is_intersecting(many).tensor(), {1.0, 0.0, 1.0}, 0.0),
          b + ": a flag per point");
}

/// Approximations, halfspaces, R^n, empty sets and one dimension.
void special(const std::string &b) {
    const Polytope sq = test::square_h();
    const Zonotope Z(vec({1.0, 1.0}), Tensor::eye(2) * 0.6),
        Zfar(vec({3.0, 3.0}), Tensor::eye(2) * 0.6);
    check(sq.is_intersecting(Z, "approx") && !sq.is_intersecting(Zfar, "approx"), b + ": approx");
    // a halfspace x <= 1 is met by a set that reaches into it
    const Polytope halfspace(Tensor({{1.0, 0.0}}), vec({1.0}));
    check(halfspace.is_intersecting(Z) &&
              !halfspace.is_intersecting(Zonotope(vec({3.0, 0.0}), Tensor::eye(2) * 0.5)) &&
              halfspace.is_intersecting(halfspace) && halfspace.is_intersecting(sq),
          b + ": a halfspace");
    check(Polytope(Tensor({{1.0, 0.0}}), vec({1.0}))
                  .is_intersecting(Polytope(Tensor({{-1.0, 0.0}}), vec({-2.0}))) == false,
          b + ": two halfspaces that face away");
    // R^n meets every set that is not empty; in 1D the intervals decide
    check(Polytope::inf(2).is_intersecting(sq) &&
              !Polytope::inf(2).is_intersecting(Polytope::empty(2)) &&
              !sq.is_intersecting(Polytope::empty(2)),
          b + ": R^n and the empty set");
    check(Polytope(Tensor({{-1.0}, {1.0}}), vec({0.0, 1.0}))
                  .is_intersecting(Polytope(Tensor({{-1.0}, {1.0}}), vec({-2.0, 3.0}))) == false,
          b + ": 1D");
}

/// The table holds the pairs of a polytope with a zonotope, a constrained zonotope and a bundle,
/// in both orders of the operands, and agrees with the members (exact by a linear program).
void table(const std::string &b) {
    const Polytope sq = test::square_h();
    const Zonotope Z(vec({1.0, 1.0}), Tensor::eye(2) * 0.6),
        Zfar(vec({3.0, 3.0}), Tensor::eye(2) * 0.6);
    check(is_intersecting(sq, Z) && is_intersecting(Z, sq) && !is_intersecting(sq, Zfar) &&
              !is_intersecting(Zfar, sq),
          b + ": a zonotope");
    check(is_intersecting(sq, ConZonotope(Z)) && !is_intersecting(ConZonotope(Zfar), sq),
          b + ": a constrained zonotope");
    check(is_intersecting(sq, ZonoBundle({Z, Z})) && !is_intersecting(sq, ZonoBundle({Zfar, Zfar})),
          b + ": a bundle");
}

/// A thin zonotope with a generator of size 1e-19, as the NAV benchmark reaches them, is apart from
/// the box [1, 2]^2: the factors' box must pay their residuals, no repair can (verdicts were lost).
void thin(const std::string &b) {
    const Polytope box(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                       vec({2.0, -1.0, 2.0, -1.0}));
    const Zonotope Z(vec({3.0, 0.0}), Tensor({{0.001, 0.0}, {0.0, 1e-19}}));
    check(!box.is_intersecting(Z) && !box.is_intersecting(ConZonotope(Z)) &&
              !box.is_intersecting(ZonoBundle({Z, Z})),
          b + ": a thin zonotope beside the box");
}

/// Rows that are parallel, exactly or nearly, are not one halfspace: the offset of one row says
/// nothing along the normal of another (a wrong "apart" was a proof of safety).
void parallel_rows(const std::string &b) {
    // x1 <= 2 and x1 <= 5, written with normals of different lengths, in both orders of the rows
    for (const Polytope &P : {Polytope(Tensor({{10.0, 0.0}, {1.0, 0.0}}), vec({20.0, 5.0})),
                              Polytope(Tensor({{1.0, 0.0}, {10.0, 0.0}}), vec({5.0, 20.0}))}) {
        const Zonotope in(vec({1.25, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.1}})),
            out(vec({3.0, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.1}}));
        check(P.is_intersecting(in) && P.is_intersecting(in, "approx") &&
                  P.is_intersecting(in.interval()) && P.is_intersecting(in.polytope()) &&
                  P.is_intersecting(ConZonotope(in)) && P.is_intersecting(ZonoBundle({in, in})),
              b + ": parallel rows, a set inside");
        check(!P.is_intersecting(out) && !P.is_intersecting(out, "approx") &&
                  !P.is_intersecting(out.interval()) && !P.is_intersecting(out.polytope()) &&
                  !P.is_intersecting(ConZonotope(out)) &&
                  !P.is_intersecting(ZonoBundle({out, out})),
              b + ": parallel rows, a set beyond the nearer one");
    }
    // x1 <= 0 and x1 + 2e-7 x2 <= -1, an angle of 2e-7: a set far down the second row
    const Polytope near(Tensor({{1.0, 0.0}, {1.0, 2e-7}}), vec({0.0, -1.0}));
    const Zonotope far_down(vec({-0.5, -1e7}), Tensor({{0.1, 0.0}}));
    check(near.contains(far_down) && near.is_intersecting(far_down) &&
              near.is_intersecting(far_down, "approx") && near.is_intersecting(far_down.interval()),
          b + ": nearly parallel rows, a set inside");
}

/// The halfspace x1 <= 1 given by 2 to 4 rows of random lengths decides as the single row does.
void parallel_rows_property(const std::string &b) {
    Rng rng(11);
    bool same = true;
    for (int trial = 0; trial < 40; ++trial) {
        const std::vector<double> u = rng.uniform(5, 0.0, 1.0);
        const int rows = 2 + trial % 3;
        const int tight = trial % rows;
        std::vector<double> A, offsets;
        for (int i = 0; i < rows; ++i) {
            // a normal of length 0.1 to 10.1; the row `tight` has the bound 1, the others above
            const double length = 0.1 + 10.0 * u[std::size_t(i)];
            A.insert(A.end(), {length, 0.0});
            offsets.push_back(length * (i == tight ? 1.0 : 1.5 + u[std::size_t(i)]));
        }
        const Polytope P(Tensor::from_data(A, {rows, 2}), Tensor::from_data(offsets, {rows}));
        // the lowest value of x1 from 0 to 2, not within 1e-3 of the bound
        const double lowest = 2.0 * u[4];
        if (std::abs(lowest - 1.0) < 1e-3) {
            continue;
        }
        const Zonotope Z(vec({lowest + 0.2, 0.0}), Tensor({{0.2, 0.0}, {0.0, 1.0}}));
        same = same && P.is_intersecting(Z) == (lowest <= 1.0) &&
               P.is_intersecting(Z, "approx") == (lowest <= 1.0) &&
               P.is_intersecting(Z.polytope()) == (lowest <= 1.0);
    }
    check(same, b + ": several parallel rows decide as the tightest one");
}

/// Sets that share a sample meet; the translate by a large vector does not.
void properties(const std::string &b) {
    Rng rng(4);
    bool meet = true, apart = true;
    for (int n = 2; n <= 3; ++n) {
        const Polytope P = test::random_polytope(rng, n, n + 2);
        // one sample, a row (1, n): the center of a zonotope and the vertex of a polytope
        const Tensor x = test::sample_points(P, rng, 1);
        meet = meet && P.is_intersecting(Zonotope(x.squeeze(-2), Tensor::eye(n) * 0.1)) &&
               P.is_intersecting(Polytope(x));
        apart = apart && !P.is_intersecting(Zonotope(x.squeeze(-2) + 100.0, Tensor::eye(n) * 0.1));
    }
    check(meet && apart, b + ": a shared sample meets; a far set does not");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        aux_sets(b);
        special(b);
        table(b);
        thin(b);
        parallel_rows(b);
        parallel_rows_property(b);
        properties(b);
    });
    // a set of another dimension and an unknown type are refused
    check(test::raises([] { test::square_h().is_intersecting(Polytope::inf(3)); },
                       Error::dimension_mismatch),
          "is_intersecting: dimensions");
    check(test::raises(
              [] {
                  test::square_h().is_intersecting(Zonotope(vec({0.0, 0.0}), Tensor::eye(2)),
                                                   "inner");
              },
              Error::wrong_value),
          "is_intersecting: the type");
    // approx of a constrained zonotope, an interval with matrix bounds, other dimensions
    const Zonotope Z(vec({0.0, 0.0}), Tensor::eye(2));
    check(test::raises([&] { test::square_h().is_intersecting(ConZonotope(Z), "approx"); },
                       Error::not_supported),
          "is_intersecting: approx of a constrained zonotope");
    // an interval whose bounds are matrices is no interval
    check(test::raises(
              [] {
                  test::square_h().is_intersecting(
                      Interval::matrix(Tensor::zeros({2, 2}), Tensor::ones({2, 2})));
              },
              Error::dimension_mismatch),
          "is_intersecting: an interval with matrix bounds");
    check(test::raises(
              [] {
                  test::square_h().is_intersecting(Zonotope(vec({0.0, 0.0, 0.0}), Tensor::eye(3)));
              },
              Error::dimension_mismatch),
          "is_intersecting: a zonotope of another dimension");
    // points of the wrong dimension, and an unknown method for points
    check(test::raises([] { test::square_h().is_intersecting(Tensor({{0.5, 0.5, 0.5}})); },
                       Error::dimension_mismatch),
          "is_intersecting: points of another dimension");
    check(test::raises([] { test::square_h().is_intersecting(Tensor({{0.5, 0.5}}), "inner"); },
                       Error::wrong_value),
          "is_intersecting: the method of points");
    ChecksScope off(false);
    check(test::square_h().is_intersecting(test::square_h()),
          "is_intersecting: the same with the checks off");
    return test::finish("polytope is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
