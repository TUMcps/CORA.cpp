// test_lean_polytope_hull - the proved hulls of points against CORALean, bit for bit
//
// While the programs are checked, priv_hull_weights is CORALean's hullWeights, priv_in_hull its
// inHullCertified and priv_extreme_points its extremePointsCertified: the same verdicts and the
// same indices, on clouds with interior points, duplicates, points on faces and points outside by
// less than the solver's tolerance.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/polytope/hull

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/polytope_programs.h"
#include "oracle_testing.h"
#include "polytope_programs_oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::axis_row;
using test::oracle::check;
using test::oracle::Random;
using test::oracle::random_row;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The point halfway between a and b.
Row aux_midpoint(const Row &a, const Row &b) {
    Row mid = a;
    for (std::size_t i = 0; i < mid.size(); ++i) {
        mid[i] = 0.5 * (a[i] + b[i]);
    }
    return mid;
}

/// Supports of a cloud of p points: none, the first two, the first three, all, and one past the
/// end.
std::vector<std::vector<std::size_t>> aux_supports(std::size_t p) {
    std::vector<std::size_t> all;
    all.reserve(p);
    for (std::size_t i = 0; i < p; ++i) {
        all.push_back(i);
    }
    return {{}, {0}, {0, 1}, {0, 1, 2}, all, {0, p}};
}

/// A cloud of n dimensions: random points, a duplicate and the origin, or (k >= 3) points on the
/// axes, far from general position.
Rows aux_cloud(Random &rnd, int64_t n, int k) {
    Rows points;
    points.reserve(std::size_t(n + 5));
    for (int64_t i = 0; i < n + 3; ++i) {
        points.push_back(k < 3 ? random_row(rnd, n) : axis_row(n, i % n, double(i)));
    }
    points.push_back(points[0]);
    points.emplace_back(std::size_t(n), 0.0);
    return points;
}

/// The queries of a cloud: a point of it, the origin, a point on a side, a random point and one
/// outside by less than the solver's tolerance.
Rows aux_queries(Random &rnd, const Rows &points, int64_t n) {
    Row nudged = points[1];
    nudged[0] += 0x1p-40;
    return {points[0], Row(std::size_t(n), 0.0), aux_midpoint(points[0], points[1]),
            random_row(rnd, n), nudged};
}

/// The verdicts of the exact weights on supports that a solver could propose.
void aux_compare_weights(Random &rnd, const Rows &points, int64_t n) {
    for (const Row &x : aux_queries(rnd, points, n)) {
        for (const std::vector<std::size_t> &support : aux_supports(points.size())) {
            check(priv_hull_weights(points, x, support), lean::hull_weights(points, x, support));
        }
    }
}

/// The memberships and the extreme points of one cloud.
void aux_compare_programs(Random &rnd, const Rows &points, int64_t n) {
    const Rows queries = aux_queries(rnd, points, n);
    const lean::HullPrograms theirs = lean::hull_programs(points, queries);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        check(priv_in_hull(points, queries[i]), bool(theirs.in_hull[i]));
    }
    test::check(priv_extreme_points(points) == theirs.extreme,
                "polytope programs: the certified extreme points");
}

/// Every cloud of the dimensions 1 to 5, compared by `compare`.
template <class F>
void aux_every_cloud(Random &rnd, const F &compare) {
    for (const int64_t n : {1, 2, 3, 5}) {
        for (int k = 0; k < 6; ++k) {
            compare(rnd, aux_cloud(rnd, n, k), n);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // the programs checked on every pass, off the lean backend too
    const cora::LinProgCheckScope on("on");
    test::oracle::run("polytope.hullWeights",
                      [](Random &rnd) { aux_every_cloud(rnd, aux_compare_weights); });
    test::oracle::run("polytope.hullPrograms",
                      [](Random &rnd) { aux_every_cloud(rnd, aux_compare_programs); });
    return test::finish("lean polytope hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
