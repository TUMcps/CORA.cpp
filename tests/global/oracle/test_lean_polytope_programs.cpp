// test_lean_polytope_programs - the linear programs over a polytope against CORALean, bit for bit
//
// `priv_support`, `priv_is_empty`, `priv_is_bounded`, `priv_box_bounds`, `priv_chebyshev_center`,
// `priv_in_hull` and `priv_extreme_points` (priv_linear_programs.cpp) and the programs of
// `Polytope::linear_programs` over a polytope cut by a box (linear_programs.cpp: emptiness, range,
// maximum, bounds, the Chebyshev center of the rows and the sides of the box) are CORALean's
// `supportFloat`, `isEmptyFloat`, `isBoundedFloat`, `boxBoundsFloat`, `chebyshevCenterFloat`,
// `inHullFloat`, `extremePointsFloat` and `boxProgramsFloat` on `linprogFloat`, at dtype nearest.
// The polytopes are bounded (a box and random rows, equalities too), unbounded, empty (opposite
// halfspaces, a row 0 <= b with b < 0), lower-dimensional (equalities) and without rows. The
// one-dimensional emptiness and boundedness read the compacted vertices in CORA.cpp
// (priv_vertices_1d) and are not compared; a result is the oracle's up to the sign of a zero (its
// values are rationals).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/private/priv_supportFunc.m
// ORACLE: contSet/@polytope/private/priv_representsa_emptySet.m
// ORACLE: contSet/@polytope/private/priv_feasiblePoint.m
// ORACLE: coracpp/polytope/box_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::check;
using test::oracle::Random;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A polytope on the host and for the oracle.
struct Case {
    HostH H;
    lean::HalfspaceData P;
};

/// The case of the rows (each of n numbers) and the offsets.
Case aux_case(int64_t n, const Rows &A, const Row &b, const Rows &Ae = {}, const Row &be = {}) {
    Case c;
    c.H = {n, A, b, Ae, be};
    c.P = {n, A, b, Ae, be};
    return c;
}

/// n numbers.
Row aux_row(Random &rnd, int64_t n) {
    Row r(std::size_t(n), 0.0);
    for (double &x : r) {
        x = rnd.scalar();
    }
    return r;
}

/// The unit row of the axis j with the sign.
Row aux_axis(int64_t n, int64_t j, double sign) {
    Row r(std::size_t(n), 0.0);
    r[std::size_t(j)] = sign;
    return r;
}

/// A bounded polytope around a point: the sides of a box, random rows through a slack, and p
/// equalities that the point satisfies.
Case aux_bounded(Random &rnd, int64_t n, int64_t extra, int64_t p) {
    const Row x0 = aux_row(rnd, n);
    Rows A, Ae;
    Row b, be;
    for (int64_t j = 0; j < n; ++j) {
        for (const double sign : {1.0, -1.0}) {
            A.push_back(aux_axis(n, j, sign));
            b.push_back(sign * x0[std::size_t(j)] + rnd.uniform(0.5, 2.0));
        }
    }
    for (int64_t i = 0; i < extra + p; ++i) {
        const Row a = aux_row(rnd, n);
        double value = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            value += a[std::size_t(j)] * x0[std::size_t(j)];
        }
        if (i < extra) {
            A.push_back(a);
            b.push_back(value + rnd.uniform(0.0, 1.0));
        } else {
            Ae.push_back(a);
            be.push_back(value);
        }
    }
    return aux_case(n, A, b, Ae, be);
}

/// The polytopes of n dimensions of the kinds above.
std::vector<Case> aux_cases(Random &rnd, int64_t n) {
    std::vector<Case> cases;
    cases.push_back(aux_bounded(rnd, n, 0, 0));
    cases.push_back(aux_bounded(rnd, n, 3, 0));
    if (n >= 2) {
        cases.push_back(aux_bounded(rnd, n, 2, 1));
    }
    // unbounded: a few random rows, a single halfspace
    Rows A;
    Row b;
    for (int64_t i = 0; i < n; ++i) {
        A.push_back(aux_row(rnd, n));
        b.push_back(rnd.uniform(0.5, 2.0));
    }
    cases.push_back(aux_case(n, A, b));
    cases.push_back(aux_case(n, {aux_axis(n, 0, 1.0)}, {1.0}));
    // empty: opposite halfspaces, a row 0 <= b with b < 0, an equality 0 = 1
    cases.push_back(aux_case(n, {aux_axis(n, 0, 1.0), aux_axis(n, 0, -1.0)}, {-1.0, -1.0}));
    cases.push_back(aux_case(n, {Row(std::size_t(n), 0.0)}, {-1.0}));
    cases.push_back(aux_case(n, {aux_axis(n, 0, 1.0)}, {1.0}, {Row(std::size_t(n), 0.0)}, {1.0}));
    // a point: equalities that fix every coordinate
    Rows Ae;
    Row be;
    for (int64_t j = 0; j < n; ++j) {
        Ae.push_back(aux_axis(n, j, 1.0));
        be.push_back(rnd.scalar());
    }
    cases.push_back(aux_case(n, {}, {}, Ae, be));
    // no rows
    cases.push_back(aux_case(n, {}, {}));
    return cases;
}

/// The status of a support as the oracle names it.
std::string aux_status(Support::Status s) {
    return s == Support::Status::optimal     ? "optimal"
           : s == Support::Status::unbounded ? "unbounded"
                                             : "infeasible";
}

/// Two supports agree: status, value and point.
void aux_agree(const Support &mine, const lean::SupportAnswer &theirs) {
    test::check(aux_status(mine.status) == theirs.status, "polytope programs: the status");
    check(without_negative_zero({mine.value}), without_negative_zero({theirs.value}));
    check(without_negative_zero(mine.x), without_negative_zero(theirs.x));
}

/// The programs of `priv_linear_programs.cpp` on a polytope against the oracle's.
void aux_programs(Random &rnd, const Case &c) {
    // the directions: random, an axis, zero, the diagonal
    std::vector<Row> directions = {aux_row(rnd, c.H.n), aux_axis(c.H.n, 0, 1.0),
                                   Row(std::size_t(c.H.n), 0.0), Row(std::size_t(c.H.n), -1.0)};
    const lean::PolytopePrograms theirs = lean::polytope_programs(c.P, directions);
    for (std::size_t i = 0; i < directions.size(); ++i) {
        aux_agree(priv_support(c.H, directions[i], true), theirs.supports[i].upper);
        aux_agree(priv_support(c.H, directions[i], false), theirs.supports[i].lower);
    }
    if (c.H.n != 1) {
        check(priv_is_empty(c.H), *theirs.is_empty);
        check(priv_is_bounded(c.H), *theirs.is_bounded);
    }
    const std::optional<std::pair<Row, Row>> box = priv_box_bounds(c.H);
    check(box.has_value(), theirs.box.has_value());
    if (box && theirs.box) {
        check(without_negative_zero(box->first), without_negative_zero(theirs.box->first));
        check(without_negative_zero(box->second), without_negative_zero(theirs.box->second));
    }
    // a NaN center (an unbounded radius) is NaN on both sides
    const std::optional<Row> center = priv_chebyshev_center(c.H);
    check(center.has_value(), theirs.chebyshev.has_value());
    if (center && theirs.chebyshev) {
        for (std::size_t j = 0; j < center->size(); ++j) {
            const bool same = std::isnan((*center)[j]) ? std::isnan((*theirs.chebyshev)[j])
                                                       : (*center)[j] == (*theirs.chebyshev)[j];
            test::check(same, "polytope programs: the Chebyshev center");
        }
    }
}

/// The tensors (rows, n) of rows, as Polytope takes them.
Tensor aux_matrix(const Rows &rows, int64_t n) {
    std::vector<double> data;
    for (const Row &r : rows) {
        data.insert(data.end(), r.begin(), r.end());
    }
    return Tensor::from_data(data, {int64_t(rows.size()), n});
}

/// The programs of `Polytope::linear_programs` against the oracle's.
void aux_box_programs(Random &rnd, const Case &c, const Row &lb, const Row &ub) {
    if (c.H.A.empty()) {
        return; // a Polytope of no halfspace has no matrix to build here
    }
    const Polytope P(aux_matrix(c.H.A, c.H.n), Tensor::from_data(c.H.b, {int64_t(c.H.b.size())}),
                     aux_matrix(c.H.Ae, c.H.n),
                     Tensor::from_data(c.H.be, {int64_t(c.H.be.size())}));
    // the programs of CORA.cpp, and the oracle's for the same costs
    const Polytope::LinearPrograms mine = P.linear_programs(lb, ub);
    const std::vector<Row> costs = {aux_row(rnd, c.H.n), aux_axis(c.H.n, c.H.n - 1, -1.0),
                                    Row(std::size_t(c.H.n), 0.0)};
    const lean::BoxPrograms theirs = lean::box_programs(c.P, lb, ub, costs);
    check(mine.is_empty(), theirs.empty);
    // the range and the maximum of every cost
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const auto range = mine.range(costs[i]);
        check(range.has_value(), theirs.ranges[i].has_value());
        if (range && theirs.ranges[i]) {
            check(without_negative_zero({range->first, range->second}),
                  without_negative_zero({theirs.ranges[i]->first, theirs.ranges[i]->second}));
        }
        const auto best = mine.maximum(costs[i]);
        check(best.has_value(), theirs.maxima[i].has_value());
        if (best && theirs.maxima[i]) {
            check(without_negative_zero({best->value}),
                  without_negative_zero({theirs.maxima[i]->first}));
            check(without_negative_zero(best->x), without_negative_zero(theirs.maxima[i]->second));
        }
    }
    // the bounds of every coordinate and the Chebyshev center
    const auto bounds = mine.bounds();
    check(without_negative_zero(bounds.first), without_negative_zero(theirs.bounds.first));
    check(without_negative_zero(bounds.second), without_negative_zero(theirs.bounds.second));
    const auto center = mine.chebyshev_center();
    check(center.has_value(), theirs.chebyshev.has_value());
    if (center && theirs.chebyshev) {
        check(without_negative_zero(*center), without_negative_zero(*theirs.chebyshev));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("polytope.programs", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3, 5}) {
            for (const Case &c : aux_cases(rnd, n)) {
                aux_programs(rnd, c);
            }
        }
    });
    test::oracle::run("polytope.hullPrograms", [](Random &rnd) {
        for (const int64_t n : {2, 3}) {
            // a cloud with interior points, a duplicate and a point on a face
            Rows points;
            for (int64_t i = 0; i < 2 * n + 3; ++i) {
                points.push_back(aux_row(rnd, n));
            }
            points.push_back(points[0]);
            points.emplace_back(std::size_t(n), 0.0);
            Rows queries = {Row(std::size_t(n), 0.0), aux_row(rnd, n), points[1], aux_row(rnd, n)};
            const lean::HullPrograms theirs = lean::hull_programs(points, queries);
            for (std::size_t i = 0; i < queries.size(); ++i) {
                check(priv_in_hull(points, queries[i]), bool(theirs.in_hull[i]));
            }
            const std::vector<int64_t> extreme = priv_extreme_points(points);
            test::check(extreme == theirs.extreme, "polytope programs: the extreme points");
        }
    });
    test::oracle::run("polytope.boxPrograms", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3, 4}) {
            for (const Case &c : aux_cases(rnd, n)) {
                const Row lb(std::size_t(n), -3.0), ub(std::size_t(n), 3.0);
                aux_box_programs(rnd, c, lb, ub);
                // a box that is open on some sides
                Row lo = lb, hi = ub;
                lo[0] = -kInf;
                hi[std::size_t(n) - 1] = kInf;
                aux_box_programs(rnd, c, lo, hi);
            }
        }
    });
    return test::finish("lean polytope programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
