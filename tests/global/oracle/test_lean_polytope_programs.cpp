// test_lean_polytope_programs - the linear programs over a polytope against CORALean, bit for bit
//
// `priv_support`, `priv_is_empty`, `priv_is_bounded` and `priv_box_bounds`
// (priv_linear_programs.cpp) and the programs of `Polytope::linear_programs` over a polytope cut by
// a box (linear_programs.cpp: emptiness, range, maximum, bounds) are what CORALean's
// LinProg.certify proves of the solver's answers (ops with certify, at dtype nearest): a bound is
// the oracle's where it proves one and infinite where not, emptiness true only by a Farkas
// certificate. The Chebyshev centers, priv_in_hull and priv_extreme_points (the solver's verdicts)
// are chebyshevCenterFloat, inHullFloat and extremePointsFloat. The polytopes are bounded (a box
// and random rows, equalities too), unbounded, empty (opposite halfspaces, a row 0 <= b with b <
// 0), lower-dimensional (equalities) and without rows. The one-dimensional emptiness and
// boundedness read the compacted vertices in CORA.cpp (priv_vertices_1d) and are not compared.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       16-December-2026
// Last update:   21-December-2026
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

/// A bound of CORA.cpp against the oracle's: the same where the oracle proves one, else infinite
/// toward the side it bounds (or NaN).
void aux_bound(double mine, const std::optional<double> &theirs, bool upper,
               const std::string &what) {
    const double inf = upper ? kInf : -kInf;
    test::check(theirs ? mine == *theirs : (mine == inf || std::isnan(mine)),
                "polytope programs: " + what);
}

/// A support of CORA.cpp against the oracle's bound: the proved value, else an empty set proved by
/// the oracle too or no bound.
void aux_support(const Support &mine, const std::optional<double> &theirs, bool upper,
                 const lean::CertifiedPrograms &all) {
    if (mine.status == Support::Status::infeasible) {
        test::check(!theirs && all.is_empty == true,
                    "polytope programs: a support of an empty set");
        return;
    }
    test::check((mine.status == Support::Status::optimal) == theirs.has_value(),
                "polytope programs: a support is proved");
    aux_bound(mine.value, theirs, upper, "a support");
}

/// The programs of `priv_linear_programs.cpp` on a polytope against the oracle's.
void aux_programs(Random &rnd, const Case &c) {
    // the directions: random, an axis, zero, the diagonal
    std::vector<Row> directions = {aux_row(rnd, c.H.n), aux_axis(c.H.n, 0, 1.0),
                                   Row(std::size_t(c.H.n), 0.0), Row(std::size_t(c.H.n), -1.0)};
    const lean::CertifiedPrograms theirs = lean::polytope_programs_certified(c.P, directions);
    // without rows CORA.cpp answers R^n at once, which bounds nothing
    for (std::size_t i = 0; i < directions.size() && !(c.H.A.empty() && c.H.Ae.empty()); ++i) {
        aux_support(priv_support(c.H, directions[i], true), theirs.supports[i].upper, true, theirs);
        aux_support(priv_support(c.H, directions[i], false), theirs.supports[i].lower, false,
                    theirs);
    }
    if (c.H.n != 1) {
        check(priv_is_empty(c.H), theirs.is_empty == true);
        // bounded where the oracle proves every bound; CORA.cpp also where it proves emptiness
        const bool bounded = priv_is_bounded(c.H);
        test::check(bounded == (theirs.is_bounded || (bounded && theirs.is_empty == true)),
                    "polytope programs: boundedness");
    }
    const std::optional<std::pair<Row, Row>> box = priv_box_bounds(c.H);
    check(!box.has_value(), theirs.is_empty == true);
    for (std::size_t j = 0; box && j < box->first.size(); ++j) {
        aux_bound(box->first[j], theirs.box[j].lower, false, "the box");
        aux_bound(box->second[j], theirs.box[j].upper, true, "the box");
    }
    // the Chebyshev center, the solver's point; a NaN center (an unbounded radius) on both sides
    const std::optional<Row> center = priv_chebyshev_center(c.H);
    const lean::PolytopePrograms raw = lean::polytope_programs(c.P, {});
    check(center.has_value(), raw.chebyshev.has_value());
    if (center && raw.chebyshev) {
        for (std::size_t j = 0; j < center->size(); ++j) {
            const bool same = std::isnan((*center)[j]) ? std::isnan((*raw.chebyshev)[j])
                                                       : (*center)[j] == (*raw.chebyshev)[j];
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
    const lean::CertifiedBoxPrograms theirs = lean::box_programs_certified(c.P, lb, ub, costs);
    const bool empty = mine.is_empty();
    check(empty, theirs.empty == true);
    // the range and the maximum of every cost
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const auto range = mine.range(costs[i]);
        check(!range.has_value(), empty);
        if (range) {
            aux_bound(range->first, theirs.ranges[i].lower, false, "a range");
            aux_bound(range->second, theirs.ranges[i].upper, true, "a range");
        }
        const auto best = mine.maximum(costs[i]);
        check(!best.has_value(), empty);
        if (best) {
            aux_bound(best->value, theirs.maximum_values[i], true, "a maximum");
        }
        if (best && theirs.maximum_points[i]) {
            check(without_negative_zero(best->x), without_negative_zero(*theirs.maximum_points[i]));
        }
    }
    // the bounds of every coordinate, and the Chebyshev center (the solver's point)
    const auto bounds = mine.bounds();
    for (std::size_t j = 0; j < bounds.first.size(); ++j) {
        aux_bound(bounds.first[j], theirs.bounds[j].lower, false, "the bounds");
        aux_bound(bounds.second[j], theirs.bounds[j].upper, true, "the bounds");
    }
    const lean::BoxPrograms raw = lean::box_programs(c.P, lb, ub, {});
    const auto center = mine.chebyshev_center();
    check(center.has_value(), raw.chebyshev.has_value());
    if (center && raw.chebyshev) {
        check(without_negative_zero(*center), without_negative_zero(*raw.chebyshev));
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
            // the solver's verdicts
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
