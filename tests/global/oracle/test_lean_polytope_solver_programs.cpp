// test_lean_polytope_solver_programs - the raw solver answers against CORALean
//
// The Chebyshev center, priv_in_hull and priv_extreme_points are the solver's verdicts
// (chebyshevCenterFloat, inHullFloat and extremePointsFloat), which no theorem covers. The
// programs of `Polytope::linear_programs` over a polytope cut by a box (linear_programs.cpp:
// emptiness, range, maximum, bounds) are certified, but the class also answers its Chebyshev
// center, so its row is tested here with it and certifies nothing. The polytopes are those of
// test_lean_polytope_programs.cpp.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/private/priv_feasiblePoint.m
// ORACLE: coracpp/polytope/box_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "polytope_programs_oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::axis_row;
using test::oracle::check;
using test::oracle::kInf;
using test::oracle::polytope_cases;
using test::oracle::PolytopeCase;
using test::oracle::Random;
using test::oracle::random_row;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A bound of CORA.cpp against the oracle's: the same where the oracle proves one, else infinite
/// toward the side it bounds (or NaN).
void aux_bound(double mine, const std::optional<double> &theirs, bool upper,
               const std::string &what) {
    const double inf = upper ? kInf : -kInf;
    test::check(theirs ? mine == *theirs : (mine == inf || std::isnan(mine)),
                "polytope programs: " + what);
}

/// The Chebyshev center of a polytope, the solver's point; a NaN center (an unbounded radius) on
/// both sides.
void aux_center(const PolytopeCase &c) {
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
void aux_box_programs(Random &rnd, const PolytopeCase &c, const Row &lb, const Row &ub) {
    if (c.H.A.empty()) {
        return; // a Polytope of no halfspace has no matrix to build here
    }
    const Polytope P(aux_matrix(c.H.A, c.H.n), Tensor::from_data(c.H.b, {int64_t(c.H.b.size())}),
                     aux_matrix(c.H.Ae, c.H.n),
                     Tensor::from_data(c.H.be, {int64_t(c.H.be.size())}));
    // the programs of CORA.cpp, and the oracle's for the same costs
    const Polytope::LinearPrograms mine = P.linear_programs(lb, ub);
    const std::vector<Row> costs = {random_row(rnd, c.H.n), axis_row(c.H.n, c.H.n - 1, -1.0),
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
    // the programs checked on every pass, off the lean backend too
    const cora::LinProgCheckScope on("on");
    test::oracle::run("polytope.programs", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3, 5}) {
            for (const PolytopeCase &c : polytope_cases(rnd, n)) {
                aux_center(c);
            }
        }
    });
    test::oracle::run("polytope.hullPrograms", [](Random &rnd) {
        for (const int64_t n : {2, 3}) {
            // a cloud with interior points, a duplicate and a point on a face
            Rows points;
            for (int64_t i = 0; i < 2 * n + 3; ++i) {
                points.push_back(random_row(rnd, n));
            }
            points.push_back(points[0]);
            points.emplace_back(std::size_t(n), 0.0);
            Rows queries = {Row(std::size_t(n), 0.0), random_row(rnd, n), points[1],
                            random_row(rnd, n)};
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
            for (const PolytopeCase &c : polytope_cases(rnd, n)) {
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
    return test::finish("lean polytope solver programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
