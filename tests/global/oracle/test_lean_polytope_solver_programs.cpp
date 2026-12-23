// test_lean_polytope_solver_programs - the raw solver answers against CORALean
//
// The Chebyshev centers (of a polytope and of one cut by a box), priv_in_hull and
// priv_extreme_points (priv_solver_programs.cpp) are the solver's verdicts (chebyshevCenterFloat,
// inHullFloat and extremePointsFloat), and the points of maxima and supports, which no theorem
// covers: tested, not certified. The
// polytopes are those of test_lean_polytope_programs.cpp.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polytope/private/priv_feasiblePoint.m
// ORACLE: coracpp/polytope/solver_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/oracle/polytope_programs.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "polytope_programs_oracle_testing.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::axis_row;
using test::oracle::box_polytope;
using test::oracle::check;
using test::oracle::kInf;
using test::oracle::polytope_cases;
using test::oracle::PolytopeCase;
using test::oracle::Random;
using test::oracle::random_row;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

/// The points of the maxima over a polytope and a box, where CORALean's holds exactly.
void aux_maximum_points(Random &rnd, const PolytopeCase &c, const Row &lb, const Row &ub) {
    if (c.H.A.empty()) {
        return; // a Polytope of no halfspace has no matrix to build here
    }
    const auto programs = box_polytope(c.H).linear_programs(lb, ub);
    const std::vector<Row> costs = {random_row(rnd, c.H.n), axis_row(c.H.n, c.H.n - 1, -1.0)};
    const lean::CertifiedBoxPrograms theirs = lean::box_programs_certified(c.P, lb, ub, costs);
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const auto best = programs.maximum(costs[i]);
        if (best && theirs.maximum_points[i]) {
            check(without_negative_zero(best->x), without_negative_zero(*theirs.maximum_points[i]));
        }
    }
}

/// The points c + G x of the supports of a constrained zonotope, where CORALean's factors hold.
void aux_support_points(Random &rnd, const ConZonotope &cz) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    const auto rows = [&](const std::vector<double> &values) {
        std::vector<std::vector<double>> out;
        for (int64_t k = 0; k + H.m <= int64_t(values.size()); k += H.m) {
            out.emplace_back(values.begin() + k, values.begin() + k + H.m);
        }
        return out;
    };
    const lean::ConZonotopeData Z{H.n, H.m, H.c, rows(H.G), rows(H.A()), H.b()};
    const std::vector<std::vector<double>> directions = {rnd.direction(H.n).data()};
    const lean::ConZonotopePrograms theirs = lean::con_zonotope_programs(Z, directions, true);
    const auto mine = priv_support(H, directions[0]);
    const auto &support = theirs.directions[0].support;
    if (mine && support && !support->second.empty()) {
        std::vector<double> point = H.c;
        for (int64_t i = 0; i < H.n; ++i) {
            for (int64_t j = 0; j < H.m; ++j) {
                point[std::size_t(i)] +=
                    H.G[std::size_t(i * H.m + j)] * support->second[std::size_t(j)];
            }
        }
        test::check(mine->point == point, "conZonotope programs: a support point");
    }
}

/// The Chebyshev center of the programs over a polytope and a box, the solver's point.
void aux_box_center(const PolytopeCase &c, const Row &lb, const Row &ub) {
    if (c.H.A.empty()) {
        return; // a Polytope of no halfspace has no matrix to build here
    }
    const auto center = box_polytope(c.H).linear_programs(lb, ub).chebyshev_center();
    const lean::BoxPrograms raw = lean::box_programs(c.P, lb, ub, {});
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
            // the solver's verdicts, which CORA.cpp proves in exact arithmetic: the same here
            const lean::HullPrograms theirs = lean::hull_programs(points, queries);
            for (std::size_t i = 0; i < queries.size(); ++i) {
                check(priv_in_hull(points, queries[i]), bool(theirs.in_hull[i]));
            }
            const std::vector<int64_t> extreme = priv_extreme_points(points);
            test::check(extreme == theirs.extreme, "polytope programs: the extreme points");
        }
    });
    test::oracle::run("conZonotope.factorPrograms", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3}) {
            for (const int64_t m : {2, 4, 6}) {
                aux_support_points(rnd, rnd.con_zonotope(n, m, 1));
            }
        }
    });
    test::oracle::run("polytope.boxPrograms", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3, 4}) {
            for (const PolytopeCase &c : polytope_cases(rnd, n)) {
                const Row lb(std::size_t(n), -3.0), ub(std::size_t(n), 3.0);
                aux_maximum_points(rnd, c, lb, ub);
                aux_box_center(c, lb, ub);
                // a box that is open on some sides
                Row lo = lb, hi = ub;
                lo[0] = -kInf;
                hi[std::size_t(n) - 1] = kInf;
                aux_box_center(c, lo, hi);
            }
        }
    });
    return test::finish("lean polytope solver programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
