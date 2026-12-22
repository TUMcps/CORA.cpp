// test_lean_polytope_box_programs - the checked programs over a polytope cut by a box
//
// `Polytope::linear_programs` (linear_programs.cpp: emptiness, range, maximum, bounds) against
// polytope.boxPrograms with `certify` (LinProg.certify, proved sound), bit for bit; where CORALean
// proves nothing CORA.cpp's bound is infinite. A maximum's point is compared where CORALean finds
// one that holds exactly, else it is the solver's. The Chebyshev center is the solver's and in
// test_lean_polytope_solver_programs. The polytopes are those of test_lean_polytope_programs.cpp.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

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

/// A bound of CORA.cpp against the oracle's: the same where the oracle proves one, else infinite
/// toward the side it bounds (or NaN).
void aux_bound(double mine, const std::optional<double> &theirs, bool upper,
               const std::string &what) {
    const double inf = upper ? kInf : -kInf;
    test::check(theirs ? mine == *theirs : (mine == inf || std::isnan(mine)),
                "polytope programs: " + what);
}

/// The checked programs of `Polytope::linear_programs` against the oracle's.
void aux_box_programs(Random &rnd, const PolytopeCase &c, const Row &lb, const Row &ub) {
    if (c.H.A.empty()) {
        return; // a Polytope of no halfspace has no matrix to build here
    }
    const Polytope P = box_polytope(c.H);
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
    // the bounds of every coordinate
    const auto bounds = mine.bounds();
    for (std::size_t j = 0; j < bounds.first.size(); ++j) {
        aux_bound(bounds.first[j], theirs.bounds[j].lower, false, "the bounds");
        aux_bound(bounds.second[j], theirs.bounds[j].upper, true, "the bounds");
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
    return test::finish("lean polytope box programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
