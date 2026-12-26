// test_lean_polytope_programs - the certified programs over a polytope against CORALean
//
// `priv_support`, `priv_is_empty`, `priv_is_bounded` and `priv_box_bounds`
// (priv_linear_programs.cpp) are what CORALean's LinProg.certify proves of the solver's answers
// (ops with certify, at dtype nearest): a bound is the oracle's where it proves one and infinite
// where not, emptiness true only by a Farkas certificate. The polytopes are bounded (a box and
// random rows, equalities too), unbounded, empty (opposite halfspaces, a row 0 <= b with b < 0),
// lower-dimensional (equalities) and without rows. The one-dimensional emptiness and boundedness
// read the compacted vertices in CORA.cpp (priv_vertices_1d) and are not compared. The raw
// answers of the solver are test_lean_polytope_solver_programs.cpp.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polytope/representsa_.m
// ORACLE: contSet/@polytope/private/priv_supportFunc.m
// ORACLE: contSet/@polytope/private/priv_representsa_emptySet.m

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

/// The polytope of the rows of a case.
Polytope aux_polytope(const HostH &H) {
    const auto matrix = [&H](const Rows &rows) {
        std::vector<double> x;
        for (const Row &row : rows) {
            x.insert(x.end(), row.begin(), row.end());
        }
        return Tensor::from_data(x, {int64_t(rows.size()), int64_t(H.n)});
    };
    return {matrix(H.A), Tensor::from_data(H.b, {int64_t(H.b.size())}), matrix(H.Ae),
            Tensor::from_data(H.be, {int64_t(H.be.size())})};
}

/// The programs of `priv_linear_programs.cpp` on a polytope against the oracle's.
void aux_programs(Random &rnd, const PolytopeCase &c) {
    // the directions: random, an axis, zero, the diagonal
    std::vector<Row> directions = {random_row(rnd, c.H.n), axis_row(c.H.n, 0, 1.0),
                                   Row(std::size_t(c.H.n), 0.0), Row(std::size_t(c.H.n), -1.0)};
    const lean::CertifiedPrograms theirs = lean::polytope_programs_certified(c.P, directions);
    // without rows CORA.cpp answers R^n at once, which bounds nothing
    for (std::size_t i = 0; i < directions.size() && !(c.H.A.empty() && c.H.Ae.empty()); ++i) {
        aux_support(priv_support(c.H, directions[i], true), theirs.supports[i].upper, true, theirs);
        aux_support(priv_support(c.H, directions[i], false), theirs.supports[i].lower, false,
                    theirs);
    }
    // the public support function of halfspaces is the value of that program
    for (std::size_t i = 0; i < directions.size() && !(c.H.A.empty() && c.H.Ae.empty()); ++i) {
        const Tensor d = Tensor::from_data(directions[i], {int64_t(c.H.n)});
        test::check(aux_polytope(c.H).support_function(d).item() ==
                        priv_support(c.H, directions[i], true).value,
                    "polytope programs: the support function");
    }
    check(priv_is_empty(c.H), theirs.is_empty == true);
    // the public question; a set without rows is R^n
    if (!(c.H.A.empty() && c.H.Ae.empty())) {
        check(aux_polytope(c.H).representsa("emptySet"), theirs.is_empty == true);
    }
    // bounded where the oracle proves every bound; CORA.cpp also where it proves emptiness
    const bool bounded = priv_is_bounded(c.H);
    test::check(bounded == (theirs.is_bounded || (bounded && theirs.is_empty == true)),
                "polytope programs: boundedness");
    const std::optional<std::pair<Row, Row>> box = priv_box_bounds(c.H);
    check(!box.has_value(), theirs.is_empty == true);
    for (std::size_t j = 0; box && j < box->first.size(); ++j) {
        aux_bound(box->first[j], theirs.box[j].lower, false, "the box");
        aux_bound(box->second[j], theirs.box[j].upper, true, "the box");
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
                aux_programs(rnd, c);
            }
        }
    });
    // zero rows below the solver's tolerance: 0 <= -2^-1000 and 0 = -2^-1000 have no point
    test::oracle::run("polytope.programs", [](Random &) {
        const Row zero(2, 0.0), x = test::oracle::axis_row(2, 0, 1.0);
        for (const PolytopeCase &c :
             {test::oracle::polytope_case(2, {x, zero}, {1.0, -0x1p-1000}),
              test::oracle::polytope_case(2, {x}, {1.0}, {zero}, {-0x1p-1000})}) {
            const lean::CertifiedPrograms theirs = lean::polytope_programs_certified(c.P, {});
            check(priv_is_empty(c.H), theirs.is_empty == true);
        }
    });
    // an offset without a point answers as the oracle's empty set x <= -1, -x <= -1
    test::oracle::run("polytope.programs", [](Random &rnd) {
        const Row x = test::oracle::axis_row(2, 0, 1.0), back = test::oracle::axis_row(2, 0, -1.0);
        PolytopeCase c = test::oracle::polytope_case(2, {x, back}, {-1.0, -1.0});
        c.H.b[0] = -kInf;
        aux_programs(rnd, c);
        c.H.b[0] = -1.0;
        c.H.Ae = {x};
        c.H.be = {kInf};
        check(priv_is_empty(c.H), true);
    });
    // an empty set with a coordinate that no row names is bounded
    test::oracle::run("polytope.programs", [](Random &) {
        const Row x = test::oracle::axis_row(2, 0, 1.0), back = test::oracle::axis_row(2, 0, -1.0);
        const PolytopeCase c = test::oracle::polytope_case(2, {x, back}, {-1.0, -1.0});
        const lean::CertifiedPrograms theirs = lean::polytope_programs_certified(c.P, {});
        check(priv_is_bounded(c.H), theirs.is_empty == true);
        check(priv_solver_bounded(c.H), theirs.is_empty == true);
    });
    return test::finish("lean polytope programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
