// test_lean_polytope_compact_rows - the compactions of a polytope's rows that keep the set
//
// priv_equality_to_inequality, priv_compact_zeros and priv_compact_to_equality
// (priv_compact_rows.cpp) against the oracle's polytope.compactRows (HalfspaceRows.
// equalityToInequalityFloat, compactZerosFloat, compactToEqualityFloat: the same set, an outer
// set, the same set), bit for bit at nearest, on seeded rows with zero offsets of both signs, rows
// that are zero exactly or up to eps, zero rows infeasible at one or both tolerances, opposite
// pairs exactly and up to rounding, and equalities with and without an offset. A zero agrees up
// to its sign (the wire carries none).

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polytope/private/priv_equalityToInequality.m
// ORACLE: contSet/@polytope/private/priv_compact_zeros.m
// ORACLE: contSet/@polytope/private/priv_compact_toEquality.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "oracle_testing.h"
#include "polytope_rows_oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <tuple>

using cora::sets::HostH;
namespace oracle = test::oracle;
using test::rows::aux_call;
using test::rows::aux_check;
using test::rows::aux_polytope;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.compactRows", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 5}) {
            for (int variant = 0; variant < 4; ++variant) {
                const HostH H = aux_polytope(rnd, n, variant);
                const std::string at =
                    " n = " + std::to_string(n) + " variant " + std::to_string(variant);
                // 1. the equalities as inequalities
                HostH ineq;
                std::tie(ineq.A, ineq.b) = cora::sets::priv_equality_to_inequality(H);
                aux_check("equality to inequality" + at, ineq,
                          aux_call(H, "equalityToInequality", 0), true);
                // 2. the opposite pairs
                HostH pairs = H;
                cora::sets::priv_compact_to_equality(pairs);
                aux_check("compact to equality" + at, pairs, aux_call(H, "compactToEquality", 0));
                // 3. the zero rows, at two tolerances
                for (const double tol : {1e-12, 1e-14}) {
                    HostH zeros = H;
                    const bool empty = cora::sets::priv_compact_zeros(zeros, tol);
                    const cora::Json z = aux_call(H, "compactZeros", tol);
                    aux_check("compact zeros" + at, zeros, z);
                    test::check(empty == z.at("empty").boolean, "compact zeros: empty" + at);
                }
            }
        }
    });
    return test::finish("lean polytope compact rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
