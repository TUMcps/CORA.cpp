// test_lean_poly_zonotope_stack_subs - PolyZonotope::stack and subs against the CORALean oracle
//
// Bit for bit at nearest: the center, the generators, the exponent columns and the identifiers of
// random sets with shared and with different factors, the operands as the constructor stores them
// (equal exponents merged). subs replaces all factors and one of them by an inner set, whose
// factors are new or some of the outer ones. More than two sets are stacked in pairs, as CORA.cpp
// does.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/stack.m
// ORACLE: contSet/@polyZonotope/subs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's stack of two sets.
lean::PolyZonotope aux_stack(const PolyZonotope &P, const PolyZonotope &Q) {
    return lean::ask("polyZonotope.stack",
                     {{"P", lean::PolyZonotope(P)}, {"Q", lean::PolyZonotope(Q)}})
        .get<lean::PolyZonotope>("P");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polyZonotope.stack", [](oracle::Random &rnd) {
        for (const int64_t shift : {0, 2, 20}) {
            const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, {2, 5, 3, 1}));
            const PolyZonotope Q = oracle::poly_of(
                oracle::poly_columns(rnd, {3, 4, 3, 2}, oracle::poly_ids(3, shift)));
            oracle::check(PolyZonotope::stack({P, Q}), aux_stack(P, Q));
        }
        // three sets: the first two, then the third
        const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, {1, 3, 2, 1}));
        const PolyZonotope Q = oracle::poly_of(oracle::poly_columns(rnd, {2, 3, 2, 0}));
        const PolyZonotope R = oracle::poly_of(oracle::poly_columns(rnd, {1, 2, 3, 1}));
        oracle::check(PolyZonotope::stack({P, Q, R}), aux_stack(aux_stack(P, Q).gather(), R));
    });
    oracle::run("polyZonotope.subs", [](oracle::Random &rnd) {
        for (const int64_t shift : {0, 2, 20}) {
            const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, {2, 4, 2, 1}));
            const std::vector<int64_t> &ids = P.ids();
            // every factor, then one of them (the terms grow with the powers)
            for (const std::size_t count : {ids.size(), std::size_t(1)}) {
                const std::vector<int64_t> idu(ids.end() - std::ptrdiff_t(count), ids.end());
                const PolyZonotope Q = oracle::poly_of(oracle::poly_columns(
                    rnd, {int64_t(count), 2, 2, 0}, oracle::poly_ids(2, shift)));
                const lean::Reply reply = lean::ask(
                    "polyZonotope.subs",
                    {{"P", lean::PolyZonotope(P)}, {"Q", lean::PolyZonotope(Q)}, {"idu", idu}});
                oracle::check(P.subs(Q, idu), reply.get<lean::PolyZonotope>("P"));
            }
        }
    });
    return test::finish("lean poly_zonotope stack_subs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
