// test_lean_poly_zonotope_is_polytope - polynomial zonotopes that are certainly polytopes
//
// The answers of CORALean's PolyZonotope.isPolytope (isPolytope_sound): one dimension, or no factor
// in two dependent generators.
//
// See also: PolyZonotope::is_polytope

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/isPolytope.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// How many answers were true and false.
int count_true = 0, count_false = 0;

void aux_same(const PolyZonotope &S) {
    const bool theirs =
        lean::ask("polyZonotope.isPolytope", {{"P", lean::PolyZonotope(S)}}).get<bool>("value");
    test::check(S.is_polytope() == theirs, "is_polytope, " + std::to_string(S.dim()) + "D");
    (theirs ? count_true : count_false) += 1;
}

void aux_sets(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        // exponents of any pattern, then a factor per generator, then a shared one
        const Tensor G = rnd.matrix(3, n), GI = rnd.matrix(2, n);
        const Exponents any = oracle::random_exponents(rnd, 3, 3);
        for (const Exponents &E : {any, Exponents{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}},
                                   Exponents{{1, 2, 0}, {0, 0, 1}, {0, 0, 0}},
                                   Exponents{{1, 0, 0}, {0, 1, 0}, {0, 1, 1}}}) {
            aux_same(
                PolyZonotope(rnd.point(n), G, GI, E, {1, 2, 3}, cora::sets::detail::Verbatim{}));
        }
        // no dependent generator
        aux_same(PolyZonotope(rnd.point(n), Tensor::zeros({0, n}), GI, {}, {}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polyZonotope.isPolytope")) {
        return test::finish("lean poly_zonotope is_polytope");
    }
    oracle::run("polyZonotope.isPolytope", aux_sets);
    test::check(count_true > 5 && count_false > 1, "both answers occur");
    return test::finish("lean poly_zonotope is_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
