// test_lean_polynomial_set_constants - the origin and the boundedness of polynomial sets
//
// PolyZonotope::origin in one to four dimensions against polyZonotope.origin, bit for bit, and
// is_bounded of random constrained polynomial zonotopes, which is true for every one.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/origin.m
// ORACLE: contSet/@conPolyZono/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polyZonotope.origin", [](oracle::Random &) {
        for (int64_t n = 1; n <= 4; ++n) {
            oracle::check(
                PolyZonotope::origin(n),
                lean::ask("polyZonotope.origin", {{"n", n}}).get<lean::PolyZonotope>("P"));
        }
    });
    oracle::run("conPolyZono.isBounded", [](oracle::Random &rnd) {
        // with and without constraints and independent generators
        for (const oracle::ConPolyDims &dims :
             {oracle::ConPolyDims{2, 4, 3, 2, 2, 3}, {1, 2, 2, 0, 1, 1}, {3, 3, 2, 1, 0, 0}}) {
            const ConPolyZono S = oracle::con_poly_zono(rnd, dims);
            oracle::check(S.is_bounded(),
                          lean::ask("conPolyZono.isBounded", {{"cPZ", lean::ConPolyZono(S)}})
                              .get<bool>("value"));
        }
    });
    return test::finish("lean polynomial set constants");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
