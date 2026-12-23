// test_lean_con_poly_zono_of_poly_zonotope - ConPolyZono of a polynomial zonotope against CORALean
//
// con_poly_zono of a polynomial zonotope keeps its columns and has no rows
// (`conPolyZono.ofPolyZonotope`), bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/conPolyZono.m
// ORACLE: contSet/@contSet/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // a polynomial zonotope as a set without rows: its equal columns merged by its constructor
    oracle::run("conPolyZono.ofPolyZonotope", [](oracle::Random &rnd) {
        for (const oracle::PolyDims &s : std::vector<oracle::PolyDims>{
                 {2, 0, 2, 0}, {2, 3, 2, 0}, {1, 0, 1, 2}, {3, 6, 3, 2}, {4, 12, 4, 3}}) {
            for (int rep = 0; rep < 6; ++rep) {
                const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, s));
                oracle::check("con_poly_zono", P.con_poly_zono(),
                              lean::ConPolyZono::from_poly_zonotope(P));
            }
        }
    });
    return test::finish("lean con poly zono of poly zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
