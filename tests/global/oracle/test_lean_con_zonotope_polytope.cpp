// test_lean_con_zonotope_polytope - the halfspaces of a ConZonotope against the CORALean oracle
//
// Bit for bit: the facet rows of the lifted zonotope cut at 0, for generators in general position
// (conZonotope.polytope).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <string>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    oracle::run("conZonotope.polytope", [](oracle::Random &rnd) {
        // n dimensions, m generators and q constraints
        for (const auto &[n, m, q] : {std::array<int, 3>{1, 3, 1}, {2, 4, 1}, {2, 6, 2}, {3, 5, 1},
                                      {3, 7, 2}, {4, 7, 2}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const ConZonotope cz(Z.center(), Z.generators(), rnd.matrix(q, m), rnd.point(q) * 0.1);
            oracle::check("n = " + std::to_string(n) + ", q = " + std::to_string(q), cz.polytope(),
                          lean::ConZonotope(cz).polytope());
        }
    });
    return test::finish("lean con zonotope polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
