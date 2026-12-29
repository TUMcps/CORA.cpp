// test_lean_prob_zonotope_means - the polytope and the vertices of a ProbZonotope against the
// oracle
//
// Both are of the zonotope of the means (CORA's polytope and vertices_ take probZ.Z): the facet
// rows bit for bit with zonotope.polytope, the corners in the plane with zonotope.vertices.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@probZonotope/polytope.m
// ORACLE: contSet/@probZonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    oracle::run("zonotope.polytope", [](oracle::Random &rnd) {
        for (const auto &[n, m] :
             std::vector<std::pair<int, int>>{{1, 1}, {2, 3}, {3, 4}, {4, 6}}) {
            const Zonotope means = rnd.zonotope(n, m);
            const ProbZonotope P(means, rnd.matrix(n + 1, n));
            oracle::check("n = " + std::to_string(n), P.polytope(),
                          lean::Polytope::from_zonotope(lean::Zonotope(means)));
        }
    });
    oracle::run("zonotope.vertices", [](oracle::Random &rnd) {
        for (const int m : {1, 2, 5, 12}) {
            const Zonotope means = rnd.zonotope(2, m);
            const ProbZonotope P(means, rnd.matrix(3, 2));
            // the oracle lists each of the two extreme corners twice
            const Tensor V = lean::Zonotope(means).vertices().V.gather();
            const Tensor theirs =
                Tensor::concat({V.slice(-1, 0, m + 1), V.slice(-1, m + 2, 2 * m + 1)}, -1);
            oracle::check("m = " + std::to_string(m), P.vertices().matrix_transpose(), theirs);
        }
    });
    return test::finish("lean prob zonotope means");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
