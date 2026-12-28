// test_lean_con_zonotope_quad_map - the quadratic map of a constrained zonotope
//
// quad_map with one set of matrices, bit for bit against CORALean: a set with constraints is
// rescaled by CORALean's "iter" pass as CORA.cpp's is, then mapped by conZonotope.quadMapTri:
// center, generators and constraints.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // with and without constraints, one and several outputs
    oracle::run("conZonotope.quadMapTri", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3}) {
            for (const int64_t p : {0, 1, 2}) {
                const ConZonotope cz = rnd.con_zonotope(n, n + 3, p);
                const std::vector<Tensor> Q{rnd.matrix(n, n), rnd.matrix(n, n)};
                lean::ConZonotope operand(cz);
                if (cz.A().numel() > 0) {
                    const std::optional<lean::ConZonotope> rescaled =
                        operand.rescale_iter(machine_eps());
                    test::check(rescaled.has_value(), "the set is not empty");
                    operand = *rescaled;
                }
                // the oracle's map of the rescaled factors, then CORA.cpp's own
                const ConZonotope theirs =
                    operand.quad_map_tri({lean::Tensor(Q[0]), lean::Tensor(Q[1])}).nominal();
                const ConZonotope mine = cz.quad_map(Q);
                const std::string what =
                    "quadMap n=" + std::to_string(n) + " p=" + std::to_string(p);
                oracle::check(what + " c", mine.c(), theirs.c());
                oracle::check(what + " G", mine.generators(), theirs.generators());
                oracle::check(what + " A", mine.A(), theirs.A());
                oracle::check(what + " b", mine.b(), theirs.b());
            }
        }
    });
    return test::finish("lean con zonotope quad map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
