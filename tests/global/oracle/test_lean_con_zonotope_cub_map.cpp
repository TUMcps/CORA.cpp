// test_lean_con_zonotope_cub_map - the cubic map of a constrained zonotope
//
// cubic_map of one set, bit for bit against CORALean's conZonotope.cubMapMerged: center,
// generators and constraints. The map of three sets is not compared.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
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
    oracle::run("conZonotope.cubMapMerged", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3}) {
            for (const int64_t p : {0, 1, 2}) {
                const ConZonotope cz = rnd.con_zonotope(n, n + 2, p);
                // two outputs, one matrix per input coordinate
                std::vector<std::vector<Tensor>> T(2);
                std::vector<std::vector<lean::Tensor>> theirs_T(2);
                for (int i = 0; i < 2; ++i) {
                    for (int64_t k = 0; k < n; ++k) {
                        T[i].push_back(rnd.matrix(n, n));
                        theirs_T[i].emplace_back(T[i].back());
                    }
                }
                const ConZonotope theirs = lean::ConZonotope(cz).cub_map_merged(theirs_T).nominal();
                const ConZonotope mine = cz.cubic_map(T);
                const std::string what =
                    "cubMap n=" + std::to_string(n) + " p=" + std::to_string(p);
                oracle::check(what + " c", mine.c(), theirs.c());
                oracle::check(what + " G", mine.generators(), theirs.generators());
                oracle::check(what + " A", mine.A(), theirs.A());
                oracle::check(what + " b", mine.b(), theirs.b());
            }
        }
    });
    return test::finish("lean con zonotope cub map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
