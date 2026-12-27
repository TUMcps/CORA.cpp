// test_lean_zonotope_support_function - Zonotope::support_function against the CORALean oracle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <utility>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // on three sizes
    test::oracle::run("zonotope.supportFunc", [](test::oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 30}, {20, 200}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor d = rnd.direction(n);
            test::oracle::check(Z.support_function(d), lean::Zonotope(Z).support_function(d));
            // the least value: the negative of the oracle's bound along the opposite direction
            test::oracle::check(Z.support_function(d, "lower").item(),
                                -lean::Zonotope(Z).support_function(-d));
        }
    });
    return test::finish("lean zonotope support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
