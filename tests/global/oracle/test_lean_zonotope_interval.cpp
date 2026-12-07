// test_lean_zonotope_interval - Zonotope::interval against the CORALean oracle (its `box`)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/oracle/zonotope.h"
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
    test::oracle::run("zonotope.box", [](test::oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 30}, {20, 200}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            test::oracle::check(Z.interval(), lean::Zonotope(Z).interval());
        }
    });
    return test::finish("lean zonotope interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
