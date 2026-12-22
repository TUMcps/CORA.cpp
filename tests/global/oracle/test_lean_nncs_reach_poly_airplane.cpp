// test_lean_nncs_reach_poly_airplane - the reach of the Airplane loop against the oracle
//
// As test_lean_nncs_reach_poly for the 12 states of Airplane, whose step takes the oracle minutes:
// only the long tier, on the lean backend alone. At the instance's time_step of 0.1 the first step
// explodes (the benchmark is falsified by a simulation), so the compared step is one of 0.01.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_run.h"
#include "nncs_reach_poly_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace test::nncs;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available() || !test::long_tier()) {
        return 0;
    }
    oracle::run("neurNetContrSys.reachPoly", [&](oracle::Random &) {
        if (oracle::pass() != "lean") {
            return;
        }
        std::vector<double> a_lo(12, 0.0), a_hi(12, 0.0);
        for (const int i : {3, 4, 5, 6, 7, 8}) {
            a_hi[std::size_t(i)] = 1;
        }
        aux_compare({"Airplane", "airplane", airplane(), 0.1, a_lo, a_hi,
                     aux_options(0.01, 2, 4, 10), 1, 1});
    });
    return test::finish("lean neurNetContrSys reachPoly, Airplane");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
