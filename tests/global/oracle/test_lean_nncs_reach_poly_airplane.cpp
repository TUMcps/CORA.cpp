// test_lean_nncs_reach_poly_airplane - the reach of Single Pendulum and Airplane against the oracle
//
// As test_lean_nncs_reach_poly: Single Pendulum always; Airplane, whose 12 states take the oracle
// minutes, only in the long tier and on the lean backend alone. At the instance's time_step of 0.1
// the first step of Airplane explodes (the benchmark is falsified by a simulation), so its compared
// step is one of 0.01.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_run.h" // IWYU pragma: keep (CMake gives its reader the data)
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
    if (!test::oracle::available()) {
        return 0;
    }
    // Single Pendulum, whose step sizes do not divide the period, always
    oracle::run("neurNetContrSys.reachPoly", [&](oracle::Random &) {
        aux_compare({"Single_Pendulum",
                     "single_pendulum",
                     single_pendulum(),
                     0.05,
                     {1.0, 0.0},
                     {1.175, 0.2},
                     aux_options(0.02, 2, 1, 10),
                     3});
    });
    // Airplane in the long tier, on the lean backend alone
    if (test::long_tier()) {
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
    }
    return test::finish("lean neurNetContrSys reachPoly, Airplane");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
