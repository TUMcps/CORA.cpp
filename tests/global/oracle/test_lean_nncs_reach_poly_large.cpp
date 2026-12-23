// test_lean_nncs_reach_poly_large - the reach of Attitude Control, QUAD and Docking
//
// As test_lean_nncs_reach_poly: Attitude Control and Double Pendulum always; QUAD and Docking,
// whose step takes the oracle minutes, only in the long tier and on the lean backend alone.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_neur_net_double_pendulum.h"
#include "benchmark_run.h" // IWYU pragma: keep (CMake gives its reader the data)
#include "nncs_reach_poly_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::nncs::Instance;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using namespace test::nncs;

/// The instances that run always.
std::vector<Instance> aux_instances() {
    std::vector<Instance> v;
    v.push_back({"Attitude_Control",
                 "attitude_control",
                 attitude(),
                 0.1,
                 {-0.45, -0.55, 0.65, -0.75, 0.85, -0.65},
                 {-0.44, -0.54, 0.66, -0.74, 0.86, -0.64},
                 aux_options(0.1, 2, 1, 10),
                 2});
    v.push_back({"Double_Pendulum more-robust",
                 "double_pendulum_more_robust",
                 cora::bench::double_pendulum_plant(),
                 0.02,
                 {1, 1, 1, 1},
                 {1.3, 1.3, 1.3, 1.3},
                 aux_options(0.02, 2, 1, 10),
                 1});
    return v;
}

/// The instances whose comparison takes the oracle minutes: only the long tier.
std::vector<Instance> aux_slow_instances() {
    const PolyMethod regression = PolyMethod::regression;
    std::vector<Instance> v;
    std::vector<double> q_lo(12, 0.0), q_hi(12, 0.0);
    for (int i = 0; i < 6; ++i) {
        q_lo[std::size_t(i)] = -0.4, q_hi[std::size_t(i)] = 0.4;
    }
    v.push_back(
        {"QUAD", "quad", quad(), 0.1, q_lo, q_hi, aux_options(0.1, 2, 1, 20, 0, 0, regression), 1});
    // both Docking instances reach this loop (the second one splits the set and checks a polytope)
    v.push_back({"Docking",
                 "docking",
                 docking(),
                 0.1,
                 {70, 70, -0.28, -0.28},
                 {106, 106, 0.28, 0.28},
                 aux_options(0.1, 2, 4, 20, 0, 0, regression),
                 1});
    return v;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    oracle::run("neurNetContrSys.reachPoly", [&](oracle::Random &) {
        for (const Instance &in : aux_instances()) {
            aux_compare(in);
        }
    });
    // the instances of the long tier, on the lean backend alone
    if (test::long_tier()) {
        oracle::run("neurNetContrSys.reachPoly", [&](oracle::Random &) {
            if (oracle::pass() != "lean") {
                return;
            }
            for (const Instance &in : aux_slow_instances()) {
                aux_compare(in);
            }
        });
    }
    return test::finish("lean neurNetContrSys reachPoly, large");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
