// test_lean_nncs_reach_poly - NeurNetContrSys::reach on polynomial zonotopes against the oracle
//
// The oracle's neurNetContrSys.reachPoly, bit for bit at nearest, for the instances of ARCH-COMP
// with exactly their options (nncs_reach_poly_testing.h). Only a prefix of each horizon: two
// periods where the oracle is fast enough, else one, or the first steps
// of one. Here the instances of ACC, CartPole and TORA; those of Attitude
// Control, Double Pendulum, QUAD and Docking are in test_lean_nncs_reach_poly_large.cpp and those
// of Single Pendulum and Airplane in test_lean_nncs_reach_poly_airplane.cpp.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/reach.m
// ORACLE: contDynamics/@contDynamics/private/priv_precompStatError.m
// ORACLE: contDynamics/@nonlinearSys/initReach.m
// ORACLE: contDynamics/@nonlinearSys/post.m
// ORACLE: coracpp/neurNetContrSys/reach_poly

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_neur_net_tora.h"
#include "benchmark_run.h" // IWYU pragma: keep (CMake gives its reader the data)
#include "nncs_reach_poly_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::nn;
using test::nncs::Instance;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using namespace test::nncs;

/// The instances whose comparison the oracle does in seconds up to two minutes.
std::vector<Instance> aux_instances() {
    using cora::bench::tora_plant;
    const PolyMethod regression = PolyMethod::regression;
    std::vector<Instance> v;
    // the instances of one input and of the outputs' methods
    v.push_back({"ACC",
                 "acc",
                 acc(),
                 0.1,
                 {90, 32, 0, 10, 30, 0},
                 {110, 32.2, 0, 11, 30.2, 0},
                 aux_options(0.1, 2, 1, 10),
                 2});
    for (const bool report : {false, true}) {
        const double r = report ? 1.0 : 0.4;
        v.push_back({report ? "CartPole reach-report" : "CartPole reach",
                     "cartpole",
                     cart_pole(),
                     0.02,
                     {-0.1 * r, -0.05 * r, -0.1 * r, -0.05 * r},
                     {0.1 * r, 0.05 * r, 0.1 * r, 0.05 * r},
                     aux_options(0.02, 2, 1, 50, 0, 0, regression),
                     2});
    }
    // the TORA instances of both tensor orders
    v.push_back({"TORA remain",
                 "tora_relu",
                 tora_plant(1.0, -10.0),
                 1.0,
                 {0.6, -0.7, -0.4, 0.5},
                 {0.7, -0.6, -0.3, 0.6},
                 aux_options(0.1, 3, 4, 200, 10, 20),
                 1,
                 4});
    // the heterogeneous TORA instances share their initial set
    const std::vector<double> t_lo{-0.77, -0.45, 0.51, -0.3}, t_hi{-0.75, -0.43, 0.54, -0.28};
    v.push_back({"TORA reach-sigmoid", "tora_sigmoid", tora_plant(11.0, 0.0), 0.5, t_lo, t_hi,
                 aux_options(0.025, 3, 4, 20, 10, 50), 2});
    v.push_back({"TORA reach-tanh", "tora_tanh", tora_plant(11.0, 0.0), 0.5, t_lo, t_hi,
                 aux_options(0.1, 2, 1, 10), 2});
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
    return test::finish("lean neurNetContrSys reachPoly");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
