// test_lean_nncs_reach_poly - NeurNetContrSys::reach on polynomial zonotopes against the oracle
//
// The oracle's neurNetContrSys.reachPoly, bit for bit at nearest, for the instances of ARCH-COMP
// with exactly their options (nncs_reach_poly_testing.h). Only a prefix of each horizon: two
// periods where the oracle is fast enough, else one, or the first steps of one. The instances of
// ACC, CartPole, Double Pendulum, Single Pendulum and TORA run always; the long tier runs those of
// Attitude Control, QUAD and Docking instead, on the lean backend alone; Airplane has a test of its
// own.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/reach.m
// ORACLE: contDynamics/@nonlinearSys/initReach.m
// ORACLE: contDynamics/@nonlinearSys/post.m
// ORACLE: coracpp/neurNetContrSys/reach_poly

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_run.h"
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
    v.push_back({"Double_Pendulum more-robust",
                 "double_pendulum_more_robust",
                 cora::bench::double_pendulum_plant(),
                 0.02,
                 {1, 1, 1, 1},
                 {1.3, 1.3, 1.3, 1.3},
                 aux_options(0.02, 2, 1, 10),
                 1});
    v.push_back({"Single_Pendulum",
                 "single_pendulum",
                 single_pendulum(),
                 0.05,
                 {1.0, 0.0},
                 {1.175, 0.2},
                 aux_options(0.02, 2, 1, 10),
                 3});
    v.push_back({"TORA remain",
                 "tora_relu",
                 tora_plant(1.0, -10.0),
                 1.0,
                 {0.6, -0.7, -0.4, 0.5},
                 {0.7, -0.6, -0.3, 0.6},
                 aux_options(0.1, 3, 4, 200, 10, 20),
                 1});
    const std::vector<double> t_lo{-0.77, -0.45, 0.51, -0.3}, t_hi{-0.75, -0.43, 0.54, -0.28};
    v.push_back({"TORA reach-sigmoid", "tora_sigmoid", tora_plant(11.0, 0.0), 0.5, t_lo, t_hi,
                 aux_options(0.025, 3, 4, 20, 10, 50), 2});
    v.push_back({"TORA reach-tanh", "tora_tanh", tora_plant(11.0, 0.0), 0.5, t_lo, t_hi,
                 aux_options(0.1, 2, 1, 10), 2});
    return v;
}


/// The instances whose comparison takes the oracle minutes: only the long tier.
std::vector<Instance> aux_slow_instances() {
    const PolyMethod regression = PolyMethod::regression;
    std::vector<Instance> v;
    v.push_back({"Attitude_Control",
                 "attitude_control",
                 attitude(),
                 0.1,
                 {-0.45, -0.55, 0.65, -0.75, 0.85, -0.65},
                 {-0.44, -0.54, 0.66, -0.74, 0.86, -0.64},
                 aux_options(0.1, 2, 1, 10),
                 2});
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
    const bool slow = test::long_tier();
    oracle::run("neurNetContrSys.reachPoly", [&](oracle::Random &) {
        if (slow && oracle::pass() != "lean") {
            return;
        }
        for (const Instance &in : slow ? aux_slow_instances() : aux_instances()) {
            aux_compare(in);
        }
    });
    return test::finish("lean neurNetContrSys reachPoly");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
