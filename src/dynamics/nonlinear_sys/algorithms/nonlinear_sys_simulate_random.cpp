// nonlinear_sys_simulate_random - the algorithms of NonlinearSys.simulate_random, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of
// NonlinearSys.simulate_random that takes the name of an algorithm and its options makes the
// algorithm through the registry, so a name registered later (one's own) works as well.
//
// Syntax:
//           register_nonlinear_sys_simulate_random();
//           result = sys.simulate_random(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, nonlinear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/rng.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <cstdint>
#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlinear_sys_simulate_random() {
    // 1. runge_kutta4 (the default)
    register_algorithm<alg::RungeKutta4>(&NonlinearSys::simulate_random, "runge_kutta4");
    // 2. the samplings of CORA's simulateRandom
    register_algorithm<alg::RandomStandard>(&NonlinearSys::simulate_random, "standard");
    register_algorithm<alg::RandomGaussian>(&NonlinearSys::simulate_random, "gaussian");
    register_algorithm<alg::RandomRrt>(&NonlinearSys::simulate_random, "rrt");
    // 3. the extreme trajectories
    register_algorithm<alg::RandomFalsify>(&NonlinearSys::simulate_random, "falsify");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         std::string_view name, int64_t num_samples, Rng &rng,
                                         const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearSysSimulateRandom>(name, options, [&](const auto &a) {
        return simulate_random(problem, a, num_samples, rng);
    });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
