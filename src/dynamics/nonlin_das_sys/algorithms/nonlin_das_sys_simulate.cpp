// nonlin_das_sys_simulate - the algorithms of NonlinDASys.simulate, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of NonlinDASys.simulate
// that takes the name of an algorithm and its options makes the algorithm through the registry, so
// a name registered later (one's own) works as well.
//
// Syntax:
//           register_nonlin_das_sys_simulate();
//           result = sys.simulate(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, nonlin_das_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlin_das_sys_simulate() {
    // 1. runge_kutta4 (the default)
    register_algorithm<alg::RungeKutta4>(&NonlinDASys::simulate, "runge_kutta4");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

Trajectory NonlinDASys::simulate(const Tensor &x0, const Tensor &y_guess, const Tensor &u,
                                 double t_final, std::string_view name,
                                 const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinDASysSimulate>(
        name, options, [&](const auto &a) { return simulate(x0, y_guess, u, t_final, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
