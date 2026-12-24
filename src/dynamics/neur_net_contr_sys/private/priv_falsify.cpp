// priv_falsify - a simulated run that violates a specification, confirmed by a reach
//
// The first sample of the simulated runs (the steps first, then the specifications, then the runs)
// whose state the specification refuses, in a window up to 1e-9. It is confirmed if the reach from
// its start point shows the violation (priv_confirmed); a specification that priv_confirmed does
// not cover (custom, logic) is confirmed by a reach from the point that does not verify it
// (priv_unverified). A sample of a float
// simulation and a reach that fails to verify prove no violation: the verdict falsified carries no
// guarantee, and only verified does.
//
// Syntax:
//           auto [run, sample] = priv_violating_run(specs, traj);
//           bool ok = priv_confirmed(sys, start, U, t_final, options, specs);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network
//           specs - the specifications
//           traj - the simulated runs
//           start - the start of the violating run (n)
//           U - the set of the external inputs, if any
//           t_final - the time horizon
//           options - the options of the reach
//
// Outputs:
//           run - the violating run, -1 if none
//           sample - the sample of the violation
//           ok - whether the violation is confirmed
//
// See also: verify.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the falsification of verify, a suggestion with no guarantee
// CORA.cpp: coracpp/neurNetContrSys/falsify_runs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/neur_net_contr_sys/private/priv_falsify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/neur_net_contr_sys/private/priv_verified.h"

#include "cora/global/tensor/tolerance.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the state violates the specification: of a set specification up to the tolerance of its
/// points, so that a run within rounding of a set is no witness.
bool aux_violates(const specification::Specification &spec, const Tensor &state) {
    if (spec.type() != specification::SpecType::custom) {
        return !spec.check_points(state.reshape(Shape{1, state.shape()[0]}));
    }
    return !spec.check(Zonotope(state, state.zeros_like({0, state.shape()[0]})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_sampled_in_window(const TimedSpecification &spec, double t) {
    // 1. the window, widened by the tolerance of the sampled times
    constexpr double tol = numerics::kTimeStepMatch;
    return !spec.time || (spec.time->first <= t + tol && t <= spec.time->second + tol);
}

std::pair<int64_t, std::size_t> priv_violating_run(const TimedSpecifications &specs,
                                                   const Trajectory &traj) {
    // 1. the samples, the specifications, then the runs
    for (std::size_t k = 0; k < std::size_t(traj.num_steps()); ++k) {
        const Tensor x = traj.points_at(int64_t(k));
        for (const TimedSpecification &spec : specs) {
            if (!priv_sampled_in_window(spec, traj.t()[k])) {
                continue;
            }
            for (int64_t j = 0; j < x.shape()[0]; ++j) {
                const Tensor state = x.slice(0, j, j + 1).squeeze(0);
                // a run that diverged to NaN or infinity is no witness there
                if (priv_all_finite(state) && aux_violates(spec.spec, state)) {
                    return {j, k};
                }
            }
        }
    }
    // 2. no run violates
    return {-1, 0};
}

bool priv_unverified(const NeurNetContrSys &sys, const Tensor &start,
                     const std::optional<Zonotope> &U, double t_final,
                     const ClosedLoopOptions &options, const TimedSpecifications &specs) {
    // 1. the reach from the point
    const PolyZonotope point{Zonotope(start, start.zeros_like({0, sys.dim()}))};
    const ReachSet<PolyZonotope> R = sys.reach(point, U, t_final, options);
    // 2. a reach that exploded shows nothing about the run
    return !priv_verified(sys, specs, R, options, t_final) && !R.exploded;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
