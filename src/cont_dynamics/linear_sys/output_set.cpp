// output_set - the output sets y = C x of reachable sets of the states
//
// Every time-interval and time-point set is mapped by the output matrix C; the step size is kept.
// Without C the outputs are the states and the sets are returned as they are.
//
// Syntax:
//           ReachSet<> Y = sys.output_set(R);
//
// Inputs:
//           sys - a linear system
//           R - the reachable sets of the states, zonotopes of dimension n
//
// Outputs:
//           Y - the sets C X for every set X of R (R itself without C), zonotopes of dimension p
//
// Errors:
//           Error::dimension_mismatch - a set of R is not of dimension n
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::output_set are wrong.
void aux_check_inputs(const LinearSys &self, const ReachSet<> &R) {
    for (const auto *sets : {&R.time_interval, &R.time_point}) {
        for (const Zonotope &Z : *sets) {
            if (!(Z.dim() == self.dim())) {
                CORA_FAIL(Error::dimension_mismatch,
                          "output_set: the reachable sets need the dimension " +
                              std::to_string(self.dim()) + " of the states, got " +
                              std::to_string(Z.dim()));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSys::output_set(const ReachSet<> &R) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R);
    }

    // 1. no output matrix: the states are the outputs
    if (!C_) {
        return R;
    }

    // 2. the output sets
    ReachSet<> Y;
    // 3. the step size of the states
    Y.time_step = R.time_step;
    // 4. the time-interval sets mapped by C
    for (const Zonotope &Z : R.time_interval) {
        Y.time_interval.push_back(Z.linear_map(*C_));
    }
    // 5. the time-point sets mapped by C
    for (const Zonotope &Z : R.time_point) {
        Y.time_point.push_back(Z.linear_map(*C_));
    }
    // 6. the output sets
    return Y;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
