// output_set - the output sets y = C x of reachable sets, as CORA's outputSet
//
// Syntax:
//           ReachSet<> Y = sys.output_set(R);
//
// Inputs:
//           R - reachable sets in the state space
//
// Outputs:
//           Y - the same sets mapped by C (R itself if the system has no C)
//
// See also: reach, priv_outputSet_canonicalForm in CORA

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::output_set are wrong.
void aux_check_inputs(const LinearSys &self, const ReachSet<> &R) {
    for (const auto *sets : {&R.time_interval, &R.time_point})
        for (const Zonotope &Z : *sets)
            if (!(Z.dim() == self.dim()))
                CORA_FAIL(Error::dimension_mismatch,
                          "output_set: the reachable sets need the dimension " +
                              std::to_string(self.dim()) + " of the states, got " +
                              std::to_string(Z.dim()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSys::output_set(const ReachSet<> &R) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, R);

    if (!C_) return R;

    ReachSet<> Y;
    Y.time_step = R.time_step;
    for (const Zonotope &Z : R.time_interval) Y.time_interval.push_back(Z.linear_map(*C_));
    for (const Zonotope &Z : R.time_point) Y.time_point.push_back(Z.linear_map(*C_));
    return Y;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
