// output_set - the output sets y = C x of reachable sets, as CORA's outputSet
//
// Syntax:
//           ReachSet Y = sys.output_set(R);
//
// Inputs:
//           R - reachable sets in the state space
//
// Outputs:
//           Y - the same sets mapped by C (R itself if the system has no C)
//
// See also: reach, priv_outputSet_canonicalForm in CORA

// Authors:       Tobias Ladner
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

ReachSet LinearSys::output_set(const ReachSet &R) const {
    detail::InputChecks checks; // ---
    if (checks.on())
        for (const auto *sets : {&R.time_interval, &R.time_point})
            for (const Zonotope &Z : *sets)
                CORA_CHECK(Z.dim() == dim(), Error::dimension_mismatch, [&] {
                    return "output_set: the reachable sets need the dimension " +
                           std::to_string(dim()) + " of the states, got " + std::to_string(Z.dim());
                });
    // end of input checks ---

    if (!C_) return R;

    ReachSet Y;
    Y.time_step = R.time_step;
    for (const Zonotope &Z : R.time_interval) Y.time_interval.push_back(Z.linear_map(*C_));
    for (const Zonotope &Z : R.time_point) Y.time_point.push_back(Z.linear_map(*C_));
    return Y;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
