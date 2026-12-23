// priv_verify_time - the removal of a verified time from the unverified ones
//
// The unverified times are sorted, disjoint intervals; what a removal leaves of an interval is
// dropped where it is as short as the rounding errors of the times.
//
// Syntax:
//           VerifyTime T({{0, 2}});
//           T.setdiff(t0, t1);
//
// Inputs:
//           t0 - start of the verified time
//           t1 - end of the verified time
//
// Outputs:
//           T - the intervals that remain, in its field bounds
//
// See also: priv_verify_ra_support_function, priv_verify_ra_zonotope
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/classes/verifyTime.m
// CORA.cpp: coracpp/global/verify_time_slivers

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void VerifyTime::setdiff(double t0, double t1) {
    // 1. what remains of every interval
    priv_verify_setdiff(bounds, t0, t1);
    // 2. remainders shorter than kTimeRound are rounding errors of the times
    bounds.erase(std::remove_if(bounds.begin(), bounds.end(),
                                [](const std::array<double, 2> &iv) {
                                    return std::abs(iv[1] - iv[0]) < numerics::kTimeRound;
                                }),
                 bounds.end());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
