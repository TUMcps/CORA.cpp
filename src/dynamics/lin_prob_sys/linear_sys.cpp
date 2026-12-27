// linear_sys - the linear system of the means
//
//           x' = A x + B u
//
// The mean of the state of a run follows this system, whatever the noise.
//
// Syntax:
//           LinearSys means = sys.linear_sys();
//
// Inputs:
//           sys - a linear system driven by white noise
//
// Outputs:
//           means - the system without the noise
//
// Guarantee: exact
//
// See also: noise_covariance, LinearSys

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps repeat those of the class linearSys

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/settings.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

LinearSys LinProbSys::linear_sys() const {
    // check inputs
    InputChecks checks;

    // 1. the system with or without inputs
    return B_ ? LinearSys(A_, *B_) : LinearSys(A_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
