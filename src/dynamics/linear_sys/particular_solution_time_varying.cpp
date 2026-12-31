// particular_solution_time_varying - what a time-varying input adds over one step
//
// For u(t) in U the solution at the end of the step is the sum of A^i dt^(i+1)/(i+1)! U for
// i = 0..taylor_terms plus the remainder of the series; every term is kept as generators of
// its own, since u(t) takes a different value at each time. U may be off the origin: its center
// is part of the set.
//
// Syntax:
//           Zonotope PU = sys.particular_solution_time_varying(U, time_step, taylor_terms);
//
// Inputs:
//           U - input set in the state space (zonotope of the dimension of A)
//           time_step - step size, positive
//           taylor_terms - order of the series, at least 1; an infinite order is not offered
//
// Outputs:
//           PU - the origin if U is the origin
//
// See also: particular_solution_constant, one_step, expm_remainder
//
// References:
//    [1] M. Althoff, B. H. Krogh, O. Stursberg. "Analyzing reachability of linear dynamic systems
//        with parametric uncertainties", in Modeling, Design, and Simulation of Systems with
//        Uncertainties, Springer, 2011.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/particularSolution_timeVarying.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/linear_sys/private/priv_vectors.h"

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Zonotope LinearSys::particular_solution_time_varying(const Zonotope &U, double time_step,
                                                     int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_step(U, time_step, taylor_terms);
    }

    // 1. sets of tensors enter as sets of vectors
    if (U.tensor_elements()) {
        return particular_solution_time_varying(priv_vector(U), time_step, taylor_terms);
    }

    // 2. the powers of A
    TaylorLinSys taylor(A());
    // 3. the solution of the time-varying input
    return priv_particular_time_varying(*this, taylor, priv_one_block(dim()), U, time_step,
                                        taylor_terms)[0];
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
