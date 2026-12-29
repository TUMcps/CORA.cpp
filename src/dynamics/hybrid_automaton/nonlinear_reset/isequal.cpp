// isequal - whether two nonlinear resets are equal
//
// The numbers of states before and after the jump and of inputs agree and the components are the
// same functions (tensor::isequal). A linear reset is compared as the function it is.
//
// Syntax:
//           bool res = reset.isequal(other);
//           bool res = reset.isequal(other, tol);
//           bool res = (reset == other);
//           bool res = (reset != other);
//
// Inputs:
//           reset - a nonlinear reset
//           other - a nonlinear or a linear reset
//           tol - the tolerance of the constants and values; optional, default: the repository
//             tolerance; 0: only functions that are proved to be equal
//
// Outputs:
//           res - whether the resets are equal
//
// See also: LinearReset::isequal, Transition::isequal

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/isequal.m
// CORA: hybridDynamics/@nonlinearReset/eq.m
// CORA: hybridDynamics/@nonlinearReset/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool NonlinearReset::isequal(const NonlinearReset &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the dimensions
    if (n_ != other.n_ || m_ != other.m_) {
        return false;
    }
    // 2. the same functions
    return tensor::isequal(f_, other.f_, resolve_tol(tol_arg));
}

bool NonlinearReset::isequal(const LinearReset &other, Tol tol) const {
    // 1. the linear reset as a function
    return isequal(other.nonlinear_reset(), tol);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
