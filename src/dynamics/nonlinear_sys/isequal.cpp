// isequal - whether two nonlinear systems have the same functions
//
// The numbers of states and of components of f agree and the components are the same functions
// (tensor::isequal), also with a different number of inputs that f does not read, as in CORA. A
// linear system without an output matrix is compared as the function it is.
//
// Syntax:
//           bool res = sys.isequal(other);
//           bool res = sys.isequal(other, tol);
//           bool res = (sys == other);
//           bool res = (sys != other);
//
// Inputs:
//           sys - a nonlinear system
//           other - a nonlinear or a linear system
//           tol - the tolerance of the constants and values; optional, default: the repository
//             tolerance; 0: only functions that are proved to be equal
//
// Outputs:
//           res - whether the systems are equal
//
// See also: LinearSys::isequal, display

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Victor Gassmann
// CORA: contDynamics/@nonlinearSys/isequal.m
// CORA: contDynamics/@nonlinearSys/eq.m
// CORA: contDynamics/@nonlinearSys/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool NonlinearSys::isequal(const NonlinearSys &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the dimensions
    if (n_ != other.n_ || r_ != other.r_) {
        return false;
    }
    // 2. the same functions
    return tensor::isequal(f_, other.f_, resolve_tol(tol_arg));
}

bool NonlinearSys::isequal(const LinearSys &other, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol);
    }

    // 1. an output matrix has no counterpart here
    if (other.C()) {
        return false;
    }
    // 2. the linear system as a function
    return isequal(other.nonlinear_sys(), tol);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
