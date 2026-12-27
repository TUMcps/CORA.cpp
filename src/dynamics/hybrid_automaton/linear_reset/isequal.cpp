// isequal - whether two linear resets are equal
//
// The numbers of states before and after the jump and of inputs agree, and A, B and c agree
// entrywise up to tol; an absent c is zero. A nonlinear reset is compared as functions.
//
// Syntax:
//           bool res = reset.isequal(other);
//           bool res = reset.isequal(other, tol);
//           bool res = (reset == other);
//           bool res = (reset != other);
//
// Inputs:
//           reset - a linear reset
//           other - a linear or a nonlinear reset
//           tol - the tolerance of the entries; optional, default: the repository tolerance
//
// Outputs:
//           res - whether the resets are equal
//
// See also: NonlinearReset::isequal, Transition::isequal

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/isequal.m
// CORA: hybridDynamics/@linearReset/eq.m
// CORA: hybridDynamics/@linearReset/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <optional>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The offset c of a reset, zero without one.
Tensor aux_offset(const LinearReset &reset) {
    return reset.c() ? *reset.c() : reset.A().zeros_like({reset.post_state_dim()});
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool LinearReset::isequal(const LinearReset &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg, A_.dtype());
    // 2. the dimensions
    if (pre_state_dim() != other.pre_state_dim() || post_state_dim() != other.post_state_dim() ||
        input_dim() != other.input_dim()) {
        return false;
    }
    // 3. the matrices and the offsets
    return all_within_tol(A_, other.A_, tol) && all_within_tol(B_, other.B_, tol) &&
           all_within_tol(aux_offset(*this), aux_offset(other), tol);
}

bool LinearReset::isequal(const NonlinearReset &other, Tol tol) const {
    // 1. the comparison of the nonlinear reset
    return other.isequal(*this, tol);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
