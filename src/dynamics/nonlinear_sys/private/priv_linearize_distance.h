// priv_linearize_distance - how far a computed linearization is from the exact one, proven
//
// The value and the Jacobians of f at the point are enclosed by interval arithmetic with directed
// rounding over the trees of f and of its derivatives (priv_directed_enclosure); d is the farthest
// entry of f0, A and B from its enclosure, rounded up. While programs are checked (linprog_checked,
// "auto": on lean), a linearization is refused unless d is of rounding size. A field with an
// operation without a certified enclosure in doubles (exp, log, the hyperbolic functions, asin,
// acos, a real power other than the square root) has no d and is not checked.
//
// Syntax:
//           std::optional<double> d = priv_linearize_distance(sys, x, u, f0, J);
//           priv_check_linearized(sys, lin);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           x - the expansion point of the states (n)
//           u - the expansion point of the inputs (m), none for a system without inputs
//           f0 - the computed value (n)
//           J - the computed Jacobians by the states and by the inputs
//           lin - the linearization of sys
//
// Outputs:
//           d - at least every |f0 - f(x, u)|, |J.x - df/dx| and |J.u - df/du|, infinite where f is
//             not certified to be smooth at the point; empty for a field without an enclosure
//
// See also: priv_directed_enclosure, priv_sampled_distance, linearize

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the computed value and Jacobians as they are
// CORALean: ContDynamics/NonlinearSys/Operations/LinearizeDistanceFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {

/// The bound d, infinite without finite enclosures; empty for a field that has none.
std::optional<double> priv_linearize_distance(const NonlinearSys &sys, const Tensor &x,
                                              const std::optional<Tensor> &u, const Tensor &f0,
                                              const Jacobians &J);

/// While programs are checked, raises if priv_linearize_distance of the value, A and B of lin is
/// above 8 sqrt(eps) (1 + the largest entry), 1.2e-7 in doubles.
void priv_check_linearized(const NonlinearSys &sys, const Linearized &lin);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
